# Copyright (c) 2023 DeepSeek
# SPDX-License-Identifier: MIT
"""``models.ds1017``: DeepSeek-V4.1 text (DS 1017), ``model@1``. After ``Transformer`` and ``Block`` of
the reference implementation shipped with the checkpoint (``inference/model.py`` of
deepseek-ai/DeepSeek-V4.1-Flash-1017; LICENSE.deepseek in ``kernels/ds1017``), without vision and
without the draft layers (doc/specs/v1-ds1017.md).

What moved: the parameters are declared to ``state.weights@1`` under the checkpoint's names, in the
checkpoint's bytes where it is quantized (FP8 weights and their ue8m0 scales, FP4 experts, the Engram
tables: ``u8``); ``load_weights`` does what that implementation's ``convert.py`` does for one rank
(``wo_a`` dequantized to bf16, the head and the pooling compressors' projections in fp32). Beside
that, as DeepInfer lays weights out for its GEMM kernels: a layer's routed experts are two stacks,
each expert's ``w1`` over its ``w3`` (one product gives a SwiGLU's two inputs) and ``w2``, and the
shared expert's ``w1`` over its ``w3`` likewise; the
experts' scales are kept as a GEMM kernel reads them (``formats.pack_scales``), and so are each FP8
weight's, beside the checkpoint's block scales. They are declared tensors filled by ``load_weights``,
so a ``refit`` writes them again. The layers are ``layers.ds1017``, which the
executor prepares for the step; the residual stream is ``hc_mult`` copies ``[tokens, hc, dim]``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Any

import torch

from core.contracts.model import Assembly, WeightDecl
from kernels import ds1017_formats as formats
from models import ds1017_host
from models.ds1017.dspark import DSparkDrafter
from models.ds1017_config import KV_KIND, SLOT_KIND, DSConfig, states

_DECL_BYTES = MappingProxyType({"u8": 1, "i8": 1, "bf16": 2, "f16": 2, "f32": 4, "i32": 4, "i64": 8, "f64": 8})

LAYER = re.compile(r"layers\.(\d+)\.")
EXPERT = re.compile(r"((?:layers|mtp)\.\d+\.ffn\.experts)\.(\d+)\.(w[123])\.(weight|scale)")
SHARED = re.compile(r"((?:layers|mtp)\.\d+\.ffn\.shared_experts)\.(w[13])\.(weight|scale)")
SKIPPED = ("vision.", "aligner.", "image_")
"""Checkpoint tensors the text model does not read; ``mtp.`` (the draft layers) without DSpark."""
DRAFT = "mtp."


def fp8(name: str, out: int, into: int) -> list[WeightDecl]:
    """An FP8 weight ``[out, into]`` and its 32 x 32 block scales, both as the checkpoint's bytes, and
    the scales as a GEMM kernel reads them."""
    return [WeightDecl(name + ".weight", (out, into), "u8"),
            WeightDecl(name + ".scale", (-(-out // 32), -(-into // 32)), "u8"),
            WeightDecl(name + ".packed", formats.packed_shape(out, into), "u8")]


def params(cfg: DSConfig, ranks: int = 1, slots: int = 0, draft: bool = False, tp: int = 1,
           host_engram: bool = False, shared_fused: bool = False) -> list[WeightDecl]:
    """The backbone's parameters, by the checkpoint's names; the routed experts of a layer as
    ``ffn.experts.w13.weight`` ``[experts, 2 * inter, dim / 2]`` (``w1`` over ``w3``) and
    ``ffn.experts.w2.weight``, each with its ``packed`` scales.

    One of ``ranks`` ranks that hold the model between them (``comm.group@1``) has its part of what
    is split in order: of each layer's slots for routed experts (``slots / ranks``; ``slots`` is the
    experts, and spare slots for copies with ``expert.placement@1``), and of each Engram table's rows
    (``shard`` of them, the last rank's part padded).

    With ``host_engram`` (``dsv4.engram_placement = "host"``) each Engram table whole: one copy on the host
    for all the ranks (``ds1017_host``).

    With ``tp`` (every rank of them, ``dsv4.tp``) each backbone layer is split instead: a rank holds its
    heads' part of the attention and its slice of every expert (``DSConfig.tp_local``; ``TP_SPLIT``).

    With ``shared_fused`` (``dsv4.shared_fused``, with ``tp``) each backbone layer's expert stacks have one slot
    more, after the routed experts': the shared expert in MXFP4 (``load_weights`` fills it).

    With ``draft``, DSpark's draft layers too, by the checkpoint's names (``mtp.0.`` on): each as a
    window-only layer, every rank holding all of its experts (``models.ds1017.dspark``)."""
    full = cfg
    held = (slots or cfg.n_routed_experts) // (ranks if tp == 1 else 1)
    mix = (2 + cfg.hc_mult) * cfg.hc_mult

    def w(name: str, *shape: int, fmt: str = "bf16") -> WeightDecl:
        return WeightDecl(name, shape, fmt)

    dim = cfg.hidden_size
    out = [w("embed.weight", cfg.vocab_size, dim), w("head.weight", cfg.vocab_size, dim, fmt="f32"), w("norm.weight", dim),
           # The expert stacks' layout: 0, the checkpoint's; 1, the fused MoE kernel's; 2, aiter's
           # (``formats.*_LAYOUT``).
           w("experts.layout", 1, fmt="u8"),
           # The dense FP8 weights' layout: 0, the checkpoint's; 1, preshuffled for FlyDSL's GEMM
           # (``formats.*_DENSE``).
           w("dense.layout", 1, fmt="u8"),
           # The expert each slot of each layer holds, over all ranks: as loaded, the checkpoint's
           # order (``expert.placement@1``'s initial layout); EPLB writes it when it moves the rows.
           w("experts.placed", cfg.num_hidden_layers, slots or cfg.n_routed_experts, fmt="i32")]
    backbone = cfg.num_hidden_layers
    for i in [*range(backbone), *(cfg.draft_layers if draft else ())]:
        p = f"layers.{i}." if i < backbone else f"mtp.{i - backbone}."
        cfg = full.tp_local(tp) if i < backbone else full
        hd, heads, inter, experts = cfg.head_dim, cfg.num_attention_heads, cfg.moe_intermediate_size, cfg.n_routed_experts
        if i >= backbone:
            experts = held = cfg.dspark_n_routed_experts
        out += [*fp8(p + "attn.wq_a", cfg.q_lora_rank, dim), *fp8(p + "attn.wq_b", heads * hd, cfg.q_lora_rank),
                *fp8(p + "attn.wkv", hd, dim),
                w(p + "attn.wo_a.weight", cfg.o_groups * cfg.o_lora_rank, heads * hd // cfg.o_groups),
                *fp8(p + "attn.wo_b", dim, cfg.o_groups * cfg.o_lora_rank), w(p + "attn.attn_sink", heads, fmt="f32"),
                w(p + "attn.q_norm.weight", cfg.q_lora_rank), w(p + "attn.kv_norm.weight", hd)]
        if i in cfg.kv_source_layer_ids:
            pooled = cfg.ratio(i) > 1  # the softmax pooling runs in fp32, and so do its projections
            out += [w(p + "attn.compressor.wkv.weight", hd, dim, fmt="f32" if pooled else "bf16"),
                    w(p + "attn.compressor.norm.weight", hd), w(p + "attn.indexer.wk.weight", cfg.index_head_dim, hd),
                    w(p + "attn.indexer.k_norm.weight", cfg.index_head_dim)]
            if pooled:
                out.append(w(p + "attn.compressor.wgate.weight", hd, dim, fmt="f32"))
        if i in cfg.index_source_layer_ids:
            out += [*fp8(p + "attn.indexer.wq_b", cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank),
                    w(p + "attn.indexer.weights_proj.weight", cfg.index_n_heads, dim)]
        out += [w(p + "attn_norm.weight", dim), w(p + "ffn_norm.weight", dim),
                w(p + "ffn.gate.weight", experts, dim, fmt="f32"), w(p + "ffn.gate.bias", experts, fmt="f32"),
                # The gate's weight as the checkpoint stores it: a fused gate kernel's product is bf16.
                w(p + "ffn.gate.bf16", experts, dim)]
        einter = full.expert_inter(tp) if i < backbone else inter
        for m, (n, k) in (("w13", (2 * einter, dim)), ("w2", (dim, einter))):
            # aiter's shuffle_scale takes the scales of a row in eights: w2's of a rank's part padded
            ks = -(-k // 256) * 256 if tp > 1 and i < backbone else k
            slots_here = held + 1 if shared_fused and tp > 1 and i < backbone else held
            out += [w(p + f"ffn.experts.{m}.weight", slots_here, n, k // 2, fmt="u8"),
                    w(p + f"ffn.experts.{m}.packed", slots_here, *formats.packed_shape(n, ks), fmt="u8")]
        # The shared expert's w1 over its w3, as DeepInfer's shared_gate_up_proj (one GEMM).
        out += [*fp8(p + "ffn.shared_experts.w13", 2 * inter, dim), *fp8(p + "ffn.shared_experts.w2", dim, inter)]
        for which in ("attn", "ffn"):
            out += [w(p + f"hc_{which}_fn", mix, cfg.hc_mult * dim, fmt="f32"), w(p + f"hc_{which}_base", mix, fmt="f32"),
                    w(p + f"hc_{which}_scale", 3, fmt="f32")]
        if i in cfg.engram_layer_ids:
            rows, eh = shard(cfg.engram_num_embeddings[cfg.engram_layer_ids.index(i)], 1 if host_engram else ranks), cfg.engram_head_dim
            out += [w(p + "engram.embed.weight", rows, eh, fmt="u8"), w(p + "engram.embed.scale", rows, eh // 32, fmt="u8"),
                    *fp8(p + "engram.wkv", dim * (cfg.hc_mult + 1), cfg.engram_hash_cols * eh),
                    w(p + "engram.q_weight", cfg.hc_mult, dim), w(p + "engram.k_weight", cfg.hc_mult, dim)]
    cfg = full
    if draft and cfg.dspark:
        first, last = "mtp.0.", f"mtp.{cfg.num_nextn_predict_layers - 1}."
        out += [*fp8(first + "main_proj", dim, dim * len(cfg.dspark_target_layer_ids)), w(first + "main_norm.weight", dim),
                w(last + "norm.weight", dim), w(last + "markov_head.embed.weight", cfg.vocab_size, cfg.dspark_markov_rank),
                w(last + "markov_head.head.weight", cfg.vocab_size, cfg.dspark_markov_rank, fmt="f32"),
                w(last + "confidence_head.proj.weight", 1, dim + cfg.dspark_markov_rank, fmt="f32")]
    return out


TP_SPLIT = (("attn.wq_b.weight", 0), ("attn.wq_b.scale", 0), ("attn.wo_a.weight", 0), ("attn.wo_a.scale", 0),
            ("attn.wo_b.weight", 1), ("attn.wo_b.scale", 1), ("attn.attn_sink", 0),
            ("ffn.shared_experts.w1.weight", 0), ("ffn.shared_experts.w1.scale", 0),
            ("ffn.shared_experts.w3.weight", 0), ("ffn.shared_experts.w3.scale", 0),
            ("ffn.shared_experts.w2.weight", 1), ("ffn.shared_experts.w2.scale", 1))
"""What ``dsv4.tp`` splits of a backbone layer, by the checkpoint's names, and along which dimension: the
query heads' rows of ``wq_b`` and their sinks, their output groups' rows of ``wo_a`` and columns of
``wo_b``, the shared expert's intermediate rows and columns; the routed experts' likewise (``w1`` and
``w3`` by rows, ``w2`` by columns, ``tp_part``). A part is ``1 / tp`` of the dimension, in rank order."""


def tp_part(name: str, tensor: torch.Tensor, tp: int, rank: int) -> torch.Tensor:
    """This rank's part of a backbone layer's checkpoint tensor ``name`` under ``tp`` (``TP_SPLIT``)."""
    if tp == 1 or not name.startswith("layers."):
        return tensor
    expert = EXPERT.fullmatch(name)
    if expert is not None:
        along: int | None = 1 if expert[3] == "w2" else 0
    else:
        along = next((d for suffix, d in TP_SPLIT if name.endswith(suffix)), None)
    if along is None:
        return tensor
    size = tensor.shape[along]
    if size % tp:
        raise ValueError(f"dsv4.tp = {tp}: {name} has {size} along the dimension it splits")
    return tensor.narrow(along, rank * (size // tp), size // tp)


def shard(rows: int, ranks: int) -> int:
    """Rows of a table of ``rows`` each of ``ranks`` ranks holds: rank ``r`` those from ``r * shard`` on."""
    return -(-rows // ranks)


ENGRAM = re.compile(r"layers\.(\d+)\.engram\.embed\.(weight|scale)")


def checkpoint_name(name: str) -> str:
    """A checkpoint tensor's name as ``convert.py`` reads it (older exports name things as HF does)."""
    name = name.removeprefix("model.").replace("self_attn", "attn")
    if not name.startswith("vision."):
        name = name.replace("mlp", "ffn")
    return name.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")


def as_bytes(t: torch.Tensor) -> torch.Tensor:
    if t.element_size() != 1:
        raise ValueError(f"a quantized tensor has one byte per element, not {t.dtype}")
    return t.contiguous().view(torch.uint8)


class DeepseekV41ForCausalLM:
    """``model@1``."""

    def __init__(self, cfg: DSConfig, dtype: str, page_size: int, services: Mapping[str, Any],
                 *, symmetric_engram: bool = False, graph_idle: bool = False, draft: bool = False,
                 spare: int = 0, tp: int = 1, host_engram: bool = False, kv_layout: str = "deepinfer",
                 shared_fused: bool = False) -> None:
        if dtype != "bf16":
            raise ValueError(f"model.dtype = {dtype!r}: DS 1017's activations are bf16 (its kernels quantize from it)")
        self.cfg, self._dtype = cfg, dtype
        self.symmetric_engram = symmetric_engram
        self.host_engram = host_engram
        """``dsv4.engram_placement = "host"``: the Engram tables whole on the host, shared by the ranks."""
        if draft and not cfg.dspark:
            raise ValueError("spec.algorithm = dspark: the checkpoint's config has no DSpark draft layers")
        self.draft = draft
        """DSpark's draft layers are loaded (``spec.algorithm = "dspark"``)."""
        self.block_drafter = DSparkDrafter(self) if draft else None
        """``model.block_drafter`` (``core.contracts.plan.BlockDrafter``): DSpark's blocks."""
        self.draft_tokens = cfg.dspark_block_size + 1 if draft else 0
        """Tokens a decode row verifies: the one before the block, and the block's drafts."""
        self.graph_idle = graph_idle
        s = services
        self.ranks, self.rank = s["comm.group@1"].size, s["comm.group@1"].rank
        """The ranks that hold the model between them, and which of them this is."""
        self.tp = tp
        """``dsv4.tp``: 1, or every rank (each holds a part of every backbone layer, ``params``)."""
        if tp not in (1, self.ranks):
            raise ValueError(f"dsv4.tp = {tp}: 1, or every rank of the group (comm.size = {self.ranks})")
        if shared_fused and tp == 1:
            raise ValueError("dsv4.shared_fused needs dsv4.tp: the shared expert joins every rank's routed experts")
        self.shared_fused = shared_fused
        """``dsv4.shared_fused``: each backbone layer's shared expert in MXFP4 as its experts' last slot, every
        token routed to it with weight 1 (SGLang's ``--enforce-shared-experts-fusion``; other values)."""
        ep, ep_rank = (self.ranks, self.rank) if tp == 1 else (1, 0)
        if cfg.n_routed_experts % ep:
            raise ValueError(f"comm.size = {self.ranks} does not divide the {cfg.n_routed_experts} routed experts")
        self.placement = s["expert.placement@1"]
        slots = self.placement.slots(cfg.n_routed_experts)
        self.held = slots // ep
        """Slots for routed experts this rank has in each layer."""
        # Slot -> the expert the checkpoint's order puts there; this rank's slots of each expert.
        order = [*range(cfg.n_routed_experts), *(i % cfg.n_routed_experts for i in range(slots - cfg.n_routed_experts))]
        self.order = order
        self.slots_of: dict[int, list[int]] = {}
        for slot in range(ep_rank * self.held, (ep_rank + 1) * self.held):
            self.slots_of.setdefault(order[slot], []).append(slot - ep_rank * self.held)
        self.weights, self.holder = s["state.weights@1"], s["state.holder@1"]
        self.kv, self.slots = s["state.kv.paged@1"], s["state.swa.slots@1"]
        self.embedding, self.layers = s["layers.embedding@1"], s["layers.ds1017@1"]
        if draft and spare < cfg.dspark_block_size:
            raise ValueError(f"dsv4.slot_spare = {spare}: DSpark verifies {cfg.dspark_block_size + 1} tokens a row, "
                             f"which needs at least {cfg.dspark_block_size} spare entries in each slot ring")
        self._assembly = Assembly(["layers.ds1017@1"] * cfg.num_hidden_layers, states(cfg, page_size, spare, kv_layout),
                                  params(cfg, self.ranks, slots, draft, tp, host_engram, shared_fused))
        self.group = s["comm.group@1"]
        self._views: list[Any] = []
        self.hidden_at: tuple[torch.Tensor, torch.Tensor] | None = None
        """The rows and positions of the tokens ``forward_hidden`` last returned states of."""
        self._cached: tuple[tuple[int, int], list[Mapping[str, torch.Tensor]]] = ((-1, -1), [])

    @property
    def assembly(self) -> Assembly:
        return self._assembly

    @property
    def stores(self) -> Mapping[str, Any]:
        return {KV_KIND: self.kv, SLOT_KIND: self.slots}

    @property
    def backends(self) -> Mapping[str, Any]:
        return {"layers.ds1017@1": self.layers}

    @property
    def hidden_size(self) -> int:
        return self.cfg.hidden_size

    @property
    def dtype(self) -> str:
        return self._dtype

    def _allocate_engram(self, decl: WeightDecl) -> torch.Tensor | None:
        if ENGRAM.fullmatch(decl.name) is None:
            return None
        if self.host_engram:
            return ds1017_host.allocate(decl.name, decl.shape, self.group)
        # Checkpoint loading and refit write the same tensors the peers will map.
        try:
            import torch.distributed._symmetric_memory as symm_mem
            with torch.inference_mode(False):
                return symm_mem.empty(decl.shape, dtype=torch.uint8, device=torch.device("cuda", torch.cuda.current_device())).zero_()
        except torch.OutOfMemoryError:
            raise
        except (ImportError, NotImplementedError, RuntimeError):
            return None  # Ordinary weight storage remains usable by the DeepEP path.

    def start(self) -> None:
        a = self._assembly
        # What the card holds: the Engram tables on the host do not count.
        on_host = (lambda name: self.host_engram and ENGRAM.fullmatch(name) is not None)
        weights_bytes = sum(math.prod(d.shape) * _DECL_BYTES[d.format] for d in a.weights if not on_host(d.name))
        held_bytes = sum(t.numel() * t.element_size() for name, t in self.weights.bind("").buffers().items()
                         if not on_host(name))
        allocate = self._allocate_engram if self.symmetric_engram or self.host_engram else None
        kv_decls = [s for s in a.states if s.kind == KV_KIND]
        slot_decls = [s for s in a.states if s.kind == SLOT_KIND]
        if weights_bytes > held_bytes > 0:
            # When weights grow in place (e.g. hot-applying eplb.extra_experts), shrink the state pools
            # first so weights + states never transiently exceed holder.mem_fraction.
            self.holder.size(a.states, weights_bytes)
            self.kv.declare(kv_decls)
            self.slots.declare(slot_decls)
            self.weights.declare(a.weights, allocate=allocate)
        else:
            self.weights.declare(a.weights, allocate=allocate)
            self.holder.size(a.states, weights_bytes)
            self.kv.declare(kv_decls)
            self.slots.declare(slot_decls)
        self.weights.load()
        if self.host_engram and self.ranks > 1:  # every rank wrote its part of the shared tables
            import torch.distributed as dist

            dist.barrier()
        self._views = [self.weights.bind(f"layers.{i}.") for i in range(self.cfg.num_hidden_layers)]
        self._views.append(self.weights.bind(""))
        if self.draft:  # after the backbone's and the model's own: weights[num_hidden_layers] stays the top
            self._views += [self.weights.bind(f"{DRAFT}{j}.") for j in range(self.cfg.num_nextn_predict_layers)]
        self.layers.set_tables(self._engram_tables)

    def close(self) -> None:
        """Drop cached views of the weight store and hooks into long-lived services on unload."""
        self._cached = ((-1, -1), [])
        self._views.clear()
        self.placement.stacks = None
        self.layers.set_tables(lambda: ([], []))

    def _engram_tables(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """This rank's rows of the Engram layers' tables, weights and scales, in the layers' order."""
        tables = [self._layer_weights()[i] for i in self.cfg.engram_layer_ids]
        return [t["engram.embed.weight"] for t in tables], [t["engram.embed.scale"] for t in tables]

    # -------------------------------------------------------------- weights

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], params_dict: Mapping[str, torch.Tensor]
                     ) -> set[str]:
        """``convert.py`` for one rank, into the declared tensors: quantized tensors as their bytes, a
        layer's experts into their stacks, ``wo_a`` dequantized, everything else cast. Of what is split
        over the ranks, this rank's part: its experts, and its rows of the Engram tables (given whole,
        or as the rows ``weight_rows`` names)."""
        loaded: set[str] = set()
        stacked: dict[str, set[tuple[int, str, str]]] = {}
        halves: dict[str, torch.Tensor] = {}
        local = self.cfg.tp_local(self.tp).moe_intermediate_size
        padded = self.cfg.expert_inter(self.tp)
        if self.tp > 1:  # the expert stacks' padding: zero weights, scales of 1 (no NaN of e8m0)
            for name, t in params_dict.items():
                if name.startswith("layers.") and ".ffn.experts." in name:
                    t.fill_(127 if name.endswith("packed") else 0)
        for raw, tensor in weights:
            name = checkpoint_name(raw)
            if name.startswith(SKIPPED) or name.endswith("bias_vl") or (name.startswith(DRAFT) and not self.draft):
                continue
            tensor = tp_part(name, tensor, self.tp, self.rank)
            inter = self.cfg.moe_intermediate_size if name.startswith(DRAFT) else local
            einter = self.cfg.moe_intermediate_size if name.startswith(DRAFT) else padded
            expert = EXPERT.fullmatch(name)
            if expert:
                # w1 is the upper half of the ``w13`` stack, w3 the lower; a scale goes in packed.
                matrix, part = expert[3], expert[4]
                stack = f"{expert[1]}.{'w2' if matrix == 'w2' else 'w13'}"
                target = f"{stack}.{'weight' if part == 'weight' else 'packed'}"
                if target in params_dict:
                    rows = slice(einter, einter + inter) if matrix == "w3" else slice(0, tensor.shape[0])
                    data = as_bytes(tensor)
                    # every slot of this rank that starts with it; a draft layer's stacks hold every expert
                    held = (int(expert[2]),) if name.startswith(DRAFT) else self.slots_of.get(int(expert[2]), ())
                    for index in held:
                        if part == "weight":
                            params_dict[target][index, rows, :data.shape[1]].copy_(data)
                        else:
                            packed = formats.pack_scales(data)[:, :data.shape[0]]
                            params_dict[target][index, :packed.shape[0], rows].copy_(packed)
                        stacked.setdefault(stack, set()).add((index, matrix, part))
                continue
            shared = SHARED.fullmatch(name)
            if shared:  # w1 is the upper half of w13, w3 the lower; a scale's rows and its packed rows too
                target = f"{shared[1]}.w13"
                if target + ".weight" in params_dict:
                    lower = shared[2] == "w3"
                    data = as_bytes(tensor)
                    if shared[3] == "weight":
                        params_dict[target + ".weight"][inter * lower:inter * (lower + 1)].copy_(data)
                    else:
                        blocks = inter // formats.BLOCK
                        params_dict[target + ".scale"][blocks * lower:blocks * (lower + 1)].copy_(data)
                        params_dict[target + ".packed"][:, inter * lower:inter * (lower + 1)].copy_(
                            formats.pack_scales(formats.block_rows(data, inter)))
                    halves[f"{target}.{shared[2]}.{shared[3]}"] = data[:0]
                    if all(f"{target}.{m}.{part}" in halves for m in ("w1", "w3") for part in ("weight", "scale")):
                        loaded.update((target + ".weight", target + ".scale", target + ".packed"))
                continue
            if name.endswith(("attn.wo_a.weight", "attn.wo_a.scale")):
                target = name.rsplit(".", 1)[0] + ".weight"
                if target not in params_dict:
                    continue
                if tensor.element_size() != 1:  # already dequantized
                    params_dict[target].copy_(tensor.to(params_dict[target].dtype))
                    loaded.add(target)
                    continue
                halves[name] = as_bytes(tensor)
                weight, scale = halves.get(target), halves.get(target[:-len("weight")] + "scale")
                if weight is not None and scale is not None:
                    params_dict[target].copy_(formats.dequant_fp8(weight, scale).to(params_dict[target].dtype))
                    loaded.add(target)
                    del halves[target], halves[target[:-len("weight")] + "scale"]
                continue
            param = params_dict.get(name)
            if param is None:
                continue
            rows = self.weight_rows(raw)
            if rows is not None:  # this rank's rows of a table: the last rank's part may be short
                if tensor.shape[0] != rows[1] - rows[0]:
                    tensor = tensor[rows[0]:rows[1]]
                data = as_bytes(tensor)
                if self.host_engram:  # the table shared by the ranks: its rows where they are
                    param[rows[0]:rows[1]].copy_(data)
                else:
                    param[:data.shape[0]].copy_(data)
                    param[data.shape[0]:].zero_()
                loaded.add(name)
                continue
            if tuple(param.shape) != tuple(tensor.shape):
                raise ValueError(f"{raw} is {tuple(tensor.shape)} in the checkpoint, {tuple(param.shape)} in the config")
            param.copy_(as_bytes(tensor) if param.dtype == torch.uint8 else tensor.to(param.dtype))
            loaded.add(name)
            if name.endswith("ffn.gate.weight") and name[:-len("weight")] + "bf16" in params_dict:
                params_dict[name[:-len("weight")] + "bf16"].copy_(tensor.to(torch.bfloat16))
                loaded.add(name[:-len("weight")] + "bf16")
            packed = params_dict.get(name[:-len("scale")] + "packed") if name.endswith(".scale") else None
            if packed is not None:
                packed.copy_(formats.pack_scales(formats.block_rows(param, packed.shape[1])))
                loaded.add(name[:-len("scale")] + "packed")
        for marker in ("experts.layout", "dense.layout"):  # as read: the checkpoint's layouts
            if marker in params_dict:
                params_dict[marker].zero_()
                loaded.add(marker)
        if "experts.placed" in params_dict:  # as read: every slot holds the expert the order puts there
            params_dict["experts.placed"].copy_(torch.tensor(self.order, dtype=torch.int32).expand(
                self.cfg.num_hidden_layers, -1))
            loaded.add("experts.placed")
        self._fuse_shared(params_dict, stacked)
        for stack, seen in stacked.items():
            experts = params_dict[stack + ".weight"].shape[0]
            for matrix in (("w2",) if stack.endswith("w2") else ("w1", "w3")):
                count = len({index for index, m, part in seen if m == matrix and part == "weight"}
                            & {index for index, m, part in seen if m == matrix and part == "scale"})
                if count != experts:
                    raise ValueError(f"the checkpoint has {count} of the {experts} experts of "
                                     f"{stack.rsplit('.', 1)[0]}.{matrix}")
            loaded.update((stack + ".weight", stack + ".packed"))
        return loaded

    def _fuse_shared(self, params_dict: Mapping[str, torch.Tensor], stacked: dict[str, set[tuple[int, str, str]]]
                     ) -> None:
        """``shared_fused``: each backbone layer's shared expert (as loaded, FP8 with 32 x 32 block scales) into its
        stacks' last slot in MXFP4 (``formats.quantize_fp4`` of its values), its ``w1`` and ``w3`` where a routed
        expert's go (``w3`` from the padded intermediate on)."""
        if not self.shared_fused:
            return
        einter = self.cfg.expert_inter(self.tp)
        for i in range(self.cfg.num_hidden_layers):
            p = f"layers.{i}.ffn."
            w13, w2 = p + "experts.w13", p + "experts.w2"
            if w13 + ".weight" not in params_dict:
                continue
            slot = params_dict[w13 + ".weight"].shape[0] - 1
            inter = params_dict[p + "shared_experts.w2.weight"].shape[1]
            shared13 = formats.dequant_fp8(params_dict[p + "shared_experts.w13.weight"],
                                           params_dict[p + "shared_experts.w13.scale"])
            for rows, part, matrix in ((slice(0, inter), shared13[:inter], "w1"),
                                       (slice(einter, einter + inter), shared13[inter:], "w3")):
                data, scales = formats.quantize_fp4(part)
                params_dict[w13 + ".weight"][slot, rows, :data.shape[1]].copy_(data)
                packed = formats.pack_scales(scales)[:, :scales.shape[0]]
                params_dict[w13 + ".packed"][slot, :packed.shape[0], rows].copy_(packed)
                stacked.setdefault(w13, set()).update({(slot, matrix, "weight"), (slot, matrix, "scale")})
            data, scales = formats.quantize_fp4(formats.dequant_fp8(params_dict[p + "shared_experts.w2.weight"],
                                                                    params_dict[p + "shared_experts.w2.scale"]))
            params_dict[w2 + ".weight"][slot, :, :data.shape[1]].copy_(data)
            packed = formats.pack_scales(scales)[:, :scales.shape[0]]
            params_dict[w2 + ".packed"][slot, :packed.shape[0], :].copy_(packed)
            stacked.setdefault(w2, set()).update({(slot, "w2", "weight"), (slot, "w2", "scale")})

    def wants_weight(self, raw: str) -> bool:
        """Whether ``load_weights`` reads the checkpoint tensor ``raw``: the weight store does not read
        the others (the layers a cut config leaves out, the draft layers without DSpark, vision)."""
        name = checkpoint_name(raw)
        if name.startswith(SKIPPED) or name.endswith("bias_vl"):
            return False
        if name.startswith(DRAFT):
            return self.draft
        layer = LAYER.match(name)
        if layer is not None and int(layer[1]) >= self.cfg.num_hidden_layers:
            return False
        expert = EXPERT.fullmatch(name)
        return expert is None or int(expert[2]) in self.slots_of

    def weight_rows(self, raw: str) -> tuple[int, int] | None:
        """The rows ``load_weights`` takes of the checkpoint tensor ``raw``, ``None`` for all of it:
        of an Engram table split over the ranks, this rank's. The weight store reads those only."""
        table = ENGRAM.fullmatch(checkpoint_name(raw))
        if table is None or self.ranks == 1 or int(table[1]) not in self.cfg.engram_layer_ids:
            return None
        total = self.cfg.engram_num_embeddings[self.cfg.engram_layer_ids.index(int(table[1]))]
        part = shard(total, self.ranks)
        return min(self.rank * part, total), min((self.rank + 1) * part, total)

    def _layer_weights(self) -> list[Mapping[str, torch.Tensor]]:
        # Tensors made again (generation) or filled again from the checkpoint (fills, a refit too):
        # what is derived from their contents below is derived again.
        key = (self.weights.bind("").generation, self.weights.fills)
        if self._cached[0] != key:
            views = [v.buffers() for v in self._views]
            self._cached = (key, views)
            n = self.cfg.num_hidden_layers
            top, layers = views[n], views[:n] + views[n + 1:]  # the backbone's layers and the draft layers
            # The expert stacks in the layout the routed experts' kernel reads them in: a permutation
            # in place, undone (back to the checkpoint's) when another backend's kernel reads them.
            marker, want = top["experts.layout"], self.layers.experts_layout()
            have = int(marker[0])
            # The dense FP8 weights likewise (``formats.dense_preshuffle``), back to the checkpoint's
            # before the expert stacks move (the fused MoE kernel's order moves the shared expert's rows).
            dense_marker, dense_want = top["dense.layout"], self.layers.dense_layout()
            if dense_want == formats.PRESHUFFLED_DENSE and want == formats.MEGA_LAYOUT:
                raise ValueError("the dense weights preshuffled with the experts in the fused MoE kernel's order: "
                                 "give the layers one backend")
            if int(dense_marker[0]) != formats.CHECKPOINT_DENSE and (int(dense_marker[0]) != dense_want or have != want):
                self._dense_layout(layers, to=False)
                dense_marker.fill_(formats.CHECKPOINT_DENSE)
            if have != want:
                for layer in layers:
                    stack = [layer[f"ffn.experts.{m}.{part}"] for m in ("w13", "w2") for part in ("weight", "packed")]
                    shared = (layer["ffn.shared_experts.w13.weight"], layer["ffn.shared_experts.w13.packed"],
                              layer["ffn.shared_experts.w2.packed"])
                    for layout, to in ((have, False), (want, True)):
                        if layout == formats.MEGA_LAYOUT:
                            formats.expert_layout(*stack, mega=to)
                            formats.shared_layout(*shared, mega=to)
                        elif layout == formats.AITER_LAYOUT:
                            formats.aiter_expert_layout(*stack, aiter=to)
                marker.fill_(want)
            if int(dense_marker[0]) != dense_want:
                self._dense_layout(layers, to=True)
                dense_marker.fill_(dense_want)
            # Where the experts are, as kept with the weights: the checkpoint's order where they were
            # loaded, where EPLB moved them otherwise (a reload of this unit keeps the weights).
            self.placement.start(self.cfg.num_hidden_layers, self.cfg.n_routed_experts,
                                 lambda layer: [views[layer][f"ffn.experts.{m}.{part}"] for m in ("w13", "w2")
                                                for part in ("weight", "packed")],
                                 views[0]["ffn.gate.weight"].device, top["experts.placed"])
        return self._cached[1]

    @staticmethod
    def _dense_layout(layers: list[Mapping[str, torch.Tensor]], to: bool) -> None:
        """Every dense FP8 weight of ``layers`` (a weight with its block scales and packed ones) to the
        preshuffled layout (``to``) or back to the checkpoint's."""
        for layer in layers:
            for name in [n[:-len("packed")] for n in layer if n.endswith(".packed")]:
                if name + "scale" in layer:
                    formats.dense_preshuffle(layer[name + "weight"], layer[name + "scale"], layer[name + "packed"], to)

    # -------------------------------------------------------------- forward

    def idle(self) -> None:
        """A step in which this rank has no rows while other ranks of its group have: its part in
        their forward (``Layers.idle``). The executor calls it for a plan without rows."""
        self.layers.idle(self._layer_weights())
        self.placement.step()

    def prepare_idle(self) -> None:
        self.layers.idle_fetch(self._layer_weights())

    def capture_idle(self, recorder: Any) -> Any:
        if not self.graph_idle or self.ranks == 1 or not self.layers.mega_experts():
            return None
        weights = self._layer_weights()
        with recorder.warmup(), torch.inference_mode():
            self.layers.idle_fetch(weights)
            self.layers.idle_experts(weights)
        with torch.inference_mode(), recorder.capture() as graph:
            self.layers.idle_experts(weights)
        try:
            with recorder.warmup():
                graph.replay()
        except BaseException:
            graph.close()
            raise
        return graph

    def stepped(self) -> None:
        """A forward of this rank's rows was run (or replayed from a graph): the executor calls it
        after each, outside any graph. The experts' placement counts the step, and places them again
        when it is time."""
        self.placement.step()

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor) -> torch.Tensor:
        """``Transformer.forward``: logits ``[rows, vocab]`` in fp32 at each row's last token."""
        return self._forward(input_ids, positions, last_index, None)

    def forward_hidden(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        """``forward`` and what conditions DSpark's draft (``Transformer.forward``'s ``main_hidden``): at
        each of ``dspark_target_layer_ids`` the stream that goes into the layer, its copies averaged,
        side by side ``[tokens, dim * targets]``. With bounded replay the decoder layers run the tokens
        it keeps only: ``hidden_at`` names them (rows and positions)."""
        captured: list[torch.Tensor] = []
        logits = self._forward(input_ids, positions, last_index, captured)
        return logits, torch.cat(captured, dim=-1)

    def _forward(self, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor,
                 captured: list[torch.Tensor] | None) -> torch.Tensor:
        cfg, layers = self.cfg, self.layers
        targets = cfg.dspark_target_layer_ids if captured is not None else ()
        weights = self._layer_weights()
        if layers.mono_step(input_ids.shape[0]):
            return layers.mono_forward(self, input_ids, positions, last_index, captured, weights)
        top = weights[cfg.num_hidden_layers]
        if os.environ.get("RSI_STAMPS") and layers.stamps is None and input_ids.is_cuda:
            from models import ds1017_mono_triton

            layers.stamps = ds1017_mono_triton.Stamps(int(os.environ["RSI_STAMPS"]), input_ids.device)
        if layers.stamps is not None:
            layers.stamps.start()
        st = layers.stamp
        st("start")
        layers.begin(input_ids, positions)
        h = self.embedding.embed(input_ids, top["embed.weight"]).unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous()
        # Each sublayer's mixes give the next sublayer its input: the first takes the stream's first copy.
        pre = layers.hc_pre0(h.shape[0], h.device)
        # A sublayer's output ``x`` waits to be written back to the stream ``h`` with the ``post`` and
        # ``comb`` computed before it ran: the step before the next sublayer does it (DeepInfer's
        # order, one kernel there), or it is done here where the stream itself is needed.
        x: torch.Tensor | None = None
        post = comb = None
        selected_tail = False
        for i in range(cfg.num_hidden_layers):
            w = weights[i]
            st("begin+embed+moe_tail" if i == 0 else "moe")
            if i in cfg.engram_layer_ids:
                h, x = layers.engram_settled(i, x, h, post, comb, w), None
                st("engram")
            at_yoco = i == cfg.n_prefill_layer and layers.layout is not None
            stage_attn = not (at_yoco and layers.compacts_yoco_boundary(h.shape[0]))
            y, h, attn_pre, post, comb = layers.hc_step(x, h, pre, post, comb, w, "attn", stage_attn=stage_attn)
            st("hc_attn")
            if at_yoco:
                y, h, attn_pre, post, comb, last_index = layers.consumer_inputs(y, h, attn_pre, post, comb,
                                                                              last_index, w)
            if i in targets and captured is not None:  # the stream the layer takes, as the reference reads it
                captured.append(h.mean(dim=1))
                self.hidden_at = (layers.step["rows"], layers.step["pos"])
            if i == cfg.num_hidden_layers - 1 and last_index.numel() < input_ids.numel():
                # The last layer still writes all KV. Compute attention outputs for
                # requested positions, retaining one unused lane for the EP collective.
                selected = last_index if last_index.numel() else slice(0, 1)
                x = layers.attention(i, y, w, selected)
                h, attn_pre = h[selected], attn_pre[selected]
                post, comb = post[selected], comb[selected]
                selected_tail = True
            else:
                x = layers.attention(i, y, w)
            st("attention")
            y, h, pre, post, comb = layers.hc_step(x, h, attn_pre, post, comb, w, "ffn")
            st("hc_ffn")
            x = layers.moe(i, y, w)
        st("moe")
        layers.end()
        if selected_tail and not last_index.numel():
            return torch.empty(0, cfg.vocab_size, dtype=torch.float32, device=h.device)
        idx = last_index if not selected_tail and (last_index.numel() < h.shape[0] or layers.layout is not None) else None
        if x is not None and post is not None and comb is not None:
            out = layers.hc_epilogue_norm(x, h, post, comb, pre, top["norm.weight"], idx)
        else:
            if idx is not None:
                h, pre = h[idx], pre[idx]
            out = layers.norm(layers.hc_pre(h, pre), top["norm.weight"])
        st("epilogue")
        logits = layers.head(out, top["head.weight"])
        st("head")
        return logits


def hf_config(path: str, inline: dict[str, Any]) -> dict[str, Any]:
    if path:
        with open(os.path.join(path, "config.json")) as f:
            return json.load(f)
    if not inline:
        raise ValueError("models.ds1017 needs model.path or model.hf_config")
    return inline


class Unit:
    SERVICES = ("state.weights@1", "state.holder@1", "state.kv.paged@1", "state.swa.slots@1", "layers.embedding@1",
                "layers.ds1017@1", "comm.group@1", "expert.placement@1")

    def __init__(self, ctx: Any, config: Any) -> None:
        if not config["weights.path"]:
            raise ValueError("weights.path is empty, and DS 1017 takes no dummy weights: they fill floating-point "
                             "tensors only, and its matrices are stored as FP8 and FP4 bytes with their scales "
                             "(rsinfer checkpoint writes random weights in the checkpoint's formats)")
        cfg = DSConfig.from_hf(hf_config(config["model.path"], dict(config["model.hf_config"])))
        cfg.check()
        host = config["dsv4.engram_placement"] == "host"
        symmetric = (ctx.use("comm.group@1").device_group is not None and config["dsv4.backend"] in ("auto", "deepinfer")
                     and config["deepinfer.nvlink_engram"] and not host)
        self.model = DeepseekV41ForCausalLM(cfg, config["model.dtype"], config["state.kv.page_size"],
                                            {name: ctx.use(name) for name in self.SERVICES}, symmetric_engram=symmetric,
                                            graph_idle=config["dsv4.graph_idle_experts"],
                                            draft=config["spec.algorithm"] == "dspark", spare=config["dsv4.slot_spare"],
                                            tp=config["dsv4.tp"], host_engram=host,
                                            kv_layout=config["dsv4.kv_layout"], shared_fused=config["dsv4.shared_fused"])
        ctx.effect(lambda: self.model.close, label="model caches and layer hooks")
        ctx.register("state.weights@1", self.model.load_weights, label="load_weights")
        self.model.start()
        ctx.provide("model@1", self.model)
