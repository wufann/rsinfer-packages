"""DS 1017 decode steps on the AMD monokernel (``dsv4.mono``): sgl-amd-mono's DeepSeek-V4.1-Flash launches
(``sgl_amd_mono.deepseek_v41.gfx950.runner.DSV41MonoRunner``, Apache-2.0; adapted from ROCm/ATOM), two a
layer, driven as its SGLang glue drives them (``deepseek_v41/spec.py``: ``_launch``, ``_Built._backbone``)
with this engine's states and steps in place of SGLang's. A library of ``layers.ds1017``, not a unit.

- K1 folds the previous layer's pending post into the residual, runs the attention seam and front, and
  writes the step's window records (SGLang's V4 records, one a page: ``dsv4.kv_layout = v4``) at the
  ring rows the step names; K2 runs the attention core over the window and the chosen latents, wo_a,
  wo_b, the reduce over the ranks, the FFN seam, the MoE and the all-reduce (tensor parallel over
  every rank of the group, ``dsv4.tp`` 2 or 4; the runner's own peer memory).
- An index source: K1 writes its normed input and ``qr``; this engine's compressor and indexer run on
  them (``Layers._compressed``, as the attention does), and K2 builds its key table from their choice.
- An Engram layer takes the settled residual: this engine's ``hc_post`` and Engram first.
- DSpark's targets: K1 writes the mean of the residual it rebuilds where the draft reads it.
- After the last layer, this engine's epilogue (``hc_epilogue_norm``) and head.

A step of 1 to 48 tokens (``runner.supports``): wider ones run the layers' own path. Weights as the
launches read them are views of the model's (the expert stacks in aiter's layout, dense FP8 row-major:
``dsv4.backend = aiter``), but for ``wqkv`` (wq_a over wkv) and wo_a back in MXFP8 (``mxfp8_exact``)."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch

Weights = Mapping[str, torch.Tensor]
E4M3 = torch.float8_e4m3fn


def region(name: str) -> Any:
    """A labelled range for the step profile (``RSI_MONO_PROFILE``); free otherwise."""
    return torch.profiler.record_function(name)


class DecodeIndex:
    """A decode step's indexer as SGLang's ROCm decode runs it, for the monokernel's steps (``Mono.select``) and the
    layers' own (``Layers._index``): the scores of each row's latents up to its length only, the query's rotation
    and FP4 quantization, the head weights' scale and the candidate blocks in the scores' kernel
    (``ds1017_mono_triton.index_scores``), SGLang's candidate blocks (``select_candidate_blocks_hip``) and top-k
    (``topk_transform_paged_hip``, the 512 best as cache rows). A captured step's width is the longest context's;
    the kernels stop at each row's length, so the scores past it are never written nor read."""

    def __init__(self) -> None:
        self._topk: tuple[Any, Any] | None = None
        self._usable: bool | None = None

    def usable(self, device: torch.device) -> bool:
        """On ROCm with SGLang's kernels at hand (``RSI_DECODE_INDEX=0``: never)."""
        if self._usable is None:
            self._usable = False
            if device.type == "cuda" and torch.version.hip and os.environ.get("RSI_DECODE_INDEX", "1") == "1":
                try:
                    self.sglang_topk()
                    self._usable = True
                except ImportError:
                    pass
        return self._usable

    def sglang_topk(self) -> tuple[Any, Any]:
        """SGLang's ``select_candidate_blocks_hip`` and ``topk_transform_paged_hip``. Importing SGLang replaces
        ``triton.next_power_of_2`` with a plain function (``srt/utils/triton_utils.py``), and a kernel that calls
        it inside (aiter's ``mhc_fused_post_pre_delayed_rmsnorm``) no longer compiles: Triton's own is put back."""
        if self._topk is None:
            import triton  # pyright: ignore[reportMissingImports]

            own = triton.next_power_of_2
            try:
                from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import (  # pyright: ignore[reportMissingImports]
                    select_candidate_blocks_hip,
                    topk_transform_paged_hip,
                )
            finally:
                triton.next_power_of_2 = own
            self._topk = (select_candidate_blocks_hip, topk_transform_paged_hip)
        return self._topk

    def choose(self, L: Any, i: int, ratio: int, iq: torch.Tensor, raw_w: torch.Tensor, keys: torch.Tensor,
               entries: int, lens: torch.Tensor, pages: torch.Tensor, candidates: torch.Tensor | None
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Layer ``i``'s choice for its rows: ``iq`` ``[rows, heads * dim]`` its indexer's queries before rotation,
        ``raw_w`` ``[rows, heads]`` its head weights before their scale, ``keys`` its index keys' pages, ``lens``
        each row's latents, ``pages`` its pages, ``candidates`` the candidate source's blocks (a byte a block,
        ``candidate_bitmap``) for the layers after it. Returns the table ``[rows, index_topk]`` int32 of cache
        rows (-1 past the count), each row's count, and the candidate source's blocks (None elsewhere)."""
        from models import ds1017_mono_triton

        cfg = L.cfg
        M, device = iq.shape[0], iq.device
        h, d, rd, topk = cfg.index_n_heads, cfg.index_head_dim, cfg.qk_rope_head_dim, cfg.index_topk
        width = L.extent[ratio]
        block = cfg.candidate_block_size
        # every reader stops at the row's length: the width rounds up to whole rows of 16 bytes for the top-k, and
        # of 4 candidate blocks' scores for the candidates' own top-k
        scores = torch.empty((M, max(64, -(-width // 64) * 64)), dtype=torch.float32, device=device)  # an empty one: stride 1
        users = 0 <= cfg.candidate_source_layer_id < i and candidates is not None
        ds1017_mono_triton.index_scores(iq, raw_w, d ** -0.5 * h ** -0.5, L.cos_sin(i, device), L.step["pos32"][:M],
                                        keys, entries, pages, lens, scores[:, :width], candidates if users else None,
                                        block, rd)
        width = scores.shape[1]
        select_candidate_blocks_hip, topk_transform_paged_hip = self.sglang_topk()
        chosen = None
        if i == cfg.candidate_source_layer_id:
            ids = select_candidate_blocks_hip(scores, lens, topk_blocks=cfg.candidate_topk_blocks, block_size=block).ids
            chosen = ds1017_mono_triton.candidate_bitmap(ids, -(-width // block))
        table = torch.empty((M, topk), dtype=torch.int32, device=device)
        topk_transform_paged_hip(scores, lens, pages, table, entries, None)
        return table, lens.clamp(max=topk), chosen


class Mono:
    """One rank's monokernel launches and the layers' tensors they read."""

    def __init__(self, layers: Any, tp: int, rank: int, device: torch.device, shuffled: bool = False) -> None:
        from sgl_amd_mono.deepseek_v41.gfx950.runner import DSV41MonoRunner  # pyright: ignore[reportMissingImports]

        self.layers, self.tp, self.rank = layers, tp, rank
        # group None: torch.distributed's default (gloo) group, every rank: the peer handles' exchange
        self.shuffled = shuffled
        """The dense FP8 weights in aiter's (16, 16) preshuffle (``dense.layout``, the flydsl backend's): K1 and K2
        read wqkv, wq_b and wo_b so (as SGLang's ``a8w8_blockscale_bpreshuffle`` leaves them), and the shared
        expert row-major (a copy)."""
        self.runner = DSV41MonoRunner(tp, rank, None, device, shuffled=shuffled)
        self.runner.token_par_on = os.environ.get("RSI_MONO_TOKEN_PAR", "1") == "1"
        """Steps of 12 rows or more (an even split) token parallel, as SGLang's (``token_par``): each rank runs the
        per-row stages of its share of the rows, and the head's input rows are gathered from their owners."""
        self.generation: tuple[int, int] | None = None
        self.tensors: list[tuple[Any, Any, Any]] = []
        self.head: torch.Tensor | None = None
        self.qk: dict[int, torch.Tensor] = {}
        self.timing = os.environ.get("RSI_MONO_TIMING") == "1" and not torch.cuda.is_current_stream_capturing()
        """Eager steps synchronized around each launch, the times printed (a diagnosis, not a mode to serve in)."""
        self.skip = set(filter(None, os.environ.get("RSI_MONO_SKIP", "").split(",")))
        """``RSI_MONO_SKIP=select,engram,head,compress``: leave those parts out (wrong tokens; a timing
        diagnosis of a captured step, where no profiler sees the kernels)."""
        self.profile_at = int(os.environ.get("RSI_MONO_PROFILE", "0"))
        """``RSI_MONO_PROFILE=n``: the n-th eager step's device kernels, summed by name, printed (a diagnosis)."""
        self.steps = 0
        self.capture: torch.Tensor | None = None
        """DSpark's captures ``[48, targets * dim]``: K1 writes each target layer's block."""

    @staticmethod
    def supports(tokens: int) -> bool:
        from sgl_amd_mono.deepseek_v41.gfx950.runner import DSV41MonoRunner  # pyright: ignore[reportMissingImports]

        return DSV41MonoRunner.supports(tokens)

    # ------------------------------------------------------------------ weights

    def weights(self, weights: Sequence[Weights], key: tuple[int, int]) -> list[tuple[Any, Any, Any]]:
        """Each backbone layer's (K1, K2, FFN) tensors, made again when the model's are (``key``)."""
        if self.generation == key:
            return self.tensors
        from sgl_amd_mono.deepseek_v41.gfx950.attention.plan import Dims  # pyright: ignore[reportMissingImports]
        from sgl_amd_mono.deepseek_v41.gfx950.runner import (  # pyright: ignore[reportMissingImports]
            FFNWeights,
            K1Weights,
            K2Weights,
        )
        from sgl_amd_mono.deepseek_v41.gfx950.weights import mxfp8_exact  # pyright: ignore[reportMissingImports]

        L, d = self.layers, Dims(self.tp)
        out = []
        with torch.inference_mode(False):
            for i in range(L.cfg.num_hidden_layers):
                w = weights[i]
                table = L.cos_sin(i, w["attn_norm.weight"].device)
                k1 = K1Weights(
                    hc_fn=w["hc_attn_fn"], hc_scale=w["hc_attn_scale"], hc_base=w["hc_attn_base"],
                    norm=w["attn_norm.weight"],
                    wqkv=torch.cat([w["attn.wq_a.weight"], w["attn.wkv.weight"]]).view(E4M3),
                    wqkv_s=torch.cat([w["attn.wq_a.scale"], w["attn.wkv.scale"]]),
                    q_norm=w["attn.q_norm.weight"], kv_norm=w["attn.kv_norm.weight"],
                    wqb=w["attn.wq_b.weight"].view(E4M3), wqb_s=w["attn.wq_b.scale"], cos_sin=table)
                k1.check(d)
                woa, woa_s = mxfp8_exact(w["attn.wo_a.weight"].reshape(d.groups * 1024, d.group_k), f"layer {i} wo_a")
                k2 = K2Weights(woa=woa, woa_s=woa_s, wob=w["attn.wo_b.weight"].view(E4M3), wob_s=w["attn.wo_b.scale"],
                               sink=w["attn.attn_sink"].float().contiguous(), cos_sin=table)
                k2.check(d)
                experts = L.cfg.n_routed_experts  # a fused shared expert's slot after them is not the monokernel's
                w13, w2 = w["ffn.experts.w13.weight"][:experts], w["ffn.experts.w2.weight"][:experts]
                ffn = FFNWeights(
                    hc_ffn_fn=w["hc_ffn_fn"], hc_ffn_scale=w["hc_ffn_scale"], hc_ffn_base=w["hc_ffn_base"],
                    ffn_norm=w["ffn_norm.weight"], gate_w=w["ffn.gate.bf16"], bias=w["ffn.gate.bias"].float(),
                    w13=w13.view(torch.float4_e2m1fn_x2),
                    w13_s=w["ffn.experts.w13.packed"][:experts].reshape(experts * w13.shape[1], -1),
                    w2=w2.view(torch.float4_e2m1fn_x2),
                    w2_s=w["ffn.experts.w2.packed"][:experts].reshape(experts * w2.shape[1], -1),
                    sgu=self.row_major(w["ffn.shared_experts.w13.weight"]).view(E4M3),
                    sgu_s=w["ffn.shared_experts.w13.scale"],
                    sw2=self.row_major(w["ffn.shared_experts.w2.weight"]).view(E4M3), sw2_s=w["ffn.shared_experts.w2.scale"])
                ffn.check(self.tp, experts)
                out.append((k1, k2, ffn))
            # Engram's q and k weights multiplied, as its gate takes them
            self.qk = {i: (weights[i]["engram.q_weight"].float() * weights[i]["engram.k_weight"].float()).contiguous()
                       for i in L.cfg.engram_layer_ids}
            # this rank's part of the vocabulary of the head, in bf16, as SGLang's ParallelLMHead holds it (the
            # model's is fp32 and whole, as convert.py makes it); the ranks' logits are gathered after it
            head = weights[L.cfg.num_hidden_layers]["head.weight"]
            part = head.shape[0] // self.tp
            self.head = head[self.rank * part:(self.rank + 1) * part].to(torch.bfloat16).contiguous()
        self.generation, self.tensors = key, out
        return out

    # ------------------------------------------------------------------ the step

    def row_major(self, weight: torch.Tensor) -> torch.Tensor:
        """A dense FP8 weight row-major: itself, or a copy undoing the (16, 16) preshuffle
        (``formats.dense_preshuffle``)."""
        from kernels import ds1017_formats as formats

        n, k = weight.shape
        if not self.shuffled or not formats.preshuffle_fits(n, k):
            return weight
        return weight.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k).contiguous()

    def keys(self, tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Each token's window as the launches take it: its ring rows oldest first ``[tokens, window]``
        (int32, ``-1`` past its count) and the count ``[tokens]``."""
        L, step = self.layers, self.layers.step
        if step.get("window_cnt") is not None and step["window"].dtype == torch.int32:
            # ``begin``'s one kernel made them: the newest first, ``-1`` past the count (K1 reads the count's first)
            return step["window"][:tokens], step["window_cnt"][:tokens]
        win, ring = L.cfg.sliding_window, L.ring
        pos, slot = step["pos32"][:tokens], step["slot32"][:tokens]
        count = (pos + 1).clamp(max=win)
        at = pos[:, None] - count[:, None] + 1 + torch.arange(win, dtype=torch.int32, device=pos.device)
        rows = torch.where(at <= pos[:, None], slot[:, None] * ring + at.remainder(ring), -1)
        return rows.to(torch.int32).contiguous(), count.to(torch.int32).contiguous()

    def logits(self, out: torch.Tensor) -> torch.Tensor:
        """The head over the vocabulary split among the ranks: each rank's part, one all-gather, then the parts
        side by side in fp32 ``[rows, vocab]`` (every rank samples from the same logits)."""
        import torch.distributed as dist

        assert self.head is not None
        local = torch.nn.functional.linear(out, self.head)
        rows, part = local.shape
        every = torch.empty((self.tp * rows, part), dtype=local.dtype, device=local.device)
        dist.all_gather_into_tensor(every, local, group=self.layers.group.device_group)
        logits = torch.empty((rows, self.tp * part), dtype=torch.float32, device=local.device)
        logits.view(rows, self.tp, part).copy_(every.view(self.tp, rows, part).transpose(0, 1))
        return logits

    def gather_rows(self, t: torch.Tensor) -> torch.Tensor:
        """A token-parallel step's ``t`` ``[rows, ...]`` with every row from the rank that owns it (rank r rows
        r rows / tp to (r + 1) rows / tp): one all-gather."""
        import torch.distributed as dist

        n = t.shape[0] // self.tp
        every = torch.empty_like(t)
        dist.all_gather_into_tensor(every, t[self.rank * n:(self.rank + 1) * n].contiguous(),
                                    group=self.layers.group.device_group)
        return every

    def engram(self, i: int, pending: tuple[Any, torch.Tensor, Any, Any], w: Weights) -> torch.Tensor:
        """``Engram.forward`` on the stream the pending post settles (``compose.engram`` after ``hc_post``), in four
        kernels: the table rows gathered and dequantized where they are, ``wkv``'s FP8 GEMM (two), and the post and
        the gate fused (``ds1017_mono_triton``)."""
        from models import ds1017_host, ds1017_mono_triton

        L = self.layers
        cfg = L.cfg
        index = cfg.engram_layer_ids.index(i)
        ids = L.step["hashes"][:, index]
        tables, scales = L.tables()
        width, sw = tables[index].shape[-1], scales[index].shape[-1]
        rows = ds1017_mono_triton.engram_rows(*ds1017_host.device_addresses(tables[index], scales[index],
                                                                            L.host_addresses), ids, width, sw)
        kv = L.k("ds.linear_fp8@1")(rows, w["engram.wkv.weight"], w["engram.wkv.scale"], w["engram.wkv.packed"])
        x, res, post, comb = pending
        return ds1017_mono_triton.post_gate(x, res, post, comb, kv, self.qk[i], cfg.rms_norm_eps)

    def compress(self, i: int, ratio: int, normed: torch.Tensor, w: Weights, pool: Weights, entries: int
                 ) -> torch.Tensor | None:
        """``Layers._compress`` of a decode step of one token a row, in fewer kernels: a ratio-one source's wkv and
        its indexer's head weights in one GEMM (the weights returned), a pooling source's kv and gate in one fp32
        GEMM and the ring's update and the pooling in one kernel (``ds1017_mono_triton.compress_decode``); then the
        latent's and the index key's stores as the layers make them."""
        from models import ds1017_mono_triton

        L = self.layers
        cfg, step = L.cfg, L.step
        M = normed.shape[0]
        linear = L.k("ds.linear@1")
        raw_w = None
        if ratio == 1:
            wkv, widx = w["attn.compressor.wkv.weight"], w["attn.indexer.weights_proj.weight"]
            out = linear(normed, L._merged_linear("c1_idx", wkv, widx))
            pre, raw_w = out[:, :wkv.shape[0]], out[:, wkv.shape[0]:]
            first_c, dest = step["pos32"][:M], step["tok_slot32"][:M]
        else:
            wkv, wgate = w["attn.compressor.wkv.weight"], w["attn.compressor.wgate.weight"]
            kvg = linear(normed.float(), L._merged_linear("kv_gate", wkv, wgate))
            kv, score = kvg[:, :wkv.shape[0]], kvg[:, wkv.shape[0]:]
            state = L.slots.bind(i).buffers()["cstate"]
            pre = ds1017_mono_triton.compress_decode(score, kv, state, step["slot32"][:M], step["pos32"][:M], ratio)
            fc, dc = step["comp_dest", ratio]
            first_c, dest = fc[:M], dc[:M]
        store = L.k("ds.store_cache@1")
        freqs, rd, eps = L.cos_sin(i, normed.device), cfg.qk_rope_head_dim, cfg.rms_norm_eps
        latent = store(pre, w["attn.compressor.norm.weight"], eps, freqs, first_c, rd, pool["kv"], dest, L.lat_fmt,
                       entries, True)
        store(linear(latent, w["attn.indexer.wk.weight"]), w["attn.indexer.k_norm.weight"], eps, freqs, first_c, rd,
              pool["ik"], dest, "key", entries)
        return raw_w

    def select(self, i: int, ratio: int, normed: torch.Tensor, qr: torch.Tensor, w: Weights
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """An index source between K1 and K2, as SGLang's decode does it (``spec.py``'s ``_select``): a KV
        source compresses its normed input (``Layers._compress``); the indexer scores each row's latents up to
        its length only (a captured step's width is the longest context's), and SGLang's top-k
        (``topk_transform_paged_hip``) writes the 512 best as cache rows straight into K2's table. The
        candidate source also picks its blocks (``select_candidate_blocks_hip``), which the indexers after it
        choose in. A step whose rows all fit the top-k (``Layers.scored`` False) scores nothing: SGLang's
        ``low_ratio_decode_rows_are_identity``. Returns the table ``[rows, 512]`` int32 and each row's count."""
        from sgl_amd_mono.deepseek_v41.gfx950.attention.plan import TOPK  # pyright: ignore[reportMissingImports]

        from models import ds1017_mono_triton

        L = self.layers
        cfg, step = L.cfg, L.step
        M = normed.shape[0]
        source = cfg.kv_source(i)
        pool = L.kv.bind(source).buffers()
        entries = L.kv.page_size // ratio
        raw_w = None
        if i == source and "compress" not in self.skip:
            with region("mono.compress"):
                if L.spare or step.get(("comp_dest", 2)) is None:  # rows of several tokens: the layers' own
                    L._compress(i, normed, w, pool, entries)
                else:
                    raw_w = self.compress(i, ratio, normed, w, pool, entries)
        pos32 = step["pos32"][:M]
        lens = self.lens.get(ratio)
        if lens is None and step.get(("lens32", ratio)) is not None:
            lens = self.lens[ratio] = step["lens32", ratio][:M]
        if lens is None:
            lens = self.lens[ratio] = torch.div(pos32 + 1, ratio, rounding_mode="floor").to(torch.int32).contiguous()
        pages = step["pages32"][:M]
        if not L.scored:  # every row's context fits the top-k: all of it, in order, unscored (``Layers.scored``)
            with region("mono.topk"):
                return ds1017_mono_triton.every_row(pages, lens, entries, TOPK)
        with region("mono.index_q"):
            iq = L.k("ds.linear_fp8@1")(qr, w["attn.indexer.wq_b.weight"], w["attn.indexer.wq_b.scale"],
                                         w["attn.indexer.wq_b.packed"])
            if raw_w is None:
                raw_w = L.k("ds.linear@1")(normed, w["attn.indexer.weights_proj.weight"])
        with region("mono.scores"):
            table, count, candidates = L.decode_index.choose(L, i, ratio, iq, raw_w, pool["ik"], entries, lens, pages,
                                                             self.candidates)
        if candidates is not None:
            self.candidates = candidates
        return table, count

    def forward(self, model: Any, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor,
                captured: list[torch.Tensor] | None, weights: Sequence[Weights]) -> torch.Tensor:
        """``_forward`` of a decode step (``DeepseekV41ForCausalLM``): logits at ``last_index``."""
        self.steps += 1
        if self.steps != self.profile_at or torch.cuda.is_current_stream_capturing():
            return self._forward(model, input_ids, positions, last_index, captured, weights)
        from torch.profiler import ProfilerActivity, profile

        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            out = self._forward(model, input_ids, positions, last_index, captured, weights)
            torch.cuda.synchronize()
        regions = [(a.key, a.device_time_total, a.count) for a in prof.key_averages() if a.key.startswith("mono.")]
        events = [e for e in (prof.events() or []) if e.device_type.name == "CUDA"]
        total: dict[str, list[float]] = {}
        for e in events:
            t = total.setdefault(e.name[:90], [0.0, 0])
            t[0] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
            t[1] += 1
        busy = sum(t[0] for t in total.values())
        lines = [f"ds1017_mono profile: {input_ids.shape[0]} tokens, {len(events)} kernels, {busy / 1e3:.2f} ms on the device"]
        for name, us, n in sorted(regions, key=lambda r: -r[1]):
            lines.append(f"  region {us / 1e3:8.3f} ms {n:4d}x {name}")
        # each region's kernels, from the first instance of it
        inside: dict[str, dict[str, list[float]]] = {}

        def walk(e: Any, into: dict[str, list[float]]) -> None:
            for k in getattr(e, "kernels", []) or []:
                t = into.setdefault(k.name[:80], [0.0, 0])
                t[0] += k.duration
                t[1] += 1
            for c in e.cpu_children:
                walk(c, into)

        for e in prof.events() or []:
            if e.name.startswith("mono.") and e.name not in ("mono.k1", "mono.k2") and e.device_type.name == "CPU":
                walk(e, inside.setdefault(e.name, {}))
        for name, ks in inside.items():
            lines.append(f"  in {name}: " + "; ".join(f"{k} {us:.1f}us x{n}" for k, (us, n) in
                                                     sorted(ks.items(), key=lambda kv: -kv[1][0])[:12]))
        for name, (us, n) in sorted(total.items(), key=lambda kv: -kv[1][0])[:25]:
            lines.append(f"  {us / 1e3:8.3f} ms {n:5d}x {name}")
        print("\n".join(lines), file=sys.stderr, flush=True)
        return out

    def _forward(self, model: Any, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor,
                 captured: list[torch.Tensor] | None, weights: Sequence[Weights]) -> torch.Tensor:
        L, r = self.layers, self.runner
        cfg = L.cfg
        n = cfg.num_hidden_layers
        top = weights[n]
        tensors = self.weights(weights, (model.weights.bind("").generation, model.weights.fills))
        targets = sorted(cfg.dspark_target_layer_ids) if captured is not None else []
        self.times: list[tuple[int, bool, float, float, float, float]] = []
        start = self._tick(True)
        with region("mono.begin"):
            L.begin(input_ids, positions)
        step = L.step
        self.lens: dict[int, torch.Tensor] = {}
        self.candidates: torch.Tensor | None = None
        tables: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        """Ratio -> the last index source's top-k table: the layers after it read the same."""
        M = input_ids.shape[0]
        dim = cfg.hidden_size
        # token parallel: no DSpark captures (their rows would want gathering too) and every row's logits
        tok_par = captured is None and last_index.numel() >= M and r.tok_par(M)
        h = model.embedding.embed(input_ids, top["embed.weight"]).unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous()
        pending: tuple[Any, torch.Tensor, Any, Any] = (None, h, None, None)
        pre = r.first_pre[:M]
        pos = step["pos"][:M].long().contiguous()
        slot = step["ring_slot32"][:M]
        with region("mono.keys"):
            win_rows, win_count = self.keys(M)
        before = self._tick() - start
        t3 = start
        if targets and self.capture is None:
            self.capture = h.new_empty(48, len(targets) * dim)
        for i in range(n):
            w, (k1, k2, ffn) = weights[i], tensors[i]
            te = self._tick(True)
            if i in cfg.engram_layer_ids and "engram" not in self.skip:
                x, res, post, comb = pending
                with region("mono.engram"):
                    pending = (None, self.engram(i, pending, w), None, None)
            ratio = cfg.ratio(i)
            index = ratio > 0 and cfg.index_source(i) == i
            if ratio and not index:
                topk = tables[ratio]
            else:  # a window-only layer reads none; an index source's choice comes after K1
                topk = (r.no_topk, r.no_topk_lens)
            keys = (win_rows, win_count, *topk)
            ring = L.slots.bind(i).buffers()["ring"]
            swa = ring.view(-1, ring.shape[-1])
            aux = None
            if i in targets:
                assert self.capture is not None and captured is not None
                j = targets.index(i)
                aux = self.capture[:M, j * dim:(j + 1) * dim]
                captured.append(aux)
                model.hidden_at = (step["rows"], step["pos"])
            x, res, post, comb = pending
            t0 = self._tick(True)
            with region("mono.k1"):
                r.k1(k1, x, res.contiguous(), post, comb, pre, pos, slot, swa, 1, keys, index=index, tok_par=tok_par,
                     aux=aux)
            t1 = self._tick()
            if index and "select" in self.skip:
                tables[ratio] = (r.no_topk[:M], r.no_topk_lens[:M])
                keys = (win_rows, win_count, *tables[ratio])
            elif index:
                tables[ratio] = self.select(i, ratio, r.normed[:M], r.qr[:M], w)
                keys = (win_rows, win_count, *tables[ratio])
            comp = None
            if ratio:
                pool = L.kv.bind(cfg.kv_source(i)).buffers()["kv"]
                comp = pool.view(-1, pool.shape[-1])
            t2 = self._tick(True)
            with region("mono.k2"):
                out = r.k2(k2, ffn, M, pos, swa, 1, comp, 1, slot=slot, keys=keys, index=index, tok_par=tok_par)
            t3 = self._tick()
            if self.timing:
                self.times.append((i, index, t0 - te, t1 - t0, t2 - t1, t3 - t2))
            x, res, post, comb, pre = out
            pending = (x, res, post.view(M, -1), comb)
        L.end()
        x, res, post, comb = pending
        idx = last_index if last_index.numel() < M else None
        if x is None:  # the last layer an Engram one with nothing after it: not DS4.1
            raise RuntimeError("monokernel step: the last layer left no pending post")
        with region("mono.head"):
            from kernels import ds1017_triton

            out = ds1017_triton.hc_epilogue_norm(x, res, post, comb, pre, top["norm.weight"], cfg.rms_norm_eps, idx)
            if tok_par:  # each rank's rows from it alone
                out = self.gather_rows(out)
            logits = self.logits(out) if "head" not in self.skip else torch.zeros(
                out.shape[0], cfg.vocab_size, dtype=torch.float32, device=out.device)
        if self.timing and not torch.cuda.is_current_stream_capturing():
            end = self._tick()
            total, tail = end - start, end - t3
            parts = []
            for kind in (False, True):
                rows = [t for t in self.times if t[1] == kind]
                if rows:
                    avg = [1e3 * sum(t[j] for t in rows) / len(rows) for j in (2, 3, 4, 5)]
                    parts.append(f"{'index' if kind else 'other'} x{len(rows)} avg ms: pre {avg[0]:.3f} K1 {avg[1]:.3f} "
                                 f"glue {avg[2]:.3f} K2 {avg[3]:.3f}")
            print(f"ds1017_mono: {M} tokens {1e3 * total:.2f} ms (synchronized, ranks barriered): before {1e3 * before:.2f}, "
                  f"after {1e3 * tail:.2f}; " + "; ".join(parts), file=sys.stderr, flush=True)
        return logits

    def _tick(self, barrier: bool = False) -> float:
        """With ``timing``: the device synchronized, and with ``barrier`` the ranks too (a launch then starts on
        every rank at once: its time is its own, not a wait for a slower rank)."""
        if self.timing and not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize()
            if barrier:
                import torch.distributed as dist

                dist.barrier()
        return time.perf_counter()
