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


class Mono:
    """One rank's monokernel launches and the layers' tensors they read."""

    def __init__(self, layers: Any, tp: int, rank: int, device: torch.device) -> None:
        from sgl_amd_mono.deepseek_v41.gfx950.runner import DSV41MonoRunner  # pyright: ignore[reportMissingImports]

        self.layers, self.tp = layers, tp
        # group None: torch.distributed's default (gloo) group, every rank: the peer handles' exchange
        self.runner = DSV41MonoRunner(tp, rank, None, device, shuffled=False)
        self.runner.token_par_on = False  # a rank computes every row: no gather after the last layer
        self.generation: tuple[int, int] | None = None
        self.tensors: list[tuple[Any, Any, Any]] = []
        self.timing = os.environ.get("RSI_MONO_TIMING") == "1" and not torch.cuda.is_current_stream_capturing()
        """Eager steps synchronized around each launch, the times printed (a diagnosis, not a mode to serve in)."""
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
                w13, w2 = w["ffn.experts.w13.weight"], w["ffn.experts.w2.weight"]
                experts = w13.shape[0]
                ffn = FFNWeights(
                    hc_ffn_fn=w["hc_ffn_fn"], hc_ffn_scale=w["hc_ffn_scale"], hc_ffn_base=w["hc_ffn_base"],
                    ffn_norm=w["ffn_norm.weight"], gate_w=w["ffn.gate.bf16"], bias=w["ffn.gate.bias"].float(),
                    w13=w13.view(torch.float4_e2m1fn_x2),
                    w13_s=w["ffn.experts.w13.packed"].view(experts * w13.shape[1], -1),
                    w2=w2.view(torch.float4_e2m1fn_x2),
                    w2_s=w["ffn.experts.w2.packed"].view(experts * w2.shape[1], -1),
                    sgu=w["ffn.shared_experts.w13.weight"].view(E4M3), sgu_s=w["ffn.shared_experts.w13.scale"],
                    sw2=w["ffn.shared_experts.w2.weight"].view(E4M3), sw2_s=w["ffn.shared_experts.w2.scale"])
                ffn.check(self.tp, experts)
                out.append((k1, k2, ffn))
        self.generation, self.tensors = key, out
        return out

    # ------------------------------------------------------------------ the step

    def keys(self, tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Each token's window as the launches take it: its ring rows oldest first ``[tokens, window]``
        (int32, ``-1`` past its count) and the count ``[tokens]``."""
        L, step = self.layers, self.layers.step
        win, ring = L.cfg.sliding_window, L.ring
        pos, slot = step["pos32"][:tokens], step["slot32"][:tokens]
        count = (pos + 1).clamp(max=win)
        at = pos[:, None] - count[:, None] + 1 + torch.arange(win, dtype=torch.int32, device=pos.device)
        rows = torch.where(at <= pos[:, None], slot[:, None] * ring + at.remainder(ring), -1)
        return rows.to(torch.int32).contiguous(), count.to(torch.int32).contiguous()

    def chosen(self, chosen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The indexer's choice (cache rows ascending, ``-1`` after them) as K2's top-k table: 512 wide
        (``TOPK``), int32, and how many a token has."""
        from sgl_amd_mono.deepseek_v41.gfx950.attention.plan import TOPK  # pyright: ignore[reportMissingImports]

        c = chosen.to(torch.int32)
        if c.shape[1] < TOPK:
            c = torch.nn.functional.pad(c, (0, TOPK - c.shape[1]), value=-1)
        return c.contiguous(), (c >= 0).sum(-1, dtype=torch.int32)

    def forward(self, model: Any, input_ids: torch.Tensor, positions: torch.Tensor, last_index: torch.Tensor,
                captured: list[torch.Tensor] | None, weights: Sequence[Weights]) -> torch.Tensor:
        """``_forward`` of a decode step (``DeepseekV41ForCausalLM``): logits at ``last_index``."""
        self.steps += 1
        if self.steps != self.profile_at or torch.cuda.is_current_stream_capturing():
            return self._forward(model, input_ids, positions, last_index, captured, weights)
        from torch.profiler import ProfilerActivity, profile

        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            out = self._forward(model, input_ids, positions, last_index, captured, weights)
            torch.cuda.synchronize()
        events = [e for e in (prof.events() or []) if e.device_type.name == "CUDA"]
        total: dict[str, list[float]] = {}
        for e in events:
            t = total.setdefault(e.name[:90], [0.0, 0])
            t[0] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
            t[1] += 1
        busy = sum(t[0] for t in total.values())
        lines = [f"ds1017_mono profile: {input_ids.shape[0]} tokens, {len(events)} kernels, {busy / 1e3:.2f} ms on the device"]
        for name, (us, n) in sorted(total.items(), key=lambda kv: -kv[1][0])[:40]:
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
        self.times: list[tuple[int, float, float, float]] = []
        start = self._tick()
        L.begin(input_ids, positions)
        step = L.step
        M = input_ids.shape[0]
        dim = cfg.hidden_size
        h = model.embedding.embed(input_ids, top["embed.weight"]).unsqueeze(1).expand(-1, cfg.hc_mult, -1).contiguous()
        pending: tuple[Any, torch.Tensor, Any, Any] = (None, h, None, None)
        pre = r.first_pre[:M]
        pos = step["pos"][:M].long().contiguous()
        slot = step["ring_slot32"][:M]
        win_rows, win_count = self.keys(M)
        if targets and self.capture is None:
            self.capture = h.new_empty(48, len(targets) * dim)
        for i in range(n):
            w, (k1, k2, ffn) = weights[i], tensors[i]
            if i in cfg.engram_layer_ids:
                x, res, post, comb = pending
                settled = res if x is None else L.hc_post(x, res, post, comb)
                pending = (None, L.engram(i, settled, w), None, None)
            ratio = cfg.ratio(i)
            index = ratio > 0 and cfg.index_source(i) == i
            if ratio and not index:
                topk = self.chosen(step["chosen", ratio])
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
            t0 = self._tick()
            r.k1(k1, x, res.contiguous(), post, comb, pre, pos, slot, swa, 1, keys, index=index, aux=aux)
            t1 = self._tick()
            if index:
                iq = L.k("ds.linear_fp8@1")(r.qr[:M], w["attn.indexer.wq_b.weight"], w["attn.indexer.wq_b.scale"],
                                             w["attn.indexer.wq_b.packed"])
                _, chosen = L._compressed(i, r.normed[:M], iq, w)
                keys = (win_rows, win_count, *self.chosen(chosen))
            comp = None
            if ratio:
                pool = L.kv.bind(cfg.kv_source(i)).buffers()["kv"]
                comp = pool.view(-1, pool.shape[-1])
            t2 = self._tick()
            out = r.k2(k2, ffn, M, pos, swa, 1, comp, 1, slot=slot, keys=keys, index=index)
            t3 = self._tick()
            if self.timing:
                self.times.append((i, t1 - t0, t2 - t1, t3 - t2))
            x, res, post, comb, pre = out
            pending = (x, res, post.view(M, -1), comb)
        L.end()
        x, res, post, comb = pending
        idx = last_index if last_index.numel() < M else None
        if x is None:  # the last layer an Engram one with nothing after it: not DS4.1
            raise RuntimeError("monokernel step: the last layer left no pending post")
        out = L.hc_epilogue_norm(x, res, post, comb, pre, top["norm.weight"], idx)
        logits = L.linear(out, top["head.weight"])
        if self.timing and not torch.cuda.is_current_stream_capturing():
            total = self._tick() - start
            k1, between, k2 = (sum(t[j] for t in self.times) for j in (1, 2, 3))
            slow = sorted(self.times, key=lambda t: -max(t[1:]))[:3]
            print(f"ds1017_mono: {M} tokens {1e3 * total:.1f} ms: K1 {1e3 * k1:.1f}, between {1e3 * between:.1f}, "
                  f"K2 {1e3 * k2:.1f}; slowest {[(i, round(1e3 * a, 1), round(1e3 * b, 1), round(1e3 * c, 1)) for i, a, b, c in slow]}",
                  file=sys.stderr, flush=True)
        return logits

    def _tick(self) -> float:
        if self.timing and not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize()
        return time.perf_counter()
