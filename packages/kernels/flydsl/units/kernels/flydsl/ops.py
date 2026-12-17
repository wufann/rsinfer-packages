"""The DS 1017 definitions on AMD GPUs with FlyDSL kernels: the compositions of ``kernels.rocm`` (which
the backend ``aiter`` runs too) with the five library kernels they take from FlyDSL here.

- ``gemm_fp8`` (the dense MXFP8 GEMM): FlyDSL's preshuffled MXFP8 GEMM (``run_gemm_a8w8_mxfp8``, gfx950)
  on the weight as the model lays it out for this backend (``formats.dense_preshuffle``: the bytes in
  16 x 32 tiles, the 32 x 32 block scales one row per weight row in the packed scales' bytes). The
  activation is quantized as for the backend ``aiter`` (``common.quant_fp8``). Each of DS 1017's
  shapes runs the kernel tuned for its rows (``GEMM_TILES``); untuned ones FlyDSL's own pick, whose
  products are aiter's ``gemm_a8w8_blockscale``'s bit for bit.
- ``FlyMoE`` (the routed experts, under MoRI too): aiter's A8W4 MoE pipeline on its FlyDSL kernels
  alone, which ``aiter.fused_moe`` runs between HIP and assembly ones: FlyDSL's sorting, its E8M0 scale
  sort for the MXFP8 tokens, the first stage (gate and up interleaved, SiLU with the SwiGLU limit) that
  quantizes its output to MXFP8 itself, the second stage writing each choice's weighted output, and the
  count-bounded sum of ``kernels.rocm.reduce``. The expert stacks are aiter's layout
  (``formats.aiter_expert_layout``). Against ``aiter.fused_moe`` it rounds the hidden values to FP8
  with another scale (the first stage's quantizer takes the power of two over amax / 240 where aiter's
  takes it over amax / 448): 1.7% of the routed sum apart, both 2.6% from the exact sum (layer 36's
  weights; RSInfer doc/rsi/2026-12-14-flydsl-backend.md).
- ``mhc_seam`` (the delayed mHC seam): FlyDSL's mega mHC (``flydsl_mega_mhc``), one kernel, the
  arguments of aiter's Triton seam. A graph records it after an eager call on the capture stream
  (``core.plan``'s warm-up), which sizes its split-K scratch and packs ``fn``.
- ``mxfp8`` (MoRI's dispatch format): FlyDSL's per-32 quantizer, aiter's ``per_1x32`` bit for bit.
- ``sparse_attn`` (a prefill's attention over the keys it loaded): ``sparse_mla``, a FlyDSL kernel of this
  package that reads each token's key list as it is (the -1 in it skipped in the kernel), where aiter's
  ``mla_sparse_prefill`` wants it compacted into CSR first.
"""
# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false

from __future__ import annotations

import os
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

import torch
from aiter.fused_moe import _flydsl_v2_stage2_wrapper
from aiter.ops.flydsl import moe_kernels
from aiter.ops.quant import fused_dynamic_mx_quant_moe_sort_hip
from aiter.ops.flydsl.batched_gemm_a8w8_gfx950 import run_bmm_a8w8_mxfp8_gfx950
from aiter.ops.flydsl.gemm_a8w8_mxfp8 import run_gemm_a8w8_mxfp8
from aiter.ops.flydsl.kernels.mega_moe.quant import mxfp4_moe_scale_sort, per_1x32_mx_quant
from aiter.ops.flydsl.kernels.moe_sorting_kernel import moe_sorting_flydsl, moe_sorting_get_workspace_size
from aiter.ops.flydsl.mega_mhc_kernels import flydsl_mega_mhc
from aiter.ops.flydsl.mxscale_preshuffle_kernels import pick_mxfp8_kernel_name_gfx950

from kernels import ds1017_formats as formats
from kernels.flydsl import sparse_mla
from kernels.rocm.backend import Backend
from kernels.rocm.reduce import reduce_rows

E8M0 = torch.float8_e8m0fnu
FP4 = torch.float4_e2m1fn_x2


GEMM_TILES: Mapping[tuple[int, int], tuple[tuple[int, str], ...]] = MappingProxyType({
    # (N, K): (most rows, FlyDSL's kernel name less "flydsl_mxpsh_"), ... The fastest that is deterministic,
    # measured on MI355X with the weights out of the caches (kernels-flydsl DESIGN.md, "Tuning").
    (512, 5120): ((8, "16x16x512_F8_F8_B16_w0_x0_sk1_pf_nt"), (32, "32x16x512_F8_F8_B16_w4_x4_sk5_fsk_pf_nt"),
                  (128, "64x32x512_F8_F8_B16_w0_x4_sk5_fsk_pf"), (512, "64x32x512_F8_F8_B16_w4_x4_sk2_fsk_pf"),
                  (2048, "64x64x512_F8_F8_B16_w2_x4_sk1_pf")),
    (1280, 5120): ((8, "16x16x512_F8_F8_B16_w0_x0_sk1_pf_nt"), (32, "32x32x512_F8_F8_B16_w4_x0_sk5_fsk_pf_nt"),
                   (128, "64x64x512_F8_F8_B16_w4_x0_sk5_fsk_pf"), (512, "64x64x512_F8_F8_B16_w0_x4_sk1_pf"),
                   (2048, "96x64x256_F8_F8_B16_w0_x0_sk1")),
    (4096, 1280): ((8, "16x16x256_F8_F8_B16_w2_x0_sk1_pf_nt"), (32, "32x16x256_F8_F8_B16_w0_x0_sk1_pf_nt"),
                   (128, "64x32x256_F8_F8_B16_w2_x4_sk1_pf"), (512, "128x64x256_F8_F8_B16_w4_x4_sk1_pf"),
                   (2048, "128x128x128_F8_F8_B16_w0_x4_sk1_pf")),
    (4608, 5120): ((8, "16x32x512_F8_F8_B16_w2_x0_sk1_pf_nt"), (32, "32x32x512_F8_F8_B16_w2_x0_sk1_pf_nt"),
                   (128, "64x64x512_F8_F8_B16_w2_x4_sk1_pf"), (512, "128x128x256_F8_F8_B16_w2_x4_sk1_pf"),
                   (2048, "128x192x128_F8_F8_B16_w0_x4_sk1")),
    (5120, 2304): ((8, "16x32x256_F8_F8_B16_w4_x0_sk1_pf_nt"), (32, "32x32x256_F8_F8_B16_w0_x0_sk1_pf_nt"),
                   (128, "64x64x256_F8_F8_B16_w0_x4_sk1_pf"), (512, "96x64x256_F8_F8_B16_w2_x4_sk1"),
                   (2048, "96x256x128_F8_F8_B16_w0_x0_sk1")),
    (5120, 8192): ((8, "16x32x512_F8_F8_B16_w4_x0_sk1_pf_nt"), (32, "32x32x512_F8_F8_B16_w2_x0_sk1_pf_nt"),
                   (128, "64x64x512_F8_F8_B16_w2_x4_sk1_pf"), (512, "96x128x256_F8_F8_B16_w2_x4_sk1_pf"),
                   (2048, "96x256x128_F8_F8_B16_w2_x4_sk1")),
    (25600, 6144): ((8, "16x64x512_F8_F8_B16_w4_x0_sk1_pf_nt"), (32, "32x128x512_F8_F8_B16_w0_x0_sk1_pf_nt"),
                    (128, "128x128x256_F8_F8_B16_w4_x0_sk1_pf_nt"), (512, "128x128x256_F8_F8_B16_w0_x4_sk1"),
                    (2048, "128x256x128_F8_F8_B16_w2_x4_sk1")),
    (32768, 1280): ((8, "16x64x256_F8_F8_B16_w0_x0_sk1_pf_nt"), (32, "32x64x128_F8_F8_B16_w2_x0_sk1_pf_nt"),
                    (128, "128x128x128_F8_F8_B16_w2_x0_sk1_pf_nt"), (512, "128x256x128_F8_F8_B16_w0_x4_sk1"),
                    (2048, "128x256x128_F8_F8_B16_w2_x4_sk1")),
})
"""FlyDSL's MXFP8 GEMM kernel for DS 1017's dense shapes, by the rows of the call: the first entry whose
rows are as many or more (the last past them)."""


DECODE_TILES: Mapping[tuple[int, int], tuple[tuple[int, str], ...]] = MappingProxyType({
    # wq_a over wkv (``Backend.stacked_rows``), and a rank's part of DS 1017's dense shapes under TP2 (wq_b, wo_b,
    # the shared expert's w13 and w2), at a decode step's rows: as ``GEMM_TILES`` (agentx/tune_flydsl_gemm.py, MI355X, 2026-12-17).
    (1792, 5120): ((1, "16x16x512_F8_F8_B16_w4_x0_sk5_fsk_pf_nt"), (8, "16x16x512_F8_F8_B16_w4_x4_sk5_fsk_pf_nt"),
                   (16, "16x16x512_F8_F8_B16_w0_x4_sk5_fsk_pf_nt"), (32, "32x64x512_F8_F8_B16_w0_x0_sk5_fsk_pf_nt"),
                   (64, "64x32x256_F8_F8_B16_w0_x0_sk4_fsk_pf_nt")),
    (16384, 1280): ((1, "16x32x256_F8_F8_B16_w4_x0_sk1_pf_nt"), (8, "16x32x256_F8_F8_B16_w4_x0_sk1_pf_nt"),
                    (16, "16x32x256_F8_F8_B16_w0_x0_sk1_pf_nt"), (32, "48x32x256_F8_F8_B16_w0_x0_sk1_pf_nt"),
                    (64, "64x32x256_F8_F8_B16_w0_x0_sk1_pf_nt")),
    (5120, 4096): ((1, "16x32x512_F8_F8_B16_w0_x4_sk4_fsk_pf_nt"), (8, "16x32x512_F8_F8_B16_w4_x0_sk4_fsk_pf_nt"),
                   (16, "16x16x512_F8_F8_B16_w4_x4_sk1_pf_nt"), (32, "32x32x512_F8_F8_B16_w0_x0_sk1_pf_nt"),
                   (64, "32x32x512_F8_F8_B16_w4_x4_sk1")),
    (2304, 5120): ((1, "16x16x512_F8_F8_B16_w2_x4_sk5_fsk_pf_nt"), (8, "16x16x512_F8_F8_B16_w4_x4_sk5_fsk_pf_nt"),
                   (16, "16x32x512_F8_F8_B16_w4_x0_sk5_fsk_pf_nt"), (32, "32x64x512_F8_F8_B16_w2_x0_sk5_fsk_pf_nt"),
                   (64, "32x32x512_F8_F8_B16_w2_x4_sk5_fsk")),
    (5120, 1152): ((1, "32x32x128_F8_F8_B16_w0_x4_sk1_pf_nt"), (8, "32x32x128_F8_F8_B16_w2_x0_sk1_pf_nt"),
                   (16, "32x32x128_F8_F8_B16_w2_x0_sk1_pf_nt"), (32, "32x32x128_F8_F8_B16_w2_x0_sk1_pf_nt"),
                   (64, "32x16x128_F8_F8_B16_w0_x4_sk1_pf")),
})
"""Tuned up to a decode step's rows only: more rows take FlyDSL's pick."""


def gemm_kernel(m: int, n: int, k: int) -> str | None:
    """``GEMM_TILES``' kernel for an ``[m, k] x [n, k]`` call, or ``DECODE_TILES``' up to their rows. Other
    shapes and rows take FlyDSL's pick for the rows rounded up to a power of two past 16: its pick for the
    rows themselves is another tile at most row counts, each compiled at its first call (about 0.3 s, at
    every prefill of a new length)."""
    tiles = GEMM_TILES.get((n, k))
    if tiles is None:
        decode = DECODE_TILES.get((n, k))
        if decode is not None and m <= decode[-1][0]:
            return "flydsl_mxpsh_" + next(name for rows, name in decode if m <= rows)
        return pick_mxfp8_kernel_name_gfx950(m if m <= 16 else 1 << (m - 1).bit_length(), n, k)
    return "flydsl_mxpsh_" + next((name for rows, name in tiles if m <= rows), tiles[-1][1])


def gemm_fp8(q: torch.Tensor, s: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, packed: torch.Tensor
             ) -> torch.Tensor:
    """The dense MXFP8 GEMM (``Backend.gemm``): FlyDSL's on the preshuffled weight
    (``formats.dense_preshuffle``) with its scales by row, bf16 ``[M, N]``. ``scale`` is not read."""
    n, k = weight.shape
    if not formats.preshuffle_fits(n, k):
        raise ValueError(f"an FP8 weight of {n} x {k} is not preshuffled (formats.preshuffle_fits)")
    out = torch.empty((q.shape[0], n), dtype=torch.bfloat16, device=q.device)
    return run_gemm_a8w8_mxfp8(q, weight.view(torch.float8_e4m3fn), s.view(E8M0),
                               formats.row_scales(packed, n, k).view(E8M0), out,
                               kernel_name=gemm_kernel(q.shape[0], n, k))


def mhc_seam(residual: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, rms_eps: float,
             pre_eps: float, sinkhorn_eps: float, post_mult: float, iters: int, pre: torch.Tensor | None,
             x: torch.Tensor | None = None, post: torch.Tensor | None = None, comb: torch.Tensor | None = None, *,
             norm_weight: torch.Tensor, norm_eps: float) -> tuple[torch.Tensor, ...]:
    """The delayed mHC seam (``Backend.hc_seam``) in FlyDSL's mega mHC: ``(stream, post [T, 4, 1],
    comb [T, 4, 4], layer_input, next pre [T, 4])`` as aiter's Triton seam returns them."""
    t, n, h = residual.shape
    if t == 0:
        f32 = residual.new_empty((0, n), dtype=torch.float32)
        return residual, f32[..., None], f32[..., None].expand(0, n, n), residual.new_empty((0, h)), f32
    out = torch.empty_like(residual) if x is not None else None
    return flydsl_mega_mhc(residual, fn, scale, base, rms_eps, pre_eps, sinkhorn_eps, post_mult, iters, pre,
                           x.contiguous() if x is not None else None,
                           post.contiguous() if post is not None else None,
                           comb.contiguous() if comb is not None else None, norm_weight, norm_eps, residual_out=out)


class Tiles(NamedTuple):
    """One choice of the MoE's kernels: the rows a block of the sorting holds and the two stages, by
    the names FlyDSL registers them under (``moe_kernels.get_flydsl_kernel_params``)."""
    block_m: int
    stage1: str
    stage2: str


FEW = Tiles(64, "flydsl_moe1_afp8_wfp4_bf16_t64x128x256_w3_gui", "flydsl_moe2_afp8_wfp4_bf16_t64x256x256_reduce")
"""For a decode step's rows (fastest of FlyDSL's A8W4 tiles at 32 and 512 received rows on MI355X)."""
SPLIT = Tiles(16, "flydsl_moe1_afp8_wfp4_bf16_t16x128x256_w3_gui", "flydsl_moe2_afp8_wfp4_bf16_t16x128x256_reduce_bnt2")
"""For an expert split among ranks (tensor parallelism: every expert on every rank, a slice of its intermediate;
``SPLIT_INTER``) below ``MANY_FROM`` rows: a few rows an expert, 8-12% faster than ``FEW`` from 8 to 512 rows
(TP2's 1152 a rank, random routing, MI355X; agentx/bench_flymoe_tiles.py)."""
LAYOUT = Tiles(32, "flydsl_moe1_afp8_wfp4_bf16_t32x64x256_w3_gui_kw2_fp8",
               "flydsl_moe2_layout_afp8_wfp4_bf16_t32x256x128_atomic_nt_sbm32")
"""For split experts from ``LAYOUT_FROM`` rows: the kernels aiter picks for SGLang's TP2 call (stage 1 writing its
rows in the sorted "v2" layout, stage 2 MXMOE's GEMM on them), stage 2 per (token, choice) and reduced here (no
atomics); 2-6% faster than ``SPLIT`` from 24 to 64 rows, its stage 1's sums split over two waves (a hidden value's
FP8 rounding may differ: 1e-3 of the output at most; agentx/probe_moe_v2.py)."""
LAYOUT_FROM = 24
SPLIT_INTER = 1152
"""Up to how wide an intermediate a rank holds ``SPLIT`` is for."""
MANY = Tiles(128, "flydsl_moe1_afp8_wfp4_bf16_t128x256x256_w2_gui",
             "flydsl_moe2_afp8_wfp4_bf16_t128x256x256_reduce_bnt2_persist")
"""For a prefill's (fastest at 6000)."""
MANY_FROM = 3072
"""From how many expected rows ``MANY`` (between 2048 and 4096 received rows it overtakes ``FEW``). Both
give the same bits: each row's sums in the same order."""


class FlyMoE:
    """The routed experts (``Backend.experts``) and the dispatch quantizer (``Backend.mxfp8``) on FlyDSL
    kernels alone. The sorting's workspaces are kept for the process (a graph reads them)."""

    def __init__(self) -> None:
        self._workspaces: dict[tuple[torch.device, int], torch.Tensor] = {}
        self._small: Any = None
        self._counts: dict[tuple[torch.device, int], torch.Tensor] = {}

    def mxfp8(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """FlyDSL's per-32 MXFP8 quantizer: e4m3 and e8m0 exponents per 32 (aiter's ``per_1x32``'s bits)."""
        q, s = per_1x32_mx_quant(x.contiguous(), "fp8")
        return q, s.view(E8M0)

    def _small_sort(self) -> tuple[Any, Any] | None:
        """SGLang's one-launch sorting for a few choices (``moe_sorting_small``: whether it takes them, and the
        sort with the MXFP8 quantization and the scale sort; the layouts of aiter's, the same bits as the three
        launches here), or None without SGLang (``RSI_SMALL_SORT=0``: never). Importing SGLang replaces
        ``triton.next_power_of_2``: Triton's own is put back."""
        if self._small is None:
            self._small = False
            if os.environ.get("RSI_SMALL_SORT", "1") == "1":
                import triton

                own = triton.next_power_of_2
                try:
                    from sglang.kernels.ops.moe import moe_sorting_small

                    self._small = (moe_sorting_small._small_sort_supported, moe_sorting_small._run_small_sort)
                except ImportError:
                    pass
                finally:
                    triton.next_power_of_2 = own
        return self._small or None

    def _count(self, device: torch.device, rows: int) -> torch.Tensor:
        """``[rows]`` int32 on the device, made once outside a capture (a graph's warm-up makes it): no fill a call."""
        held = self._counts.get((device, rows))
        if held is None:
            held = torch.full((1,), rows, dtype=torch.int32, device=device)
            if not torch.cuda.is_current_stream_capturing():
                self._counts[device, rows] = held
        return held

    def _workspace(self, device: torch.device, size: int) -> torch.Tensor | None:
        if size == 0:
            return None
        key = (device, size)
        if key not in self._workspaces:
            self._workspaces[key] = torch.empty(size, dtype=torch.int32, device=device)
        return self._workspaces[key]

    def __call__(self, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, w13: torch.Tensor,
                 p13: torch.Tensor, w2: torch.Tensor, p2: torch.Tensor, limit: float,
                 expert_mask: torch.Tensor | None = None, num_local_tokens: torch.Tensor | None = None,
                 scales: torch.Tensor | None = None, expected: int | None = None) -> torch.Tensor:
        """The routed experts' weighted sum, bf16 ``[rows, dim]`` (``Backend.experts``): ``x`` bf16, or
        MXFP8 with ``scales``; the stacks in aiter's layout (``formats.aiter_expert_layout``), whose packed
        scales hold aiter's shuffled ue8m0 scales; ``expert_mask`` the slots of all ranks, 1 for this
        rank's; ``num_local_tokens`` how many rows hold tokens (on the device; the rest are not read and
        their rows of the result not written); ``expected`` picks the tiles (``MANY_FROM``)."""
        rows, dim = x.shape
        if rows == 0:
            return x.new_zeros(x.shape, dtype=torch.bfloat16)
        unquantized = x.to(torch.bfloat16).contiguous() if scales is None else None
        device, topk, experts = x.device, ids.shape[1], w13.shape[0]
        slots = expert_mask.numel() if expert_mask is not None else experts
        tiles = (MANY if (expected if expected is not None else rows) >= MANY_FROM
                 else (LAYOUT if rows >= LAYOUT_FROM else SPLIT) if w13.shape[1] <= 2 * SPLIT_INTER else FEW)
        bm = tiles.block_m
        ids = ids if ids.dtype == torch.int32 and ids.is_contiguous() else ids.to(torch.int32).contiguous()

        # The sorting: each choice's row in blocks of one expert (aiter's _flydsl_moe_sorting sizes).
        blocks = -(-(rows * topk + slots * bm - topk) // bm)
        sorted_ids = torch.empty(blocks * bm, dtype=torch.int32, device=device)
        sorted_weights = torch.empty(blocks * bm, dtype=torch.float32, device=device)
        sorted_experts = torch.empty(blocks, dtype=torch.int32, device=device)
        valid = torch.empty(2, dtype=torch.int32, device=device)
        nothing = torch.empty((0, 0), dtype=torch.bfloat16, device=device)  # no output to zero: stage 2 writes per choice
        small = (self._small_sort() if unquantized is not None and expert_mask is None and num_local_tokens is None
                 else None)
        if small is not None and small[0](ids, bm, None, None, slots, True):
            # a decode step's sorting, quantization and scale sort in one launch (SGLang's)
            x, x_scales = small[1](ids, weights.float().contiguous(), sorted_ids, sorted_weights, sorted_experts, valid,
                                   nothing, bm, unquantized, slots)
            x_scales = x_scales.view(torch.uint8)
        else:
            moe_sorting_flydsl(ids, weights.float().contiguous(), sorted_ids, sorted_weights, sorted_experts, valid,
                               nothing, slots, bm, expert_mask, num_local_tokens,
                               self._workspace(device, moe_sorting_get_workspace_size(rows, slots, topk, bm)))
            x_scales = torch.empty((-(-blocks * bm // 32) * 32, -(-(dim // 32) // 8) * 8), dtype=torch.uint8,
                                   device=device)
            if unquantized is not None and dim % 256 == 0 and os.environ.get("RSI_FUSED_QSORT", "1") == "1":
                # the quantization and the scale sort in one launch (aiter's; the same bits as the two)
                x = torch.empty((rows, dim), dtype=torch.float8_e4m3fn, device=device)
                fused_dynamic_mx_quant_moe_sort_hip(x, x_scales.view(E8M0), unquantized, sorted_ids, valid, rows, bm,
                                                    rows * topk)
            else:
                if unquantized is not None:
                    x, scales = self.mxfp8(unquantized)
                assert scales is not None
                mxfp4_moe_scale_sort(x_scales, scales, sorted_ids, valid, rows, dim)

        p1 = moe_kernels.get_flydsl_kernel_params(tiles.stage1)
        assert p1 is not None
        hidden, hidden_scales = moe_kernels.flydsl_moe_stage1(
            x, w13.view(FP4), sorted_ids, sorted_experts, valid, None, topk, tile_m=p1["tile_m"],
            tile_n=p1["tile_n"], tile_k=p1["tile_k"], a_dtype="fp8", b_dtype="fp4", out_dtype="fp8", act="silu",
            w1_scale=p13.view(experts * w13.shape[1], -1).view(E8M0), a1_scale=x_scales.view(E8M0),
            use_async_copy=True, k_batch=p1.get("k_batch", 1), waves_per_eu=p1.get("waves_per_eu"),
            b_nt=p1.get("b_nt", 2), gate_mode=p1.get("gate_mode", "separated"), xcd_swizzle=p1.get("xcd_swizzle", 0),
            swiglu_limit=limit if limit > 0 else None, k_wave=p1.get("k_wave", 1), v2_output_layout=tiles is LAYOUT)

        per_choice = torch.empty((rows, topk, dim), dtype=torch.bfloat16, device=device)
        if tiles is LAYOUT:
            # the MXMOE stage 2 reading stage 1's sorted rows, each (token, choice) row written apart
            _flydsl_v2_stage2_wrapper(hidden, None, w2.view(FP4), sorted_ids, sorted_experts, valid, None, topk,
                                      kernelName=tiles.stage2, model_dim=dim, inter_dim=w2.shape[2] * 2,
                                      num_experts=experts, w2_scale=p2.view(experts * w2.shape[1], -1).view(E8M0),
                                      a2_scale=hidden_scales, sorted_weights=sorted_weights, block_m=bm,
                                      per_slot_out=per_choice, expert_mask=expert_mask, topk_ids=ids,
                                      use_valid_token_count=num_local_tokens is not None)
            out = torch.empty((rows, dim), dtype=torch.bfloat16, device=device)
            count = num_local_tokens if num_local_tokens is not None else self._count(device, rows)
            reduce_rows(per_choice, out, rows, topk, dim, expert_mask, ids, count)
            return out
        p2_ = moe_kernels.get_flydsl_kernel_params(tiles.stage2)
        assert p2_ is not None
        moe_kernels.flydsl_moe_stage2(
            hidden.view(rows, topk, -1), w2.view(FP4), sorted_ids, sorted_experts, valid, per_choice, topk,
            tile_m=p2_["tile_m"], tile_n=p2_["tile_n"], tile_k=p2_["tile_k"], a_dtype="fp8", b_dtype="fp4",
            out_dtype="bf16", mode=p2_.get("mode", "reduce"), w2_scale=p2.view(experts * w2.shape[1], -1).view(E8M0),
            a2_scale=hidden_scales, sorted_weights=sorted_weights, sort_block_m=p2_.get("sort_block_m", 0),
            persist=p2_.get("persist"), waves_per_eu=p2_.get("waves_per_eu"),
            use_async_copy=p2_.get("use_async_copy", False), cu_num_mul=p2_.get("cu_num_mul", 1),
            b_nt=p2_.get("b_nt", 0), xcd_swizzle=p2_.get("xcd_swizzle", 0), return_per_slot=True,
            expert_mask=expert_mask, topk_ids=ids, use_valid_token_count=num_local_tokens is not None)

        out = torch.empty((rows, dim), dtype=torch.bfloat16, device=device)
        count = num_local_tokens if num_local_tokens is not None else self._count(device, rows)
        reduce_rows(per_choice, out, rows, topk, dim, expert_mask, ids, count)
        return out


def backend(moe: FlyMoE) -> Backend:
    """The DS 1017 definitions on FlyDSL's kernels (``moe`` the unit instance's routed experts)."""
    b = Backend(gemm=gemm_fp8, sparse_attn=sparse_mla.sparse_attn, hc_seam=mhc_seam, mxfp8=moe.mxfp8, experts=moe)
    b.stacked_rows = True  # preshuffled in 16-row tiles, the scales a row a weight row (formats.row_scales)
    b.bmm_fp8 = run_bmm_a8w8_mxfp8_gfx950
    return b

