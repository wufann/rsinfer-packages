"""The DS 1017 definitions (``kernels.ds1017``) on AMD GPUs: aiter's kernels where the port has brought
one over (doc/rsi/2026-11-25-rocm-port.md), batched torch calls elsewhere. The layout follows
``kernels.tilelang``: the pieces of ``kernels.ds1017_compose`` (``PIECES``) and the kernels the
layers' compositions call, the compositions themselves written once in that library.

On aiter, each called the way SGLang calls it on gfx950:

- ``linear_fp8``: the block-scaled A8W8 GEMM (``aiter.gemm_a8w8_blockscale``) with E8M0 scales per 32
  values: it reads the checkpoint's FP8 weight ``[N, K]`` and its 32 x 32 ue8m0 scales as they are,
  as SGLang's gfx950 aiter route for 32 x 32-block checkpoints does
  (``sglang/kernels/ops/gemm/mxfp8_aiter_gfx95.py``). The activation is quantized by ``quant_fp8``
  (Triton), with the reference's rounding of the scale: bit for bit the reference's quantization.
- ``moe_experts``, ``MoriEP``: aiter's MXFP4 MoE (``aiter.fused_moe``), as SGLang runs
  DeepSeek-V4.1's routed experts on gfx950: FP4 weights with their ue8m0 scales in aiter's layout
  (gate and up interleaved, shuffled; the model lays the stacks out so, ``formats.aiter_expert_layout``),
  FP8 activations (A8W4), SiLU with the checkpoint's SwiGLU limit. Among ranks the tokens travel by
  MoRI's dispatch and combine (``MoriEP``), so a step of several ranks records into a graph too.

  The one place it rounds elsewhere than the references: the routing weight multiplies an expert's
  output, where the references weight the SwiGLU's result before it is quantized to FP8 for ``w2``
  (aiter has no A8W4 kernel that weights there). The two FP8 roundings of the hidden values differ:
  0.4% of the routed experts' sum against the references computed with the weight moved the same
  way, 3.8% against the references themselves (real weights of layer 3, doc/rsi/2026-11-25-rocm-port.md),
  the size of DeepInfer's own difference (one rounding to bf16 fewer).
- ``cache_attn`` (a decode step's attention): aiter's gfx950 sparse decode tile in SGLang's kernel for
  DeepSeek-V4.1's FP8 and FP4 records (Gluon, ``attention``), reading the records where the caches
  hold them; the scores and the sum in another order than the references (2e-3 of the output).
- ``index_topk_paged``, ``index_topk`` (the indexer in a decode step, in a prefill): the scores in a
  Triton kernel over the FP4 keys where the cache's pages or the step's loaded keys hold them
  (``indexer``), with the reference's bf16 roundings; the choice (masks, candidate blocks, top-k)
  ``compose``'s torch calls, the top-k with its ties to the lower index (``top``).
- ``sparse_attn`` (a prefill's attention over the keys it loaded): aiter's sparse prefill kernel
  (``mla_sparse_prefill``, bf16), the listed keys compacted for it on the device.
- ``store_cache``: norm, rotation, quantization and the record into its row in one Triton kernel
  (``store``), the record's bytes the reference's; ``quant_index_q`` in the same kernel.
- ``hc_step``: aiter's delayed mHC seam (``mhc_fused_post_pre_delayed_rmsnorm``, Triton), which is
  DeepSeek-V4.1's seam as ``compose.hc_step`` writes it: the sublayer before written back to the
  stream, the input taken with the ``pre`` mix carried from the seam before and normed, the next
  coefficients (Sinkhorn) from the stream. One kernel where the torch calls are hundreds (the Sinkhorn's
  iterations); against them the coefficients agree to 1e-7, the input and the stream to a bf16 rounding.

The pieces both AMD backends share (the Triton kernels, the compositions, MoRI's exchange) are in
``kernels.rocm``; this module has aiter's five calls and hands them to ``kernels.rocm.backend.Backend``.

The torch calls are those of ``kernels.tilelang`` (the checkpoint's reference implementation's own
calls), and where that backend runs a TileLang kernel of its own, the reference's arithmetic in
batched torch: the FP4 quantizer and the Hyper-Connections' Sinkhorn (other head counts than four).
Like that backend's, these sum in another order than the references for other rows in the step, so a
token's result may differ in its last bits with the batch.

The weights arrive as the checkpoint's bytes (``uint8``) and are viewed as FP8, FP4 and ue8m0 here.
Activations are bf16.
"""
# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false

from __future__ import annotations

import torch
from aiter import ActivationType, QuantType, dtypes, gemm_a8w8_blockscale, get_hip_quant
from aiter.fused_moe import fused_moe
from aiter.ops.mla_sparse_prefill import mla_sparse_prefill
from aiter.ops.triton.fusions.mhc_fused_post_pre_delayed_rmsnorm import mhc_fused_post_pre_delayed_rmsnorm

from kernels.rocm.backend import Backend
from kernels.rocm.common import sparse_attn_torch
from kernels.rocm.reduce import Counted


def gemm_fp8(q: torch.Tensor, s: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
             packed: torch.Tensor | None = None) -> torch.Tensor:
    """The dense MXFP8 GEMM (``Backend.gemm``): aiter's block-scaled A8W8 GEMM on the checkpoint's FP8
    weight and its 32 x 32 ue8m0 scales as they are, bf16 ``[M, N]``. ``packed`` is not read."""
    return gemm_a8w8_blockscale(q, weight.view(torch.float8_e4m3fn), s, scale.view(torch.uint8), dtype=torch.bfloat16)


def sparse_attn(q: torch.Tensor, source: torch.Tensor, idx: torch.Tensor, sink: torch.Tensor, scale: float
                ) -> torch.Tensor:
    """``q`` ``[tokens, heads, dim]`` over the keys ``source[idx]`` (``source`` ``[slots, dim]``, the one
    latent both key and value; ``idx`` ``[tokens, keys]``, -1 for none), with the sink in the
    denominator: ``[tokens, heads, dim]``. On aiter's sparse prefill kernel (``mla_sparse_prefill``,
    bf16, 512 values a row, as SGLang's V4 prefill calls it), which takes each token's keys as a CSR
    list with no ``-1`` in it (one there reads out of bounds): each row's listed keys are moved to
    the front, on the device, and the rows concatenated (no count read back to the host)."""
    tokens, _, dim = q.shape
    if tokens == 0 or dim != 512 or q.dtype != torch.bfloat16 or source.dtype != torch.bfloat16:
        return sparse_attn_torch(q, source, idx, sink, scale)
    keys = idx.shape[1]
    valid = idx >= 0
    indptr = torch.zeros(tokens + 1, dtype=torch.int32, device=q.device)
    torch.cumsum(valid.sum(1, dtype=torch.int32), 0, out=indptr[1:])
    rank = torch.cumsum(valid, 1, dtype=torch.int32) - 1
    spill = tokens * keys  # where the unlisted go: one slot past the list, which nothing reads
    at = torch.where(valid, indptr[:-1, None] + rank, spill).flatten().long()
    listed = torch.empty(spill + 1, dtype=torch.int32, device=q.device)
    listed.scatter_(0, at, idx.reshape(-1).to(torch.int32))
    none = torch.zeros(tokens + 1, dtype=torch.int32, device=q.device)
    rows = source if source.stride(-1) == 1 and source.stride(0) == dim else source.contiguous()
    return mla_sparse_prefill(q if q.is_contiguous() else q.contiguous(), rows, listed, indptr, rows, listed[:1],
                              none, sink.float().contiguous(), scale)


class AiterMoE:
    """The routed experts (``Backend.experts``) on aiter's MXFP4 MoE (``aiter.fused_moe``). ``counted``
    holds the received count while a call with one runs, for ``moe_reduce.hook``: aiter's last reduction
    then stops at the received rows."""

    def __init__(self) -> None:
        self.counted = Counted()
        self._mxfp8 = get_hip_quant(QuantType.per_1x32)  # pyright: ignore[reportOptionalMemberAccess]

    def mxfp8(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """aiter's per_1x32 quantizer (SGLang's mxfp8 dispatch): e4m3 and e8m0 exponents per 32."""
        q, s = self._mxfp8(x, quant_dtype=dtypes.fp8, scale_type=torch.float8_e8m0fnu)
        assert s is not None
        return q, s

    def __call__(self, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, w13: torch.Tensor,
                 p13: torch.Tensor, w2: torch.Tensor, p2: torch.Tensor, limit: float,
                 expert_mask: torch.Tensor | None = None, num_local_tokens: torch.Tensor | None = None,
                 scales: torch.Tensor | None = None, expected: int | None = None) -> torch.Tensor:
        """The routed experts' weighted sum on aiter's MXFP4 MoE, bf16 ``[tokens, dim]`` (``x`` bf16, or
        already MXFP8: e4m3 with ``scales``, its e8m0 exponents per 32 values, as aiter's per_1x32
        quantizer gives them, which the MoE then reads as they are): ``ids`` ``[tokens, k]`` the slots
        that run each choice, the stacks in aiter's layout (``formats.aiter_expert_layout``), whose packed
        scales hold the shuffled ue8m0 scales of ``[rows, K / 32]``; ``expert_mask``: the slots of all
        ranks, 1 for this rank's (the stacks hold those only); ``num_local_tokens``: how many of the rows
        are tokens (a device tensor; the rest of a fixed-size buffer is not read). ``expected`` is not
        read: aiter picks its kernels by the rows."""
        if x.shape[0] == 0:
            return x.new_zeros(x.shape, dtype=torch.bfloat16)
        experts = w13.shape[0]
        fp4 = torch.float4_e2m1fn_x2
        up, down = w13.view(fp4), w2.view(fp4)
        # aiter picks its kernels for shuffled weights by this mark, which its shuffle puts on the tensor
        # it returns; the stacks were shuffled in place (formats.aiter_expert_layout), so their views get it.
        up.is_shuffled = down.is_shuffled = True
        # aiter defines these enums behind an import fallback, which a type checker reads as possibly None.
        silu = ActivationType.Silu  # pyright: ignore[reportOptionalMemberAccess]
        per_1x32 = QuantType.per_1x32  # pyright: ignore[reportOptionalMemberAccess]
        hidden = x.contiguous() if scales is not None else x.to(torch.bfloat16).contiguous()
        self.counted.count = num_local_tokens  # aiter's last reduction stops at the received rows (moe_reduce)
        try:
            return fused_moe(hidden, up, down, weights.float().contiguous(), ids.to(torch.int32).contiguous(),
                             expert_mask=expert_mask, activation=silu, quant_type=per_1x32, a1_scale=scales,
                             dtype=torch.bfloat16, w1_scale=p13.view(experts * w13.shape[1], -1),
                             w2_scale=p2.view(experts * w2.shape[1], -1),
                             swiglu_limit=limit if limit > 0 else None, gate_mode="interleave",
                             quant_dtype_a=dtypes.fp8, num_local_tokens=num_local_tokens)
        finally:
            self.counted.count = None


def backend(moe: AiterMoE) -> Backend:
    """The DS 1017 definitions on aiter's kernels (``moe`` the unit instance's routed experts)."""
    return Backend(gemm=gemm_fp8, sparse_attn=sparse_attn, hc_seam=mhc_fused_post_pre_delayed_rmsnorm,
                   mxfp8=moe.mxfp8, experts=moe)
