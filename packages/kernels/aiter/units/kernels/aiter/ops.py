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

The torch calls are those of ``kernels.tilelang`` (the checkpoint's reference implementation's own
calls), and where that backend runs a TileLang kernel of its own, the reference's arithmetic in
batched torch: the FP4 quantizer and the Hyper-Connections' Sinkhorn (other head counts than four).
Like that backend's, these sum in another order than the references for other rows in the step, so a
token's result may differ in its last bits with the batch.

The weights arrive as the checkpoint's bytes (``uint8``) and are viewed as FP8, FP4 and ue8m0 here.
Activations are bf16.
"""
# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportAttributeAccessIssue=false
# pyright: reportIndexIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from aiter import ActivationType, QuantType, dtypes, gemm_a8w8_blockscale, get_hip_quant
from aiter.fused_moe import fused_moe
from aiter.ops.mla_sparse_prefill import mla_sparse_prefill
from aiter.ops.triton.fusions.mhc_fused_post_pre_delayed_rmsnorm import mhc_fused_post_pre_delayed_rmsnorm

from kernels import ds1017_compose as compose
from kernels import ds1017_ep as ep
from kernels import ds1017_formats as formats
from kernels.aiter import attention, indexer, moe_reduce, store

BLOCK = formats.BLOCK
FP8_MAX = formats.FP8_MAX
FP4_MAX = formats.FP4_MAX
ATTN_BYTES = 1 << 30
"""How many bytes of gathered keys ``sparse_attn`` holds at once: the step's tokens go in chunks."""


# ---------------------------------------------------------------- FP8: quantizer and GEMM (aiter)

@triton.jit
def _quant_fp8_kernel(x_ptr, q_ptr, s_ptr, k, stride_x, stride_q, stride_s, stride_part, GROUPS: tl.constexpr,
                      PART: tl.constexpr = 0):  # pyright: ignore[reportArgumentType]
    """One program a row and ``GROUPS`` blocks of 32 values: each block's scale is
    ``2 ** ceil(log2(amax / 448))`` from the float's own exponent (``formats.round_scale``), amax
    at least 1e-4; the values divided by it (exactly: a power of two), clamped to +-448 and
    rounded to the nearest e4m3 value, ties to even; the scale's exponent stored as a ue8m0 byte.
    ``PART`` (a multiple of 32): a row is read as parts of that many values ``stride_part`` apart."""
    row = tl.program_id(0)
    first = tl.program_id(1) * GROUPS
    groups = first + tl.arange(0, GROUPS)
    cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = cols < k
    if PART:
        at = (cols // PART) * stride_part + cols % PART
    else:
        at = cols
    x = tl.load(x_ptr + row * stride_x + at, mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    t = amax * (1.0 / 448.0)
    bits = t.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)  # biased ceil(log2 t)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    q = tl.clamp(x / scale[:, None], -448.0, 448.0)
    tl.store(q_ptr + row * stride_q + cols, q.to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + row * stride_s + groups, exponent.to(tl.uint8), mask=groups * 32 < k)


def quant_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` ``[M, K]`` as FP8 e4m3 per block of 32 along K: the values ``[M, K]`` and the ue8m0
    exponents ``[M, K / 32]`` (bytes), dequantizing to the reference's ``fake_quant_fp8(x)``. ``x``
    may also be ``[M, P, K / P]`` with its last dim contiguous (``P`` parts of a row anywhere, ``K / P``
    a multiple of 32): read where it is, as ``x.flatten(1)``."""
    m, k = x.shape[0], x.shape[1:].numel()
    part, stride_part = (x.shape[2], x.stride(1)) if x.dim() == 3 else (0, 0)
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((m, -(-k // BLOCK)), dtype=torch.uint8, device=x.device)
    if m:
        # Found by GEAK's kernel_workflow (doc/rsi/2026-11-25-rocm-port.md §5): from 128 rows on (a
        # prefill) a program takes 32 blocks on one wave, 2.6-3.5x faster there; a decode step's few rows
        # stay at 8 blocks a program, where every launch shape measured the same (~2.2 us a call).
        groups, warps = (32, 1) if m >= 128 else (8, 4)
        _quant_fp8_kernel[(m, triton.cdiv(s.shape[1], groups))](
            x, q, s, k, x.stride(0), q.stride(0), s.stride(0), stride_part,
            GROUPS=groups, PART=part,  # pyright: ignore[reportArgumentType]
            num_warps=warps)  # pyright: ignore[reportCallIssue]
    return q, s


@triton.jit
def _fake_quant_fp8_kernel(x_ptr, y_ptr, k, stride_x, stride_y, GROUPS: tl.constexpr):
    """``_quant_fp8_kernel``'s quantization, the values written back dequantized in ``y``'s dtype."""
    row = tl.program_id(0)
    groups = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = cols < k
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(tl.float8e4nv).to(tl.float32)
    tl.store(y_ptr + row * stride_y + cols, (q * scale[:, None]).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rope_kernel(x_ptr, y_ptr, cs_ptr, pos_ptr, inner, stride_t, stride_i, stride_cs,
                 D: tl.constexpr, ROTARY: tl.constexpr, INNER: tl.constexpr, INVERSE: tl.constexpr):
    """Grid (tokens, inner blocks): ``y`` = ``x`` with its last ``ROTARY`` values of each row rotated
    by the token's position (``apply_rotary_emb``: pairs (re, im) times (cos, +-sin), fp32, rounded
    to ``y``'s dtype); the other values copied."""
    t = tl.program_id(0)
    rows = tl.program_id(1) * INNER + tl.arange(0, INNER)
    pair = tl.arange(0, D // 2)
    first = pair - (D - ROTARY) // 2
    rotated = first >= 0
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cos = tl.load(cs_ptr + pos * stride_cs + first, mask=rotated, other=1.0)
    sin = tl.load(cs_ptr + pos * stride_cs + ROTARY // 2 + first, mask=rotated, other=0.0)
    if INVERSE:
        sin = -sin
    offs = t * stride_t + rows[:, None] * stride_i + tl.arange(0, D)[None, :]
    keep = rows[:, None] < inner
    v = tl.load(x_ptr + offs, mask=keep, other=0.0).to(tl.float32)
    re, im = tl.split(v.reshape(INNER, D // 2, 2))
    new_re = tl.where(rotated[None, :], re * cos[None, :] - im * sin[None, :], re)
    new_im = tl.where(rotated[None, :], re * sin[None, :] + im * cos[None, :], im)
    out = tl.join(new_re, new_im).reshape(INNER, D)
    tl.store(y_ptr + offs, out.to(y_ptr.dtype.element_ty), mask=keep)


@triton.jit
def _unrope_quant_kernel(x_ptr, y_ptr, cs_ptr, pos_ptr, inner, stride_t, stride_i, stride_cs,
                         D: tl.constexpr, ROTARY: tl.constexpr, INNER: tl.constexpr):
    """``_rope_kernel``'s inverse rotation rounded to ``y``'s dtype, then ``_fake_quant_fp8_kernel``'s
    quantization of each 32 values (``D`` a multiple of 32: no block crosses a row), in one pass."""
    t = tl.program_id(0)
    rows = tl.program_id(1) * INNER + tl.arange(0, INNER)
    pair = tl.arange(0, D // 2)
    first = pair - (D - ROTARY) // 2
    rotated = first >= 0
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cos = tl.load(cs_ptr + pos * stride_cs + first, mask=rotated, other=1.0)
    sin = -tl.load(cs_ptr + pos * stride_cs + ROTARY // 2 + first, mask=rotated, other=0.0)
    offs = t * stride_t + rows[:, None] * stride_i + tl.arange(0, D)[None, :]
    keep = rows[:, None] < inner
    v = tl.load(x_ptr + offs, mask=keep, other=0.0).to(tl.float32)
    re, im = tl.split(v.reshape(INNER, D // 2, 2))
    new_re = tl.where(rotated[None, :], re * cos[None, :] - im * sin[None, :], re)
    new_im = tl.where(rotated[None, :], re * sin[None, :] + im * cos[None, :], im)
    r = tl.join(new_re, new_im).reshape(INNER, D).to(y_ptr.dtype.element_ty).to(tl.float32)
    blocks = r.reshape(INNER * D // 32, 32)
    amax = tl.maximum(tl.max(tl.abs(blocks), axis=1), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    q = tl.clamp(blocks / scale[:, None], -448.0, 448.0).to(tl.float8e4nv).to(tl.float32)
    out = (q * scale[:, None]).reshape(INNER, D)
    tl.store(y_ptr + offs, out.to(y_ptr.dtype.element_ty), mask=keep)


@triton.jit
def _quant_block(v, row, cols, groups, k, q_ptr, s_ptr, stride_q, stride_s, GROUPS: tl.constexpr):
    """``v`` ``[GROUPS, 32]`` fp32 (already rounded to the activation dtype) quantized as ``_quant_fp8_kernel``."""
    mask = cols < k
    amax = tl.maximum(tl.max(tl.abs(v), axis=1), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    q = tl.clamp(v / scale[:, None], -448.0, 448.0)
    tl.store(q_ptr + row * stride_q + cols, q.to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + row * stride_s + groups, exponent.to(tl.uint8), mask=groups * 32 < k)


@triton.jit
def _rms_quant_kernel(x_ptr, w_ptr, q_ptr, s_ptr, k, eps, stride_x, stride_q, stride_s, GROUPS: tl.constexpr):
    """One program a row: ``rms_norm`` (fp32, rounded to bf16) then ``quant_fp8``."""
    row = tl.program_id(0)
    groups = tl.arange(0, GROUPS)
    cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = cols < k
    v = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(tl.sum(v * v, axis=1), axis=0) / k + eps)
    v = (tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) * (v * rstd)).to(tl.bfloat16).to(tl.float32)
    _quant_block(v, row, cols, groups, k, q_ptr, s_ptr, stride_q, stride_s, GROUPS)


@triton.jit
def _swiglu_quant_kernel(h_ptr, q_ptr, s_ptr, inter, limit, stride_h, stride_q, stride_s, GROUPS: tl.constexpr,
                         CLAMP: tl.constexpr):
    """Grid (rows, blocks): the shared expert's ``silu(min(gate, limit)) * clamp(up, +-limit)`` from the
    ``[gate | up]`` GEMM output (bf16), rounded to bf16, then ``quant_fp8``."""
    row = tl.program_id(0)
    groups = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    cols = groups[:, None] * 32 + tl.arange(0, 32)[None, :]
    mask = cols < inter
    g = tl.load(h_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(h_ptr + row * stride_h + inter + cols, mask=mask, other=0.0).to(tl.float32)
    if CLAMP:
        u = tl.clamp(u, -limit, limit)
        g = tl.minimum(g, limit)
    a = (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16).to(tl.float32)
    _quant_block(a, row, cols, groups, inter, q_ptr, s_ptr, stride_q, stride_s, GROUPS)


def _gemm_fp8(q: torch.Tensor, s: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``linear_fp8`` after its quantization: bf16 ``[M, N]``."""
    return gemm_a8w8_blockscale(q, weight.view(torch.float8_e4m3fn), s, scale.view(torch.uint8), dtype=torch.bfloat16)


def rms_quant(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``quant_fp8(rms_norm(x, weight, eps))`` in one kernel (``x`` ``[M, K]`` bf16, K at most 8192)."""
    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((m, -(-k // BLOCK)), dtype=torch.uint8, device=x.device)
    if m:
        _rms_quant_kernel[(m,)](x, weight, q, s, k, eps, x.stride(0), q.stride(0), s.stride(0),
                                GROUPS=triton.next_power_of_2(s.shape[1]))  # pyright: ignore[reportArgumentType]
    return q, s


def _rows(x: torch.Tensor) -> torch.Tensor:
    rows = x.reshape(-1, x.shape[-1])
    return rows if rows.is_contiguous() else rows.contiguous()


def fake_quant_fp8(x: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """What ``quant_fp8`` holds of ``x``, as values in ``x``'s dtype, in one Triton kernel."""
    if block != BLOCK:
        v = x.float().unflatten(-1, (-1, block))
        scale = formats.round_scale(v.abs().amax(-1, keepdim=True).clamp_min(1e-4), 1 / FP8_MAX)
        return (formats.to_fp8((v / scale).clamp(-FP8_MAX, FP8_MAX)) * scale).flatten(-2).to(x.dtype)
    rows = _rows(x)
    out = torch.empty_like(rows)
    if rows.shape[0]:
        groups = 8
        _fake_quant_fp8_kernel[(rows.shape[0], triton.cdiv(rows.shape[1], groups * BLOCK))](
            rows, out, rows.shape[1], rows.stride(0), out.stride(0),
            GROUPS=groups)  # pyright: ignore[reportArgumentType]
    return out.view(x.shape)


def fake_quant_fp4(x: torch.Tensor, block: int, e4m3_scale: bool = False) -> torch.Tensor:
    """The reference's arithmetic (``fp4_act_quant``): FP4 per ``block`` with a power-of-two scale, or
    an e4m3 one (``e4m3_scale``, the compressed KV)."""
    v = x.float().unflatten(-1, (-1, block))
    amax = v.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        scale = formats.to_fp8((amax.clamp_min(6 * 2.0 ** -9) / FP4_MAX).clamp_max(FP8_MAX))
    else:
        scale = formats.round_scale(amax.clamp_min(6 * 2.0 ** -126), 1 / FP4_MAX)
    return (formats.to_fp4((v / scale).clamp(-FP4_MAX, FP4_MAX)) * scale).flatten(-2).to(x.dtype)


def linear_fp8(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, packed: torch.Tensor | None = None
               ) -> torch.Tensor:
    """``x @ weight.T`` with ``x`` quantized to FP8 per 32 and the checkpoint's FP8 ``weight`` (bytes
    ``[N, K]``) with its ue8m0 32 x 32 block scales (bytes ``[N / 32, K / 32]``), in ``x``'s dtype, on
    aiter's MXFP8 GEMM. ``packed`` (the scales as DeepGEMM reads them) is not used."""
    rows = _rows(x)
    n = weight.shape[0]
    if rows.shape[0] == 0:
        return x.new_empty((*x.shape[:-1], n))
    q, s = quant_fp8(rows)
    out = gemm_a8w8_blockscale(q, weight.view(torch.float8_e4m3fn), s, scale.view(torch.uint8),
                               dtype=torch.bfloat16)
    return out.view(*x.shape[:-1], n).to(x.dtype)


# ---------------------------------------------------------------- torch calls (kernels.tilelang's)

def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.linear(x.to(weight.dtype), weight)


def grouped_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bsgd,grd->bsgr", x.unsqueeze(0), weight)[0]


def index_score(q: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    score = torch.einsum("bshd,btd->bsht", q, keys)
    return (score.relu_() * weights.unsqueeze(-1)).sum(dim=2)


def top(scores: torch.Tensor, k: int) -> torch.Tensor:
    """The ``k`` largest, ties to the lower index: ``torch.topk`` takes any of the values tied at the
    ``k``-th place (its kernel collects them with atomics), and a step and its graph chose
    differently (doc/rsi/2026-11-25-rocm-port.md). The indexer's bf16 scores tie often, and the
    ``-inf`` of what a query does not reach always does. (An ``int64`` key made unique by the index,
    then ``topk``, gives the same and is two to three times slower on ROCm.)"""
    return scores.sort(dim=-1, descending=True, stable=True).indices[..., :k]


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    v = x.float()
    return (weight * (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps))).to(x.dtype)


def hc_pre(x: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    return torch.sum(pre.unsqueeze(-1) * x.float(), dim=1).to(x.dtype)


def hc_post(y: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    out = post.unsqueeze(-1) * y.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=1)
    return out.type_as(y)


def silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


def pool(members: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    return (members * scores.softmax(dim=1)).sum(dim=1)


def engram_gate(x: torch.Tensor, kv: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor, eps: float
                ) -> torch.Tensor:
    hc, dim = x.shape[1:]
    key, value = kv.split([hc * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc, dim))
    weight = q_weight.float() * k_weight.float()
    h = x.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (h * weight * key).sum(-1) * rstd * dim ** -0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


@triton.jit
def _gate_topk_kernel(scores_ptr, bias_ptr, w_ptr, i_ptr, n, route_scale, stride_s, TOPK: tl.constexpr,
                      N: tl.constexpr):
    """One program a token: the ``TOPK`` largest ``scores + bias``, ties to the lower index (as a stable
    descending sort), in that order; their scores normalized to sum 1 (plus 1e-20) times ``route_scale``."""
    t = tl.program_id(0)
    e = tl.arange(0, N)
    inside = e < n
    score = tl.load(scores_ptr + t * stride_s + e, mask=inside, other=0.0)
    key = tl.where(inside, score + tl.load(bias_ptr + e, mask=inside, other=0.0), float("-inf"))
    picked = tl.zeros((N,), dtype=tl.int32)
    for i in tl.static_range(TOPK):  # pyright: ignore[reportGeneralTypeIssues]
        best = tl.max(key, axis=0)
        at = tl.min(tl.where(key == best, e, N), axis=0)
        tl.store(i_ptr + t * TOPK + i, at.to(tl.int64))  # pyright: ignore[reportAttributeAccessIssue]
        picked = tl.where(e == at, i + 1, picked)
        key = tl.where(e == at, float("-inf"), key)
    total = tl.sum(tl.where(picked > 0, score, 0.0), axis=0)
    for i in tl.static_range(TOPK):  # pyright: ignore[reportGeneralTypeIssues]
        w = tl.sum(tl.where(picked == i + 1, score, 0.0), axis=0)
        if TOPK > 1:
            w = w / (total + 1e-20)  # pyright: ignore[reportOperatorIssue]
        tl.store(w_ptr + t * TOPK + i, w * route_scale)


def moe_gate(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, topk: int, route_scale: float
             ) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference's gate, the experts tied at the ``topk``-th place taken by ``top``."""
    if x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
        # bf16 x bf16 products are exact in fp32: the fp32 GEMM's sums, without an fp32 copy of the weight
        logits = torch.mm(x.reshape(-1, x.shape[-1]), weight.t(), out_dtype=torch.float32)
    else:
        logits = F.linear(x.float(), weight.float())
    scores = F.softplus(logits).sqrt()
    tokens, n = scores.shape
    if 0 < tokens and n <= 1024 and topk <= 16 and bias.dtype == torch.float32:
        # The choice, the gather and the normalization in one kernel (a sort and four torch calls)
        weights = torch.empty((tokens, topk), dtype=torch.float32, device=x.device)
        indices = torch.empty((tokens, topk), dtype=torch.int64, device=x.device)
        _gate_topk_kernel[(tokens,)](scores, bias.contiguous(), weights, indices, n, float(route_scale),
                                     scores.stride(0), TOPK=topk,  # pyright: ignore[reportArgumentType]
                                     N=triton.next_power_of_2(n))  # pyright: ignore[reportArgumentType]
        return weights, indices
    indices = top(scores + bias, topk)
    weights = scores.gather(1, indices)
    if topk > 1:
        weights /= weights.sum(dim=-1, keepdim=True) + 1e-20
    weights *= route_scale
    return weights, indices


# ---------------------------------------------------------------- the reference's arithmetic, batched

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


def sparse_attn_torch(q: torch.Tensor, source: torch.Tensor, idx: torch.Tensor, sink: torch.Tensor, scale: float
                      ) -> torch.Tensor:
    """``sparse_attn`` in batched torch calls: the listed keys of a chunk of tokens gathered at once."""
    tokens, _, dim = q.shape
    out = torch.empty_like(q)
    keys = idx.shape[1]
    per = max(1, ATTN_BYTES // max(1, keys * dim * source.element_size()))
    for a in range(0, tokens, per):
        taken = idx[a:a + per].long()
        valid = taken >= 0
        kv = source[taken.clamp_min(0)]
        scores = torch.einsum("thd,tkd->thk", q[a:a + per].float(), kv.float()) * scale
        scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
        high = torch.maximum(scores.amax(-1), sink.float()[None, :])
        weights = torch.exp(scores - high[..., None])
        norm = weights.sum(-1) + torch.exp(sink.float()[None, :] - high)
        o = torch.einsum("thk,tkd->thd", weights.to(q.dtype).float(), kv.float())
        out[a:a + per] = (o / norm[..., None]).to(q.dtype)
    return out


def cache_attn(q: torch.Tensor, window: torch.Tensor, window_idx: torch.Tensor, latents: torch.Tensor | None,
               latent_idx: torch.Tensor | None, sink: torch.Tensor, scale: float) -> torch.Tensor:
    """The records read where the caches hold them, in a Gluon kernel (``attention``)."""
    return attention.cache_attn(q, window, window_idx, latents, latent_idx, sink, scale)


def hc_mixes(x: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, norm_eps: float,
             iters: int, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The reference's coefficients and Sinkhorn, as batched torch calls."""
    hc = x.shape[1]
    flat = x.flatten(1).float()
    mixes = F.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    pre = torch.sigmoid(mixes[:, :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (mixes[:, 2 * hc:] * scale[2] + base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = torch.exp(comb - comb.amax(-1, keepdim=True))
    comb = comb / comb.sum(-1, keepdim=True) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def _fused_moe(x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, w13: torch.Tensor, p13: torch.Tensor,
               w2: torch.Tensor, p2: torch.Tensor, limit: float, expert_mask: torch.Tensor | None = None,
               num_local_tokens: torch.Tensor | None = None, scales: torch.Tensor | None = None) -> torch.Tensor:
    """The routed experts' weighted sum on aiter's MXFP4 MoE, bf16 ``[tokens, dim]`` (``x`` bf16, or
    already MXFP8: e4m3 with ``scales``, its e8m0 exponents per 32 values, as aiter's per_1x32 quantizer
    gives them, which the MoE then reads as they are): ``ids`` ``[tokens,
    k]`` the slots that run each choice, the stacks in aiter's layout (``formats.aiter_expert_layout``),
    whose packed scales hold the shuffled ue8m0 scales of ``[rows, K / 32]``; ``expert_mask``: the
    slots of all ranks, 1 for this rank's (the stacks hold those only); ``num_local_tokens``: how many
    of the rows are tokens (a device tensor; the rest of a fixed-size buffer is not read)."""
    if x.shape[0] == 0:
        return x.new_zeros(x.shape, dtype=torch.bfloat16)
    experts = w13.shape[0]
    fp4 = torch.float4_e2m1fn_x2
    up, down = w13.view(fp4), w2.view(fp4)
    # aiter picks its kernels for shuffled weights by this mark, which its shuffle puts on the tensor
    # it returns; the stacks were shuffled in place (formats.aiter_expert_layout), so their views get it.
    up.is_shuffled = down.is_shuffled = True  # pyright: ignore[reportAttributeAccessIssue]
    # aiter defines these enums behind an import fallback, which a type checker reads as possibly None.
    silu = ActivationType.Silu  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
    per_1x32 = QuantType.per_1x32  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
    hidden = x.contiguous() if scales is not None else x.to(torch.bfloat16).contiguous()
    return fused_moe(hidden, up, down, weights.float().contiguous(),
                     ids.to(torch.int32).contiguous(), expert_mask=expert_mask, activation=silu, quant_type=per_1x32,
                     a1_scale=scales, dtype=torch.bfloat16,
                     w1_scale=p13.view(experts * w13.shape[1], -1), w2_scale=p2.view(experts * w2.shape[1], -1),
                     swiglu_limit=limit if limit > 0 else None, gate_mode="interleave", quant_dtype_a=dtypes.fp8,
                     num_local_tokens=num_local_tokens)


def moe_experts(x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor, w13: torch.Tensor, p13: torch.Tensor,
                w2: torch.Tensor, p2: torch.Tensor, limit: float) -> torch.Tensor:
    """On one rank: slot ``i`` holds expert ``i``. Its shapes do not follow the values: a graph records it."""
    return _fused_moe(x, weights, indices, w13, p13, w2, p2, limit).float()


STEP_ROWS = 256
"""From how many rows of a rank in a step ``MoriEP.moe`` runs the shared expert beside the exchange
(a prefill's); fewer (a decode step's) in line."""

MORI_GROUP = "rsinfer.mori"
"""The name the comm group's process group is registered under for mori's symmetric heap."""


class MoriEP:
    """The routed experts among ranks on MoRI's expert-parallel dispatch and combine, as SGLang's
    ``moriep`` dispatcher runs them on MI355X: each rank sends its tokens to the ranks that hold their
    experts and gets back their weighted sums, through mori's symmetric heap and in kernels alone, so
    a step records into a graph. One op for this unit's instance (its buffers in the heap), sized for
    ``max_tokens`` of a rank in a step: every rank of a step exchanges through it, whichever rank
    replays a decode graph and whichever runs a prefill eagerly.

    The heap itself is set up once per process, over the comm group's process group (mori's
    ``shmem_torch_process_group_init``, collective): the name it is registered under says it was."""

    def __init__(self, max_tokens: int) -> None:
        self.max_tokens = max_tokens
        self._op: Any = None
        self._key: tuple[int, ...] = ()
        self._mask: torch.Tensor | None = None
        self._stream: torch.cuda.Stream | None = None
        self.counted = moe_reduce.Counted()
        per_1x32 = QuantType.per_1x32  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
        self._mxfp8 = get_hip_quant(per_1x32)
        """The received count while this op's ``fused_moe`` runs, for ``moe_reduce.hook``."""

    def close(self) -> None:
        self._op = self._mask = None

    def _setup(self, group: Any, local: int, topk: int, hidden: int, device: torch.device) -> Any:
        key = (group.rank, group.size, local, topk, hidden)
        if self._op is not None and self._key == key:
            return self._op
        import mori  # pyright: ignore[reportMissingImports]
        import torch.distributed as dist

        try:
            torch._C._distributed_c10d._register_process_group(MORI_GROUP, dist.group.WORLD)  # pyright: ignore
        except RuntimeError as e:
            if "already registered" not in str(e):
                raise
        else:  # the first time in this process: the heap (every rank of the group at once)
            mori.shmem.shmem_torch_process_group_init(MORI_GROUP)
        cus = torch.cuda.get_device_properties(device).multi_processor_count
        config = mori.ops.EpDispatchCombineConfig(
            # The tokens travel as MXFP8 (e4m3 and an e8m0 byte per 32 values, SGLang's mxfp8 dispatch): half
            # the bytes of bf16, and the MoE reads them without quantizing again; the results are the bf16
            # dispatch's bit for bit. The combine stays bf16: SGLang's FP8 blockwise combine was slower here
            # (decode 20.4 -> 21.4 ms, a 2048-token prefill 160 -> 180 ms) and 2.7% off.
            data_type=dtypes.fp8, rank=group.rank, world_size=group.size, hidden_dim=hidden, scale_dim=hidden // 32,
            scale_type_size=1, max_token_type_size=2, max_num_inp_token_per_rank=self.max_tokens,
            num_experts_per_rank=local, num_experts_per_token=topk, warp_num_per_block=16,
            # mori's intranode combine ends in a grid-wide barrier: no more blocks than CUs (SGLang).
            block_num=min(80, cus), kernel_type=mori.ops.EpDispatchCombineKernelType.IntraNode,
            gpu_per_node=group.size)
        self._op, self._key = mori.ops.EpDispatchCombineOp(config), key
        self._mask = torch.zeros(local * group.size + 1, dtype=torch.int32, device=device)
        self._mask[group.rank * local:(group.rank + 1) * local] = 1
        return self._op

    def ep_experts(self, group: Any, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor,
                   w13: torch.Tensor, p13: torch.Tensor, w2: torch.Tensor, p2: torch.Tensor, limit: float,
                   slots: torch.Tensor | None = None, taken: torch.Tensor | None = None) -> torch.Tensor:
        """``ds.ep_experts@1`` (``kernels.ds1017_ep``'s contract, fp32 out): ``_exchange``."""
        return self._exchange(group, x, weights, indices, w13, p13, w2, p2, limit, slots, taken).float()

    def _exchange(self, group: Any, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor,
                  w13: torch.Tensor, p13: torch.Tensor, w2: torch.Tensor, p2: torch.Tensor, limit: float,
                  slots: torch.Tensor | None = None, taken: torch.Tensor | None = None) -> torch.Tensor:
        """The routed experts' weighted sums, bf16 (MoRI's combine adds in bf16). ``w13`` and ``w2``
        stack this rank's slots, ``rank * local`` onwards; ``slots`` the slot that runs each choice
        (``None``: slot ``i`` holds expert ``i``). Tokens go to the ranks of their slots (dispatch),
        each rank runs its slots on what it got (``fused_moe``, the received count on the device), and
        the weighted sums come back and are added up (combine, in bf16)."""
        if x.shape[0] > self.max_tokens:
            raise ValueError(f"{x.shape[0]} tokens on a rank in a step, the expert-parallel buffers hold "
                             f"{self.max_tokens} (sched.token_budget + batch.max_rows)")
        local = w13.shape[0]
        op = self._setup(group, local, indices.shape[1], x.shape[1], x.device)
        at = (indices if slots is None else slots).to(torch.int32).contiguous()
        if taken is not None:  # without a host round trip (bincount would read its size back)
            first = group.rank * local
            held = (at >= first) & (at < first + local)
            taken.scatter_add_(0, (at - first).clamp(0, local - 1).flatten().long(), held.flatten().to(taken.dtype))
        if x.shape[0]:
            xq, xs = self._mxfp8(x.to(torch.bfloat16).contiguous(), quant_dtype=dtypes.fp8,
                                 scale_type=torch.float8_e8m0fnu)  # pyright: ignore[reportCallIssue]
        else:  # a rank with no tokens still takes part (aiter's quantizer launches no grid of zero rows)
            xq = torch.empty((0, x.shape[1]), dtype=dtypes.fp8, device=x.device)
            xs = torch.empty((0, x.shape[1] // 32), dtype=torch.float8_e8m0fnu, device=x.device)
        rx, rw, rs, rids, count = op.dispatch(xq, weights.float().contiguous(), xs, at)
        self.counted.count = count  # aiter's last reduction stops at the received rows (moe_reduce)
        try:
            out = _fused_moe(rx, rw, rids, w13, p13, w2, p2, limit, self._mask, count, scales=rs)
        finally:
            self.counted.count = None
        return op.combine(out, None, at)[0][:x.shape[0]]

    def moe(self, group: Any, x: torch.Tensor, gate_weight: torch.Tensor, gate_bias: torch.Tensor,
            gate_bf16: torch.Tensor, w13: torch.Tensor, p13: torch.Tensor, w2: torch.Tensor, p2: torch.Tensor,
            sw13: torch.Tensor, ss13: torch.Tensor, sp13: torch.Tensor, sw2: torch.Tensor, ss2: torch.Tensor,
            sp2: torch.Tensor, topk: int, route_scale: float, limit: float, to_physical: torch.Tensor | None = None,
            copies: torch.Tensor | None = None, taken: torch.Tensor | None = None,
            valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """``ds.moe@1`` (``compose.moe``): among ranks with ``ep_experts``. Reads nothing back from the
        device, one rank or several: a graph records it."""
        if group.size == 1 or x.dtype != torch.bfloat16:
            return compose.moe(moe_gate, moe_experts, self.ep_experts, shared_expert, group, x, gate_weight,
                               gate_bias, (w13, p13, w2, p2), (sw13, ss13, sp13, sw2, ss2, sp2), topk, route_scale,
                               limit, to_physical, copies, taken)
        # compose.moe's arithmetic: the routed sum (bf16 out of MoRI's combine) plus the shared expert
        # (bf16), in fp32, rounded once to bf16, which is what a bf16 add computes, in one kernel.
        # In a prefill the shared expert runs on a stream of its own meanwhile: MoRI's dispatch and
        # combine spend much of their time waiting for the other ranks, the combine on 80 of the CUs.
        # Not in a decode step: there it made the step slower (19.9 -> 21.5 ms, 8 rows a rank).
        main = torch.cuda.current_stream(x.device)
        beside = x.shape[0] >= STEP_ROWS
        side = self._side(x.device) if beside else main
        if beside:
            side.wait_stream(main)
        with torch.cuda.stream(side):
            shared = shared_expert(x, sw13, ss13, sp13, sw2, ss2, sp2, limit)
        weights, indices = moe_gate(x, gate_weight, gate_bias, topk, route_scale)
        where = compose.slots(to_physical, copies, indices) if to_physical is not None and copies is not None else None
        routed = self._exchange(group, x, weights, indices, w13, p13, w2, p2, limit, where, taken)
        if beside:
            main.wait_stream(side)
        return routed + shared

    def _side(self, device: torch.device) -> torch.cuda.Stream:
        """The shared expert's stream on ``device``: every use first waits for the main stream, so
        what it allocates is never reused under a kernel still queued there."""
        if self._stream is None or self._stream.device != device:
            self._stream = torch.cuda.Stream(device)
        return self._stream


def engram_fetch(group: Any, ids: torch.Tensor, weights: Sequence[torch.Tensor], scales: Sequence[torch.Tensor],
                 stage: bool = False) -> Any:
    return ep.engram_fetch(group, ids, weights, scales)


# ---------------------------------------------------------------- the compositions over the caches

def rope_fused(x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int, inverse: bool = False
               ) -> torch.Tensor:
    """``compose.rope`` in one Triton kernel (``Pieces.rope``): a new tensor, ``x`` ``[tokens, ..., D]``
    with its tokens' positions; the table read where it is."""
    t, d = x.shape[0], x.shape[-1]
    if t == 0 or d % 2 or rotary % 2 or (d & (d - 1)):
        half = rotary // 2
        pos = positions.long()
        return rotate(x, torch.complex(cos_sin[pos, :half], cos_sin[pos, half:]), rotary, inverse)
    rows = x.reshape(t, -1, d)
    if rows.stride(-1) != 1:
        rows = rows.contiguous()
    out = torch.empty(rows.shape, dtype=x.dtype, device=x.device)
    inner = rows.shape[1]
    block = min(16, triton.next_power_of_2(inner))
    if rows.stride(0) != out.stride(0) or rows.stride(1) != out.stride(1):
        rows = rows.contiguous()
    _rope_kernel[(t, triton.cdiv(inner, block))](
        rows, out, cos_sin, positions, inner, rows.stride(0), rows.stride(1), cos_sin.stride(0),
        D=d, ROTARY=rotary, INNER=block, INVERSE=inverse)  # pyright: ignore[reportArgumentType]
    return out.view(x.shape)


def unrope_quant(x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int) -> torch.Tensor:
    """``fake_quant_fp8(rope_fused(x, ..., inverse=True))`` in one kernel, ``x`` ``[tokens, heads, D]``
    (``D`` a power of two, at least 32); the same values."""
    t, inner, d = x.shape
    rows = x if x.stride(-1) == 1 else x.contiguous()
    out = torch.empty(rows.shape, dtype=x.dtype, device=x.device)
    if rows.stride(0) != out.stride(0) or rows.stride(1) != out.stride(1):
        rows = rows.contiguous()
    block = min(4, triton.next_power_of_2(inner))
    _unrope_quant_kernel[(t, triton.cdiv(inner, block))](
        rows, out, cos_sin, positions, inner, rows.stride(0), rows.stride(1), cos_sin.stride(0),
        D=d, ROTARY=rotary, INNER=block)  # pyright: ignore[reportArgumentType]
    return out


def attn_out(o: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int, groups: int,
             wo_a: torch.Tensor, wo_b: torch.Tensor, so_b: torch.Tensor, po_b: torch.Tensor) -> torch.Tensor:
    """``compose.attn_out`` with the inverse rotation and the FP8 rounding in one kernel
    (``unrope_quant``), and ``wo_b``'s quantization reading ``wo_a``'s per-group products where the
    einsum leaves them (``[tokens, groups, rank]`` in another order: no copy to flatten them). The
    same values."""
    t, _, d = o.shape
    if t == 0 or o.dtype != torch.bfloat16 or d < BLOCK or d & (d - 1) or o.shape[1] % groups:
        return compose.attn_out(PIECES, grouped_linear, o, cos_sin, positions, rotary, groups, wo_a, wo_b, so_b, po_b)
    x = unrope_quant(o, cos_sin, positions, rotary)
    y = grouped_linear(x.view(t, groups, -1), wo_a.view(groups, wo_a.shape[0] // groups, -1))
    if y.stride(-1) != 1 or y.shape[-1] % BLOCK:
        y = y.contiguous()
    q, s = quant_fp8(y)
    return _gemm_fp8(q, s, wo_b, so_b).to(o.dtype)


def rotate(x: torch.Tensor, freqs: torch.Tensor, rotary: int, inverse: bool = False) -> torch.Tensor:
    """``apply_rotary_emb`` on the last ``rotary`` values; a new tensor."""
    tail = torch.view_as_complex(x[..., -rotary:].float().unflatten(-1, (-1, 2)))
    f = freqs.conj() if inverse else freqs
    f = f.view(f.shape[0], *([1] * (tail.dim() - 2)), f.shape[-1])
    out = x.clone()
    out[..., -rotary:] = torch.view_as_real(tail * f).flatten(-2).to(x.dtype)
    return out


PIECES = compose.Pieces(rms_norm=rms_norm, rotate=rotate, fake_quant_fp8=fake_quant_fp8, fake_quant_fp4=fake_quant_fp4,
                        index_score=index_score, top=top, pool=pool, linear_fp8=linear_fp8, silu=silu,
                        rope=rope_fused)
"""The pieces above, for ``kernels.ds1017_compose``."""


def rope(x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int, inverse: bool = False
         ) -> torch.Tensor:
    return compose.rope(PIECES, x, cos_sin, positions, rotary, inverse)


def transform(x: torch.Tensor, norm: torch.Tensor | None, eps: float, cos_sin: torch.Tensor | None,
              positions: torch.Tensor | None, rotary: int, fmt: str,
              out: torch.Tensor | None = None) -> torch.Tensor:
    return compose.transform(PIECES, x, norm, eps, cos_sin, positions, rotary, fmt, out)


def store_cache(x: torch.Tensor, norm: torch.Tensor | None, eps: float, cos_sin: torch.Tensor | None,
                positions: torch.Tensor | None, rotary: int, cache: torch.Tensor, rows: torch.Tensor, fmt: str,
                entries: int, normed: bool = False) -> torch.Tensor | None:
    """In one Triton kernel (``store``)."""
    return store.store_cache(x, norm, eps, cos_sin, positions, rotary, cache, rows, fmt, entries, normed)


def load_values(cache: torch.Tensor, entries: int, segments: torch.Tensor, total: int, fmt: str,
                out: torch.Tensor | None = None) -> torch.Tensor:
    """In ``store``'s loading kernel."""
    return store.load_values(cache, entries, segments, total, fmt, out)


def load_keys(cache: torch.Tensor, entries: int, segments: torch.Tensor, total: int, dim: int
              ) -> tuple[torch.Tensor, torch.Tensor]:
    return compose.load_keys(cache, entries, segments, total, dim)


def quant_index_q(q: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """``compose.quant_index_q`` in ``store``'s kernel: each head's query rotated and quantized as an
    indexer key is (FP4 per 32 with ue8m0 scales, the same two quantizations), written as a record
    of its own (a "page" of one key: its 64 bytes of values, then its 4 scales)."""
    n, heads, dim = q.shape
    records = torch.empty((n * heads, dim // 2 + dim // BLOCK), dtype=torch.uint8, device=q.device)
    rows = torch.arange(n * heads, dtype=torch.int32, device=q.device)
    store.store_cache(q.reshape(n * heads, dim), None, 0.0, cos_sin, positions.repeat_interleave(heads), rotary,
                      records, rows, "key", 1)
    return (records[:, :dim // 2].reshape(n, heads, dim // 2).contiguous(),
            records[:, dim // 2:].reshape(n, heads, dim // BLOCK).contiguous())


def index_topk(q_data: torch.Tensor, q_scales: torch.Tensor, weights: torch.Tensor, k_data: torch.Tensor,
               k_scales: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor, longest: int, topk: int, mode: str,
               candidates: torch.Tensor | None, topk_blocks: int, block: int,
               cache: dict[Any, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Every query over as many keys from its row's first as the longest row of the step has
    (``-inf`` past its own; one read of that count back to the host), scored in a Triton kernel
    (``indexer``); the choice ``compose``'s. The reference scores each row over its own latents:
    what it gives a query is the same (the rest of the width is never chosen), so the result is too."""
    width = min(longest, int((ke - ks).max().item())) if ks.numel() else 0
    score = indexer.scores_rows(q_data, q_scales, weights, k_data, k_scales, ks, ke, width)
    best, chosen = compose.choose(PIECES, score, (ke - ks)[:, None].long(), topk, mode, candidates, topk_blocks, block)
    return torch.where(best >= 0, best + ks[:, None].long(), compose.NONE), chosen


def index_topk_paged(q_data: torch.Tensor, q_scales: torch.Tensor, weights: torch.Tensor, cache: torch.Tensor,
                     entries: int, block_table: torch.Tensor, lens: torch.Tensor, width: int, topk: int, mode: str,
                     candidates: torch.Tensor | None, topk_blocks: int, block: int,
                     step_cache: dict[Any, Any] | None = None
                     ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The scores in a Triton kernel over the cache's pages (``indexer``), the choice ``compose``'s."""
    score = indexer.scores_paged(q_data, q_scales, weights, cache, entries, block_table, lens, width)
    return compose.choose_paged(PIECES, score, entries, block_table, lens, topk, mode, candidates, topk_blocks, block)


def compress(score: torch.Tensor, kv: torch.Tensor, state: torch.Tensor, seq_slot: torch.Tensor, cu_q: torch.Tensor,
             cu_k: torch.Tensor, cu_c: torch.Tensor, c_seq: torch.Tensor, ratio: int) -> torch.Tensor:
    return compose.compress(PIECES, score, kv, state, seq_slot, cu_q, cu_k, cu_c, c_seq, ratio)


def compress_decode(score: torch.Tensor, kv: torch.Tensor, state: torch.Tensor, slot: torch.Tensor,
                    context_lens: torch.Tensor, ratio: int) -> torch.Tensor:
    return compose.compress_decode(PIECES, score, kv, state, slot, context_lens, ratio)


def shared_expert(x: torch.Tensor, w13: torch.Tensor, s13: torch.Tensor, p13: torch.Tensor, w2: torch.Tensor,
                  s2: torch.Tensor, p2: torch.Tensor, limit: float) -> torch.Tensor:
    """``compose.shared_expert`` in four calls: ``x`` quantized once, ``w1`` and ``w3`` in one GEMM, the
    clamps, SwiGLU and ``w2``'s input quantization in one Triton kernel, the ``w2`` GEMM. The GEMM's
    columns are the two products the reference takes."""
    rows = _rows(x)
    if rows.shape[0] == 0 or rows.dtype != torch.bfloat16 or w13.shape[0] % 64:
        return compose.shared_expert(PIECES, x, w13, s13, p13, w2, s2, p2, limit)
    inter = w13.shape[0] // 2
    q, s = quant_fp8(rows)
    h = _gemm_fp8(q, s, w13, s13)
    aq = torch.empty((rows.shape[0], inter), dtype=torch.float8_e4m3fn, device=x.device)
    as_ = torch.empty((rows.shape[0], -(-inter // BLOCK)), dtype=torch.uint8, device=x.device)
    groups = 8
    _swiglu_quant_kernel[(rows.shape[0], triton.cdiv(as_.shape[1], groups))](
        h, aq, as_, inter, float(limit), h.stride(0), aq.stride(0), as_.stride(0),
        GROUPS=groups,  # pyright: ignore[reportArgumentType]
        CLAMP=limit > 0)  # pyright: ignore[reportArgumentType]
    return _gemm_fp8(aq, as_, w2, s2).view(*x.shape[:-1], w2.shape[0]).to(x.dtype)


def engram_hash(tokens: torch.Tensor, multipliers: torch.Tensor, primes: torch.Tensor, offsets: torch.Tensor
                ) -> torch.Tensor:
    return compose.engram_hash(tokens, multipliers, primes, offsets)


def hc_step(x: torch.Tensor | None, residual: torch.Tensor, pre: torch.Tensor, post: torch.Tensor | None,
            comb: torch.Tensor | None, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
            norm_weight: torch.Tensor,
            norm_eps: float, iters: int, hc_eps: float, stage: Any = None
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``compose.hc_step`` in one kernel (four copies of the stream; other counts: the torch calls).
    The reference's post mix is ``2 * sigmoid``: the kernel's ``hc_post_mult_value``."""
    if residual.shape[1] != 4:
        return compose.hc_step(hc_post, hc_mixes, hc_pre, rms_norm, x, residual, pre, post, comb, fn, scale, base,
                               norm_weight, norm_eps, iters, hc_eps)
    stream, new_post, new_comb, layer_input, new_pre = mhc_fused_post_pre_delayed_rmsnorm(
        residual.contiguous(), fn.contiguous(), scale.contiguous(), base.contiguous(), norm_eps, hc_eps, hc_eps, 2.0,
        iters, pre, x, post, comb, norm_weight=norm_weight, norm_eps=norm_eps)
    return layer_input, stream, new_pre, new_post.squeeze(-1), new_comb


def attn_qkv(x: torch.Tensor, wq_a: torch.Tensor, sq_a: torch.Tensor, pq_a: torch.Tensor,
             wkv: torch.Tensor, skv: torch.Tensor, pkv: torch.Tensor, q_norm: torch.Tensor, eps: float,
             wq_b: torch.Tensor, sq_b: torch.Tensor, pq_b: torch.Tensor, iwq_b: torch.Tensor | None,
             isq_b: torch.Tensor | None, ipq_b: torch.Tensor | None, heads: int, head_dim: int
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``compose.attn_qkv`` with ``x`` quantized once for ``wq_a`` and ``wkv``, and ``q_norm`` with the
    quantization of its output in one kernel, once for ``wq_b`` and the indexer's ``wq_b``."""
    rows = _rows(x)
    if rows.shape[0] == 0 or rows.dtype != torch.bfloat16 or wq_a.shape[0] > 8192:
        return compose.attn_qkv(PIECES, x, wq_a, sq_a, pq_a, wkv, skv, pkv, q_norm, eps, wq_b, sq_b, pq_b,
                                iwq_b, isq_b, ipq_b, heads, head_dim)
    q8, s8 = quant_fp8(rows)
    qr = _gemm_fp8(q8, s8, wq_a, sq_a)
    kv = _gemm_fp8(q8, s8, wkv, skv)
    r8, rs8 = rms_quant(qr, q_norm, eps)
    q = _gemm_fp8(r8, rs8, wq_b, sq_b).unflatten(-1, (heads, head_dim))
    iq = _gemm_fp8(r8, rs8, iwq_b, isq_b) if iwq_b is not None and isq_b is not None else None
    return q, kv, iq


def cache_attn_out(q: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int,
                   window: torch.Tensor, window_idx: torch.Tensor, latents: torch.Tensor | None,
                   latent_idx: torch.Tensor | None, sink: torch.Tensor, scale: float, groups: int,
                   wo_a: torch.Tensor, wo_b: torch.Tensor, so_b: torch.Tensor, po_b: torch.Tensor,
                   window_cnt: torch.Tensor | None = None, latent_cnt: torch.Tensor | None = None) -> torch.Tensor:
    """``compose.cache_attn_out`` with this backend's ``attn_out``."""
    o = cache_attn(rope_fused(q, cos_sin, positions, rotary), window, window_idx, latents, latent_idx, sink, scale)
    return attn_out(o, cos_sin, positions, rotary, groups, wo_a, wo_b, so_b, po_b)


def sparse_attn_out(q: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int,
                    source: torch.Tensor, idx: torch.Tensor, sink: torch.Tensor, scale: float, groups: int,
                    wo_a: torch.Tensor, wo_b: torch.Tensor, so_b: torch.Tensor, po_b: torch.Tensor) -> torch.Tensor:
    """``compose.sparse_attn_out`` with this backend's ``attn_out``."""
    o = sparse_attn(rope_fused(q, cos_sin, positions, rotary), source, idx, sink, scale)
    return attn_out(o, cos_sin, positions, rotary, groups, wo_a, wo_b, so_b, po_b)


def engram(index: int, x: torch.Tensor, held: torch.Tensor | None, scales: torch.Tensor | None,
           ids: torch.Tensor | None, embed_weight: torch.Tensor, embed_scale: torch.Tensor,
           wkv_w: torch.Tensor, wkv_s: torch.Tensor, wkv_p: torch.Tensor,
           q_weight: torch.Tensor, k_weight: torch.Tensor, eps: float,
           inplace: bool = False) -> torch.Tensor:
    return compose.engram(PIECES, engram_gate, index, x, held, scales, ids, embed_weight, embed_scale,
                          wkv_w, wkv_s, wkv_p, q_weight, k_weight, eps)
