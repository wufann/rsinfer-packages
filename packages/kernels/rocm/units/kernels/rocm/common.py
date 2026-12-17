"""The DS 1017 pieces both AMD backends (``kernels.aiter``, ``kernels.flydsl``) run the same way: Triton
kernels written for the port (RSInfer doc/rsi/2026-11-25-rocm-port.md) and the reference's torch calls.
The two backends differ in the library kernels they call (the dense FP8 GEMM, the routed experts, the
mHC seam, the sparse prefill attention, the MXFP8 quantizer), which ``kernels.rocm.backend`` takes as
arguments; everything here calls none of them.

- FP8 per 32 (``quant_fp8``, ``fake_quant_fp8``, ``rms_quant``, ``swiglu_quant``, ``unrope_quant``): the
  scale is ``2 ** ceil(log2(amax / 448))`` from the float's own exponent, amax at least 1e-4, the
  reference's rounding, bit for bit.
- RoPE (``rope_fused``), the gate's top-k (``moe_gate``, ties to the lower index), the cache records
  (``store_cache``, ``load_values``, ``quant_index_q``: ``store``), the indexer's scores (``indexer``) and
  the decode attention (``cache_attn``: ``attention``, Gluon).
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

from kernels import ds1017_compose as compose
from kernels import ds1017_ep as ep
from kernels import ds1017_formats as formats
from kernels.rocm import attention, store

BLOCK = formats.BLOCK


FP8_MAX = formats.FP8_MAX


FP4_MAX = formats.FP4_MAX


ATTN_BYTES = 1 << 30
"""How many bytes of gathered keys ``sparse_attn`` holds at once: the step's tokens go in chunks."""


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
                         D: tl.constexpr, ROTARY: tl.constexpr, INNER: tl.constexpr, s_ptr=None,
                         FP8: tl.constexpr = False):
    """``_rope_kernel``'s inverse rotation rounded to ``y``'s dtype, then ``_fake_quant_fp8_kernel``'s
    quantization of each 32 values (``D`` a multiple of 32: no block crosses a row), in one pass. ``FP8``:
    ``y`` takes the e4m3 values and ``s`` the ue8m0 exponents (``quant_fp8``'s) ``[tokens, inner, D / 32]``,
    ``x``'s strides."""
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
    r = tl.join(new_re, new_im).reshape(INNER, D).to(x_ptr.dtype.element_ty).to(tl.float32)
    blocks = r.reshape(INNER * D // 32, 32)
    amax = tl.maximum(tl.max(tl.abs(blocks), axis=1), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    if FP8:
        q8 = tl.clamp(blocks / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
        tl.store(y_ptr + offs, q8.reshape(INNER, D), mask=keep)
        g = tl.arange(0, D // 32)
        tl.store(s_ptr + t * (stride_t // 32) + rows[:, None] * (stride_i // 32) + g[None, :],
                 exponent.reshape(INNER, D // 32).to(tl.uint8), mask=keep)
    else:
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


def swiglu_quant(h: torch.Tensor, limit: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The shared expert's ``silu(min(gate, limit)) * clamp(up, +-limit)`` from the ``[gate | up]`` GEMM
    output ``h`` ``[M, 2 * inter]`` (bf16), rounded to bf16 and quantized as ``quant_fp8``, in one kernel."""
    m, inter = h.shape[0], h.shape[1] // 2
    q = torch.empty((m, inter), dtype=torch.float8_e4m3fn, device=h.device)
    s = torch.empty((m, -(-inter // BLOCK)), dtype=torch.uint8, device=h.device)
    groups = 8
    _swiglu_quant_kernel[(m, triton.cdiv(s.shape[1], groups))](
        h, q, s, inter, float(limit), h.stride(0), q.stride(0), s.stride(0),
        GROUPS=groups,  # pyright: ignore[reportArgumentType]
        CLAMP=limit > 0)  # pyright: ignore[reportArgumentType]
    return q, s



def rms_quant(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``quant_fp8(rms_norm(x, weight, eps))`` in one kernel (``x`` ``[M, K]`` bf16, K at most 8192)."""
    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((m, -(-k // BLOCK)), dtype=torch.uint8, device=x.device)
    if m:
        _rms_quant_kernel[(m,)](x, weight, q, s, k, eps, x.stride(0), q.stride(0), s.stride(0),
                                GROUPS=triton.next_power_of_2(s.shape[1]))  # pyright: ignore[reportArgumentType]
    return q, s


def rows_of(x: torch.Tensor) -> torch.Tensor:
    rows = x.reshape(-1, x.shape[-1])
    return rows if rows.is_contiguous() else rows.contiguous()


def fake_quant_fp8(x: torch.Tensor, block: int = BLOCK) -> torch.Tensor:
    """What ``quant_fp8`` holds of ``x``, as values in ``x``'s dtype, in one Triton kernel."""
    if block != BLOCK:
        v = x.float().unflatten(-1, (-1, block))
        scale = formats.round_scale(v.abs().amax(-1, keepdim=True).clamp_min(1e-4), 1 / FP8_MAX)
        return (formats.to_fp8((v / scale).clamp(-FP8_MAX, FP8_MAX)) * scale).flatten(-2).to(x.dtype)
    rows = rows_of(x)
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


GATE_ROWS, GATE_SPLITS = 256, 10
"""Up to how many rows ``moe_gate`` takes the split GEMV (``_gate_partial_kernel``), and in how many parts of K."""


@triton.jit
def _gate_partial_kernel(x_ptr, w_ptr, out_ptr, m, n, k, KS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                         BK: tl.constexpr):
    """The gate's products ``x @ w.T`` over the ``KS`` columns of split ``program_id(2)``: fp32 partial sums
    ``[splits, m, n]`` (``_gate_topk_kernel`` adds them up in split order)."""
    pn, pm, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(ps * KS, ps * KS + KS, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(x_ptr + rm[:, None] * k + rk[None, :], mask=rm[:, None] < m, other=0.0)
        b = tl.load(w_ptr + rn[:, None] * k + rk[None, :], mask=rn[:, None] < n, other=0.0)
        acc += tl.dot(a, tl.trans(b))
    tl.store(out_ptr + (ps * m + rm[:, None]) * n + rn[None, :], acc, mask=(rm[:, None] < m) & (rn[None, :] < n))


@triton.jit
def _gate_topk_kernel(scores_ptr, bias_ptr, w_ptr, i_ptr, n, route_scale, stride_s, TOPK: tl.constexpr,
                      N: tl.constexpr, LOGITS: tl.constexpr, SHARED: tl.constexpr = -1,
                      WIDTH: tl.constexpr = 0, PARTS: tl.constexpr = 1, stride_part=0):
    """One program a token: the ``TOPK`` largest ``scores + bias``, ties to the lower index (as a stable
    descending sort), in that order; their scores normalized to sum 1 (plus 1e-20) times ``route_scale``.
    ``LOGITS``: ``scores_ptr`` holds the logits, and the scores are ``sqrt(softplus(logits))`` (torch's
    ``softplus``: the logit itself above 20). ``SHARED`` (at least 0): a last choice of that slot, weight 1
    (a shared expert among the routed ones). ``WIDTH``: a row's choices (``TOPK``, or one more). ``PARTS``:
    the logits as that many partial sums ``stride_part`` apart, added in order."""
    t = tl.program_id(0)
    e = tl.arange(0, N)
    inside = e < n
    score = tl.load(scores_ptr + t * stride_s + e, mask=inside, other=0.0)
    for part in tl.static_range(1, PARTS):  # pyright: ignore[reportGeneralTypeIssues]
        score += tl.load(scores_ptr + part * stride_part + t * stride_s + e, mask=inside, other=0.0)
    if LOGITS:
        softplus = tl.where(score > 20.0, score, tl.extra.hip.libdevice.log1p(tl.extra.hip.libdevice.exp(score)))
        score = tl.sqrt_rn(softplus)
    key = tl.where(inside, score + tl.load(bias_ptr + e, mask=inside, other=0.0), float("-inf"))
    picked = tl.zeros((N,), dtype=tl.int32)
    for i in tl.static_range(TOPK):  # pyright: ignore[reportGeneralTypeIssues]
        best = tl.max(key, axis=0)
        at = tl.min(tl.where(key == best, e, N), axis=0)
        tl.store(i_ptr + t * WIDTH + i, at.to(i_ptr.dtype.element_ty))  # pyright: ignore[reportAttributeAccessIssue]
        picked = tl.where(e == at, i + 1, picked)
        key = tl.where(e == at, float("-inf"), key)
    total = tl.sum(tl.where(picked > 0, score, 0.0), axis=0)
    for i in tl.static_range(TOPK):  # pyright: ignore[reportGeneralTypeIssues]
        w = tl.sum(tl.where(picked == i + 1, score, 0.0), axis=0)
        if TOPK > 1:
            w = w / (total + 1e-20)  # pyright: ignore[reportOperatorIssue]
        tl.store(w_ptr + t * WIDTH + i, w * route_scale)
    if SHARED >= 0:
        tl.store(i_ptr + t * WIDTH + TOPK, tl.full((), SHARED, i_ptr.dtype.element_ty))
        tl.store(w_ptr + t * WIDTH + TOPK, tl.full((), 1.0, tl.float32))


@triton.jit
def _add_round_kernel(a_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = at < n
    a = tl.load(a_ptr + at, mask=inside, other=0.0).to(tl.float32)
    tl.store(out_ptr + at, (a + tl.load(b_ptr + at, mask=inside, other=0.0).to(tl.float32)).to(out_ptr.dtype.element_ty),
             mask=inside)


def add_round(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``(a.float() + b.float()).to(a.dtype)`` in one kernel (three in torch)."""
    a, b = a.contiguous(), b.contiguous()
    out = torch.empty_like(a)
    n = a.numel()
    if n:
        _add_round_kernel[(triton.cdiv(n, 2048),)](a, b, out, n, BLOCK=2048, num_warps=4)
    return out


def moe_gate(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, topk: int, route_scale: float,
             shared_slot: int = -1, index_dtype: torch.dtype = torch.int64) -> tuple[torch.Tensor, torch.Tensor]:
    """The reference's gate, the experts tied at the ``topk``-th place taken by ``top``. ``shared_slot``: a last
    choice of that slot with weight 1 (a shared expert among the routed ones). ``index_dtype``: the choices' (int32
    as the MoE kernels read them: no conversion)."""
    rows = x.reshape(-1, x.shape[-1])
    parts = 1
    if (x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16 and x.is_cuda and 0 < rows.shape[0] <= GATE_ROWS
            and rows.shape[1] % (GATE_SPLITS * 256) == 0 and bias.dtype == torch.float32 and weight.shape[0] <= 1024
            and topk <= 16):
        # a decode step's few rows: the products split over K in ``GATE_SPLITS`` parts (many workgroups for a
        # GEMV), which the choice's kernel adds up in order (as an fp32 GEMM would, in another order)
        parts, (m, k), nexp = GATE_SPLITS, rows.shape, weight.shape[0]
        logits = torch.empty((parts, m, nexp), dtype=torch.float32, device=x.device)
        _gate_partial_kernel[(triton.cdiv(nexp, 16), triton.cdiv(m, 16), parts)](
            rows.contiguous(), weight.contiguous(), logits, m, nexp, k, KS=k // parts, BM=16, BN=16, BK=256,
            num_warps=4)
    elif x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
        # bf16 x bf16 products are exact in fp32: the fp32 GEMM's sums, without an fp32 copy of the weight
        logits = torch.mm(rows, weight.t(), out_dtype=torch.float32)
    else:
        logits = F.linear(x.float(), weight.float())
    tokens, n = logits.shape[-2:]
    if 0 < tokens and n <= 1024 and topk <= 16 and bias.dtype == torch.float32:
        # The scores, the choice, the gather and the normalization in one kernel (softplus, sqrt, a sort and four
        # torch calls)
        width = topk + (shared_slot >= 0)
        weights = torch.empty((tokens, width), dtype=torch.float32, device=x.device)
        indices = torch.empty((tokens, width), dtype=index_dtype, device=x.device)
        _gate_topk_kernel[(tokens,)](logits, bias.contiguous(), weights, indices, n, float(route_scale),
                                     logits.stride(-2), TOPK=topk,  # pyright: ignore[reportArgumentType]
                                     N=triton.next_power_of_2(n), LOGITS=True,  # pyright: ignore[reportArgumentType]
                                     SHARED=shared_slot, WIDTH=width, PARTS=parts,  # pyright: ignore[reportArgumentType]
                                     stride_part=tokens * n if parts > 1 else 0,
                                     enable_fp_fusion=False)  # torch's softplus to the bit: no fused multiply-adds
        return weights, indices
    if shared_slot >= 0:
        raise ValueError("a shared slot needs the gate's kernel (bf16 rows, at most 1024 experts, 16 a token)")
    scores = F.softplus(logits).sqrt()
    indices = top(scores + bias, topk)
    weights = scores.gather(1, indices)
    if topk > 1:
        weights /= weights.sum(dim=-1, keepdim=True) + 1e-20
    weights *= route_scale
    return weights, indices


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


def engram_fetch(group: Any, ids: torch.Tensor, weights: Sequence[torch.Tensor], scales: Sequence[torch.Tensor],
                 stage: bool = False) -> Any:
    return ep.engram_fetch(group, ids, weights, scales)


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


def unrope_quant_fp8(x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int
                     ) -> tuple[torch.Tensor, torch.Tensor]:
    """``unrope_quant`` as ``quant_fp8`` holds it: the e4m3 values ``[tokens, heads, D]`` and the ue8m0
    exponents ``[tokens, heads, D / 32]``."""
    t, inner, d = x.shape
    rows = x.contiguous()
    q = torch.empty(rows.shape, dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((t, inner, d // BLOCK), dtype=torch.uint8, device=x.device)
    block = min(4, triton.next_power_of_2(inner))
    _unrope_quant_kernel[(t, triton.cdiv(inner, block))](
        rows, q, cos_sin, positions, inner, rows.stride(0), rows.stride(1), cos_sin.stride(0),
        D=d, ROTARY=rotary, INNER=block, s_ptr=s, FP8=True)  # pyright: ignore[reportArgumentType]
    return q, s


def rotate(x: torch.Tensor, freqs: torch.Tensor, rotary: int, inverse: bool = False) -> torch.Tensor:
    """``apply_rotary_emb`` on the last ``rotary`` values; a new tensor."""
    tail = torch.view_as_complex(x[..., -rotary:].float().unflatten(-1, (-1, 2)))
    f = freqs.conj() if inverse else freqs
    f = f.view(f.shape[0], *([1] * (tail.dim() - 2)), f.shape[-1])
    out = x.clone()
    out[..., -rotary:] = torch.view_as_real(tail * f).flatten(-2).to(x.dtype)
    return out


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


@triton.jit
def _engram_hash_kernel(tok_ptr, mul_ptr, primes_ptr, off_ptr, out_ptr, stride_tok, LAYERS: tl.constexpr,
                        NGRAM: tl.constexpr, HEADS: tl.constexpr, COLS: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, COLS)
    live = cols < (NGRAM - 1) * HEADS
    grams = cols // HEADS + 1  # a column's n-gram: the token and the grams - 1 before it
    for layer in tl.static_range(LAYERS):
        rolling = tl.zeros((COLS,), dtype=tl.int64)
        for j in tl.static_range(NGRAM):
            product = tl.load(tok_ptr + i * stride_tok + j).to(tl.int64) * tl.load(mul_ptr + layer * NGRAM + j).to(tl.int64)
            rolling = tl.where(j <= grams, rolling ^ product, rolling)
        at = layer * (NGRAM - 1) * HEADS + cols
        prime = tl.load(primes_ptr + at, mask=live, other=1).to(tl.int64)
        rest = rolling % prime
        rest = tl.where(rest < 0, rest + prime, rest)  # torch's modulo: the divisor's sign
        tl.store(out_ptr + (i * LAYERS + layer) * ((NGRAM - 1) * HEADS) + cols,
                 rest + tl.load(off_ptr + at, mask=live, other=0).to(tl.int64), mask=live)


def engram_hash(tokens: torch.Tensor, multipliers: torch.Tensor, primes: torch.Tensor, offsets: torch.Tensor
                ) -> torch.Tensor:
    """``compose.engram_hash`` in one kernel (integers: the same values)."""
    n, ngram = tokens.shape
    layers, _, heads = primes.shape
    out = torch.empty((n, layers, (ngram - 1) * heads), dtype=torch.int64, device=tokens.device)
    if n:
        tokens = tokens if tokens.stride(-1) == 1 else tokens.contiguous()
        _engram_hash_kernel[(n,)](tokens, multipliers.contiguous(), primes.contiguous(), offsets.contiguous(), out,
                                  tokens.stride(0), LAYERS=layers, NGRAM=ngram, HEADS=heads,
                                  COLS=triton.next_power_of_2((ngram - 1) * heads), num_warps=1)
    return out
