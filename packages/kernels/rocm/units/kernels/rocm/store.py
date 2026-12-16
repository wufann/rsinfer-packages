"""A store into a cache (``ds.store_cache@1``) in one Triton kernel on AMD GPUs: norm, rotation, the
record's quantization and the record's bytes into their row, where ``compose.store_cache`` runs
torch calls for each and builds the record from its values again (``formats.pack_kv``,
``pack_latent``, ``quantize_fp4``).

The arithmetic is the reference's, step by step: the RMS norm in fp32 rounded to the input's dtype,
the rotation of the last ``rotary`` values in fp32 rounded to it, the record's fake quantization,
and the record built from those values the way ``formats`` builds it (its quantizer applied to them
once more: a block whose largest value rounded down to a power of two takes a scale half as large,
so the bytes are the reference's, not only the values). The norm's and the rotation's sums may
contract or associate otherwise than torch's, so a value may differ from the reference's in its last
bit, rarely.

And the way back (``ds.load_values@1``): the records a prefill reads, from where the cache holds them
to bf16 values in one kernel, where ``compose.load_values`` gathers, unpacks in several torch calls
and scatters; the same values.
"""
# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportAttributeAccessIssue=false
# pyright: reportIndexIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportAssignmentType=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from kernels import ds1017_compose as compose

FORMATS = ("fp8", "latent", "key", "v4")
"""The record formats (``compose``'s ``fmt``); the kernel takes one's index."""


@triton.jit
def _signed(v):
    """Whether ``v`` has its sign bit (``-0.0`` too)."""
    return v.to(tl.int32, bitcast=True) < 0


@triton.jit
def _pow2_ceil(t):
    """``2 ** ceil(log2 t)`` from the float's own exponent (``formats.round_scale``), ``t`` normal."""
    bits = t.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    return (exponent << 23).to(tl.float32, bitcast=True)


@triton.jit
def _fp4_round(v):
    """To the nearest e2m1 value, ties to even, keeping ``v``'s sign (``formats.to_fp4``)."""
    a = tl.abs(v)
    step = tl.where(a < 2.0, 0.5, tl.where(a < 4.0, 1.0, 2.0))
    r = libdevice.rint(a / step) * step
    return tl.where(_signed(v), -r, r)


@triton.jit
def _quant(v, BLOCK: tl.constexpr, FMT: tl.constexpr):
    """One quantization of ``v`` ``[groups, BLOCK]`` fp32 as the record's format: its values (fp32)
    and its scales ``[groups]`` (fp32)."""
    amax = tl.max(tl.abs(v), axis=1)
    if FMT == 0 or FMT == 3:
        scale = _pow2_ceil(tl.maximum(amax, 1e-4) * (1.0 / 448.0))
        q = tl.clamp(v / scale[:, None], -448.0, 448.0).to(tl.float8e4nv).to(tl.float32)
    elif FMT == 1:
        scale = tl.minimum(tl.maximum(amax, 6.0 * 2.0 ** -9) / 6.0, 448.0).to(tl.float8e4nv).to(tl.float32)
        q = _fp4_round(tl.clamp(v / scale[:, None], -6.0, 6.0))
    else:
        scale = _pow2_ceil(tl.maximum(amax, 6.0 * 2.0 ** -126) * (1.0 / 6.0))
        q = _fp4_round(tl.clamp(v / scale[:, None], -6.0, 6.0))
    return q, scale


@triton.jit
def _fp4_codes(q):
    """e2m1 values to their 4-bit codes (``formats._fp4_bytes``)."""
    a = tl.abs(q)
    code = tl.where(a < 2.0, a * 2.0, tl.where(a < 4.0, a + 2.0, a * 0.5 + 4.0)).to(tl.int32)
    return code | (_signed(q).to(tl.int32) << 3)


@triton.jit
def _store_kernel(x_ptr, norm_ptr, cos_sin_ptr, pos_ptr, cache_ptr, rows_ptr, normed_ptr, eps,
                  stride_x, stride_cs, stride_cache,
                  D: tl.constexpr, ROTARY: tl.constexpr, FMT: tl.constexpr, ENTRIES: tl.constexpr,
                  HAS_NORM: tl.constexpr, HAS_ROPE: tl.constexpr, NORMED: tl.constexpr, ROUND: tl.constexpr):
    """One program a token: its record into row ``rows[t]`` (``-1``: row 0, the padding page's scratch
    entry). ``ROUND``: the input is bf16, and the reference rounds the norm's and the rotation's results to it."""
    t = tl.program_id(0)
    d = tl.arange(0, D)
    v = tl.load(x_ptr + t * stride_x + d).to(tl.float32)
    if HAS_NORM:
        rstd = libdevice.rsqrt(tl.sum(v * v, axis=0) / D + eps)
        v = tl.load(norm_ptr + d).to(tl.float32) * (v * rstd)
        if ROUND:
            v = v.to(tl.bfloat16).to(tl.float32)
        if NORMED:
            tl.store(normed_ptr + t * D + d, v.to(normed_ptr.dtype.element_ty))
    if HAS_ROPE:
        pos = tl.load(pos_ptr + t).to(tl.int64)
        pair = tl.arange(0, D // 2)
        first = pair - (D - ROTARY) // 2
        rotated = first >= 0
        cos = tl.load(cos_sin_ptr + pos * stride_cs + first, mask=rotated, other=1.0)
        sin = tl.load(cos_sin_ptr + pos * stride_cs + ROTARY // 2 + first, mask=rotated, other=0.0)
        re, im = tl.split(v.reshape(D // 2, 2))
        new_re = tl.where(rotated, re * cos - im * sin, re)
        new_im = tl.where(rotated, re * sin + im * cos, im)
        v = tl.join(new_re, new_im).reshape(D)
        if ROUND:
            v = v.to(tl.bfloat16).to(tl.float32)
    BLOCK: tl.constexpr = 16 if FMT == 1 else 64 if FMT == 3 else 32
    blocks = v.reshape(D // BLOCK, BLOCK)
    q, scale = _quant(blocks, BLOCK, FMT)
    values = q * scale[:, None]  # what the record holds, as values; the record is built from them
    q, scale = _quant(values, BLOCK, FMT)
    row = tl.maximum(tl.load(rows_ptr + t).to(tl.int64), 0)
    groups = tl.arange(0, D // BLOCK)
    half = tl.arange(0, D // 2)
    if FMT == 3:  # the last 64 values (the rotary ones) as bf16 after the 448 e4m3 ones, then the scales
        base = cache_ptr + row * stride_cache
        nope = d < D - 64
        tl.store(base + d, q.reshape(D).to(tl.float8e4nv).to(tl.uint8, bitcast=True), mask=nope)
        rope = v.to(tl.bfloat16).to(tl.uint16, bitcast=True)
        lo = (rope & 0xFF).to(tl.uint8)
        hi = (rope >> 8).to(tl.uint8)
        at = D - 64 + 2 * (d - (D - 64))
        tl.store(base + at, lo, mask=~nope)
        tl.store(base + at + 1, hi, mask=~nope)
        exponent = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
        tl.store(base + D - 64 + 128 + groups, tl.where(groups < D // BLOCK - 1, exponent, 0).to(tl.uint8))
    elif FMT == 0:
        base = cache_ptr + row * stride_cache
        tl.store(base + d, q.reshape(D).to(tl.float8e4nv).to(tl.uint8, bitcast=True))
        exponent = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
        tl.store(base + D + groups, exponent.to(tl.uint8))
    else:
        lo, hi = tl.split(_fp4_codes(q).reshape(D // 2, 2))
        packed = (lo | (hi << 4)).to(tl.uint8)
        if FMT == 1:
            base = cache_ptr + row * stride_cache
            tl.store(base + half, packed)
            tl.store(base + D // 2 + groups, scale.to(tl.float8e4nv).to(tl.uint8, bitcast=True))
        else:
            page = cache_ptr + (row // ENTRIES) * (ENTRIES * stride_cache)
            entry = row % ENTRIES
            tl.store(page + entry * (D // 2) + half, packed)
            exponent = (scale.to(tl.int32, bitcast=True) >> 23) & 0xFF
            tl.store(page + ENTRIES * (D // 2) + entry * (D // 32) + groups, exponent.to(tl.uint8))


def store_cache(x: torch.Tensor, norm: torch.Tensor | None, eps: float, cos_sin: torch.Tensor | None,
                positions: torch.Tensor | None, rotary: int, cache: torch.Tensor, rows: torch.Tensor, fmt: str,
                entries: int, normed: bool = False) -> torch.Tensor | None:
    """``ds.store_cache@1`` (``compose.store_cache``): the records of ``x`` ``[tokens, D]`` normed (with
    ``norm``), rotated (with ``cos_sin``) and quantized into ``cache``'s rows ``rows``; with ``normed``
    it returns ``x`` normed. ``cache``: any shape ending in the record (a key cache: its pages of
    ``entries`` keys, ``formats.key_sections``)."""
    tokens, dim = x.shape
    out = torch.empty((tokens, dim), dtype=x.dtype, device=x.device) if normed else None
    if normed:
        assert norm is not None, "the normed input wanted, and no norm"
    if tokens == 0:
        return out
    x = x if x.stride(-1) == 1 else x.contiguous()
    flat = cache.reshape(-1, cache.shape[-1]).view(torch.uint8)
    rope = cos_sin is not None and positions is not None
    cs_stride = cos_sin.stride(0) if cos_sin is not None else 0
    _store_kernel[(tokens,)](
        x, norm if norm is not None else x, cos_sin if rope else x, positions if rope else rows, flat,
        rows.contiguous(), out if out is not None else x, eps, x.stride(0), cs_stride,
        flat.stride(0), D=dim, ROTARY=rotary if rope else 0, FMT=FORMATS.index(fmt), ENTRIES=entries,
        HAS_NORM=norm is not None, HAS_ROPE=rope, NORMED=normed, ROUND=x.dtype == torch.bfloat16, num_warps=4)
    return out


# ---------------------------------------------------------------- loading records back (ds.load_values@1)

@triton.jit
def _e4m3(b):
    """An e4m3 byte's value as ``formats``' table has it: sign, 4 exponent bits (bias 7), 3 mantissa
    bits, subnormals below 2**-6, no NaN (0x7f is 480; no record holds it)."""
    e = (b >> 3) & 0xF
    m = b & 7
    v = tl.where(e == 0, m.to(tl.float32) * (1.0 / 512.0), ((e + 120) << 23 | m << 20).to(tl.float32, bitcast=True))
    return tl.where((b >> 7) != 0, -v, v)


@triton.jit
def _e2m1(c):
    """An e2m1 nibble's value (``formats.FP4_VALUES``, -0.0 too)."""
    e = (c >> 1) & 3
    m = c & 1
    v = tl.where(e == 0, m.to(tl.float32) * 0.5, ((e + 126) << 23 | m << 22).to(tl.float32, bitcast=True))
    return tl.where((c >> 3) != 0, -v, v)


@triton.jit
def _e8m0(b):
    """A ue8m0 byte's scale, ``2 ** (b - 127)`` (0: the subnormal 2**-127; 255: NaN)."""
    bits = tl.where(b == 0, 0x400000, tl.where(b == 255, 0x7FC00000, b << 23))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _load_kernel(cache_ptr, src_ptr, dst_ptr, out_ptr, stride_c, stride_o, D: tl.constexpr, LATENT: tl.constexpr,
                 V4: tl.constexpr = False):
    """One program a listed record: its values as ``formats.unpack_kv`` / ``unpack_latent`` give them
    (each byte's or nibble's value times its block's scale, fp32), rounded to bf16 into the output
    row the record goes to."""
    r = tl.program_id(0)
    row = cache_ptr + tl.load(src_ptr + r).to(tl.int64) * stride_c
    cols = tl.arange(0, D)
    if V4:  # 448 e4m3 bytes, 64 bf16 (the rotary values), then a ue8m0 scale per 64 of the first 448
        nope = cols < D - 64
        v = _e4m3(tl.load(row + cols, mask=nope, other=0).to(tl.int32))
        s = _e8m0(tl.load(row + D - 64 + 128 + cols // 64, mask=nope, other=127).to(tl.int32))
        at = D - 64 + 2 * (cols - (D - 64))
        lo = tl.load(row + at, mask=~nope, other=0).to(tl.uint16)
        hi = tl.load(row + at + 1, mask=~nope, other=0).to(tl.uint16)
        rotary = (lo | (hi << 8)).to(tl.bfloat16, bitcast=True).to(tl.float32)
        v = tl.where(nope, v, rotary)
        s = tl.where(nope, s, 1.0)
    elif LATENT:  # D / 2 bytes of e2m1 pairs (the low nibble first), then an e4m3 scale per 16 values
        b = tl.load(row + cols // 2).to(tl.int32)
        v = _e2m1(tl.where(cols % 2 == 0, b & 0xF, (b >> 4) & 0xF))
        s = _e4m3(tl.load(row + D // 2 + cols // 16).to(tl.int32))
    else:  # D bytes of e4m3, then a ue8m0 scale per 32 values
        v = _e4m3(tl.load(row + cols).to(tl.int32))
        s = _e8m0(tl.load(row + D + cols // 32).to(tl.int32))
    tl.store(out_ptr + tl.load(dst_ptr + r).to(tl.int64) * stride_o + cols, (v * s).to(tl.bfloat16))


def load_values(cache: torch.Tensor, entries: int, segments: torch.Tensor, total: int, fmt: str,
                out: torch.Tensor | None = None) -> torch.Tensor:
    """``ds.load_values@1`` (``compose.load_values``): the rows ``compose.expand`` lists, each record
    read where the cache holds it and its values written where they go, in one kernel; the same
    values. Other layouts than rows of bytes: ``compose``'s torch calls."""
    latent, v4 = fmt == "latent", fmt == "v4"
    record = cache.shape[-1]
    dim = 512 if v4 else record * 16 // 9 if latent else record * 32 // 33
    if (fmt not in ("fp8", "latent", "v4") or total == 0 or cache.dim() != 2 or cache.dtype != torch.uint8
            or cache.stride(-1) != 1 or dim & (dim - 1) or (out is not None and out.stride(-1) != 1)):
        return compose.load_values(cache, entries, segments, total, fmt, out)
    if out is None:
        out = torch.zeros(total, dim, dtype=torch.bfloat16, device=cache.device)
    else:
        out.zero_()
    src, dst = compose.expand(segments, entries, total)
    _load_kernel[(total,)](cache, src, dst, out, cache.stride(0), out.stride(0), D=dim, LATENT=latent, V4=v4,
                           num_warps=2)
    return out
