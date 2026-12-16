"""Triton kernels of the monokernel step's glue (``ds1017_mono``): what runs between the launches in a few
kernels instead of the layers' torch calls, with the same arithmetic.

- ``engram_rows``: an Engram layer's table rows at the step's hash ids, gathered where the table is (the host
  tables through their device address, ``ds1017_host``; on the card, its own) and dequantized to bf16 in the same
  kernel (``formats.dequant_rows_fp8``, then the cast ``compose.engram`` makes).
- ``post_gate``: ``hc_post`` of the pending sublayer output into the stream, then Engram's gate on it
  (``common.engram_gate``): both in one kernel, the stream settled in registers (rounded to bf16 as ``hc_post``'s
  ``type_as`` rounds it) and never written but gated."""

# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportIndexIssue=false
# pyright: reportAttributeAccessIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rows_kernel(w_base, s_base, ids_ptr, out_ptr, WIDTH: tl.constexpr, SW: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    row = tl.load(ids_ptr + i).to(tl.int64)
    col = tl.arange(0, WIDTH)
    byte = tl.load(w_base.to(tl.pointer_type(tl.uint8)) + row * WIDTH + col)
    code = tl.load(s_base.to(tl.pointer_type(tl.uint8)) + row * SW + col // 32).to(tl.int32)
    # ue8m0: 2 ** (code - 127); 0 is the subnormal 2 ** -127, as formats' table has it
    scale = tl.where(code == 0, 0x400000, code << 23).to(tl.float32, bitcast=True)
    value = byte.to(tl.float8e4nv, bitcast=True).to(tl.float32) * scale
    tl.store(out_ptr + i * WIDTH + col, value.to(tl.bfloat16))


def engram_rows(w_ptr: int, s_ptr: int, ids: torch.Tensor, width: int, sw: int) -> torch.Tensor:
    """Rows ``ids`` ``[n, cols]`` of an FP8 table (bytes at ``w_ptr``, ue8m0 per 32 at ``s_ptr``, device
    addresses) as bf16 ``[n, cols * width]``."""
    flat = ids.reshape(-1).contiguous()
    out = torch.empty((ids.shape[0], ids.shape[1] * width), dtype=torch.bfloat16, device=ids.device)
    if flat.numel():
        _rows_kernel[(flat.numel(),)](w_ptr, s_ptr, flat, out, WIDTH=width, SW=sw, num_warps=2)
    return out


@triton.jit
def _settled(x_ptr, res_ptr, post_ptr, comb_ptr, t, c, d, m, dim, HC: tl.constexpr, HAS_POST: tl.constexpr):
    """Copy ``c`` of token ``t``'s stream at columns ``d``: ``hc_post`` of the pending output, or the stream."""
    if HAS_POST:
        h = tl.load(post_ptr + t * HC + c) * tl.load(x_ptr + t * dim + d, mask=m, other=0.0).to(tl.float32)
        acc = tl.zeros_like(h)
        for j in tl.static_range(HC):
            acc += tl.load(comb_ptr + (t * HC + j) * HC + c) * tl.load(res_ptr + (t * HC + j) * dim + d, mask=m,
                                                                     other=0.0).to(tl.float32)
        return (h + acc).to(tl.bfloat16).to(tl.float32)
    return tl.load(res_ptr + (t * HC + c) * dim + d, mask=m, other=0.0).to(tl.float32)


@triton.jit
def _post_gate_kernel(x_ptr, res_ptr, post_ptr, comb_ptr, kv_ptr, w_ptr, out_ptr, dim, eps, scale,
                      HC: tl.constexpr, BLOCK: tl.constexpr, HAS_POST: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    row = kv_ptr + t * (HC + 1) * dim
    h2 = tl.zeros((BLOCK,), dtype=tl.float32)
    k2 = tl.zeros((BLOCK,), dtype=tl.float32)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for d0 in range(0, dim, BLOCK):
        d = d0 + tl.arange(0, BLOCK)
        m = d < dim
        h = _settled(x_ptr, res_ptr, post_ptr, comb_ptr, t, c, d, m, dim, HC, HAS_POST)
        key = tl.load(row + c * dim + d, mask=m, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c * dim + d, mask=m, other=0.0)
        h2 += h * h
        k2 += key * key
        dot += h * w * key
    rstd = tl.rsqrt(tl.sum(h2, axis=0) / dim + eps) * tl.rsqrt(tl.sum(k2, axis=0) / dim + eps)
    s = tl.sum(dot, axis=0) * rstd * scale
    root = tl.sqrt(tl.maximum(tl.abs(s), 1e-6))
    gate = tl.sigmoid(tl.where(s < 0, -root, root))
    for d0 in range(0, dim, BLOCK):
        d = d0 + tl.arange(0, BLOCK)
        m = d < dim
        h = _settled(x_ptr, res_ptr, post_ptr, comb_ptr, t, c, d, m, dim, HC, HAS_POST)
        value = tl.load(row + HC * dim + d, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + (t * HC + c) * dim + d, (h + gate * value).to(tl.bfloat16), mask=m)


def post_gate(x: torch.Tensor | None, residual: torch.Tensor, post: torch.Tensor | None, comb: torch.Tensor | None,
              kv: torch.Tensor, qk: torch.Tensor, eps: float) -> torch.Tensor:
    """``engram_gate(hc_post(x, residual, post, comb), kv, ...)`` (or of ``residual`` as it is, ``x`` None):
    ``residual`` ``[n, hc, dim]`` bf16, ``kv`` ``[n, (hc + 1) * dim]`` bf16 (one key a copy, then the value),
    ``qk`` ``[hc, dim]`` fp32 (Engram's q and k weights multiplied). ``[n, hc, dim]`` bf16."""
    n, hc, dim = residual.shape
    out = torch.empty_like(residual)
    if n == 0:
        return out
    has_post = x is not None and post is not None and comb is not None
    residual, kv = residual.contiguous(), kv.contiguous()
    xs = x.contiguous() if has_post and x is not None else residual
    ps = post.contiguous().float() if has_post and post is not None else qk
    cs = comb.contiguous().float() if has_post and comb is not None else qk
    _post_gate_kernel[(n, hc)](xs, residual, ps, cs, kv, qk, out, dim, eps, dim ** -0.5, HC=hc, BLOCK=1024,
                               HAS_POST=has_post, num_warps=4)
    return out
