"""The indexer's scores (``ds.index_topk_paged@1`` and ``ds.index_topk@1`` before their choice) on AMD
GPUs: Triton kernels that read the FP4 keys where they are, in a decode step the cache's pages
(``formats.key_sections``: a page's keys' values, then their scales), in a prefill the keys the step
loaded (``compose.load_keys``), with no gather into a values tensor first.

The arithmetic is the reference's (``compose.index_topk_paged`` over ``index_score``): the queries'
and keys' values exactly (an FP4 value times a power of two: bf16 holds it), their products summed
in fp32 and rounded to bf16 as the bf16 einsum rounds its result, ReLU, the head's weight (rounded
to bf16, as a bf16 product is), and the heads' sum rounded to bf16. Only the order of the sums
differs from the einsum's.
"""
# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportAttributeAccessIssue=false
# pyright: reportIndexIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

TILE = 64
"""Keys a program scores."""


@triton.jit
def _fp4(bytes_):
    """Two e2m1 values a byte, the low nibble first: ``[..., n]`` bytes to fp32 ``[..., 2n]``."""
    codes = tl.join(bytes_ & 0xF, bytes_ >> 4).reshape(bytes_.shape[0], bytes_.shape[1] * 2)
    magnitude = codes & 7
    value = tl.where(magnitude < 2, magnitude.to(tl.float32) * 0.5,
                     (1.0 + (magnitude & 1).to(tl.float32) * 0.5) * tl.exp2(((magnitude >> 1) - 1).to(tl.float32)))
    return tl.where((codes & 8) != 0, -value, value)


@triton.jit
def _dequant(values, scales, ROWS: tl.constexpr, DIM: tl.constexpr):
    """FP4 ``[ROWS, DIM / 2]`` bytes with ue8m0 ``[ROWS, DIM / 32]`` bytes to bf16 ``[ROWS, DIM]``."""
    v = _fp4(values).reshape(ROWS, DIM // 32, 32)
    s = tl.exp2(scales.to(tl.float32) - 127.0)
    return (v * s[:, :, None]).reshape(ROWS, DIM).to(tl.bfloat16)


@triton.jit
def _scores_kernel(q_ptr, qs_ptr, w_ptr, cache_ptr, table_ptr, lens_ptr, out_ptr, width,
                   stride_q, stride_qs, stride_w, stride_table, stride_out,
                   HEADS: tl.constexpr, DIM: tl.constexpr, ENTRIES: tl.constexpr, BLOCK: tl.constexpr,
                   BOUNDED: tl.constexpr = False):
    """Grid (queries, key tiles): ``out[i, j]`` for the ``BLOCK`` keys of tile ``j``, ``-inf`` past
    the query's ``lens``. Page ``p`` of the cache: ``ENTRIES`` keys' values, then their scales.
    ``BOUNDED``: a tile wholly past the query's ``lens`` writes nothing (its scores are left as they were)."""
    i = tl.program_id(0)
    tile = tl.program_id(1)
    if BOUNDED:
        if tile * BLOCK >= tl.load(lens_ptr + i):
            return
    heads = tl.arange(0, HEADS)
    half = tl.arange(0, DIM // 2)
    groups = tl.arange(0, DIM // 32)
    q = _dequant(tl.load(q_ptr + i * stride_q + heads[:, None] * (DIM // 2) + half[None, :]),
                 tl.load(qs_ptr + i * stride_qs + heads[:, None] * (DIM // 32) + groups[None, :]), HEADS, DIM)
    weight = tl.load(w_ptr + i * stride_w + heads).to(tl.float32)
    length = tl.load(lens_ptr + i)
    j = tile * BLOCK + tl.arange(0, BLOCK)
    reached = (j < length) & (j < width)
    page = tl.load(table_ptr + i * stride_table + j // ENTRIES, mask=reached, other=0).to(tl.int64)
    base = page * (ENTRIES * (DIM // 2 + DIM // 32))
    entry = j % ENTRIES
    k = _dequant(tl.load(cache_ptr + base[:, None] + entry[:, None] * (DIM // 2) + half[None, :],
                         mask=reached[:, None], other=0),
                 tl.load(cache_ptr + base[:, None] + ENTRIES * (DIM // 2) + entry[:, None] * (DIM // 32)
                         + groups[None, :], mask=reached[:, None], other=127), BLOCK, DIM)
    score = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)  # [HEADS, BLOCK], the einsum's bf16
    score = (tl.maximum(score, 0.0) * weight[:, None]).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(score, axis=0).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + i * stride_out + j, tl.where(reached, total, float("-inf")), mask=j < width)


@triton.jit
def _scores_rows_kernel(q_ptr, qs_ptr, w_ptr, k_ptr, ks_ptr, starts_ptr, ends_ptr, out_ptr, width,
                        stride_q, stride_qs, stride_w, stride_k, stride_ks, stride_out,
                        HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr):
    """Grid (queries, key tiles): ``out[i, j]`` for the keys ``starts[i] + j`` of tile ``j``, ``-inf``
    from ``ends[i]`` on."""
    i = tl.program_id(0)
    tile = tl.program_id(1)
    heads = tl.arange(0, HEADS)
    half = tl.arange(0, DIM // 2)
    groups = tl.arange(0, DIM // 32)
    q = _dequant(tl.load(q_ptr + i * stride_q + heads[:, None] * (DIM // 2) + half[None, :]),
                 tl.load(qs_ptr + i * stride_qs + heads[:, None] * (DIM // 32) + groups[None, :]), HEADS, DIM)
    weight = tl.load(w_ptr + i * stride_w + heads).to(tl.float32)
    first = tl.load(starts_ptr + i).to(tl.int64)
    j = tile * BLOCK + tl.arange(0, BLOCK)
    key = first + j
    reached = (key < tl.load(ends_ptr + i)) & (j < width)
    k = _dequant(tl.load(k_ptr + key[:, None] * stride_k + half[None, :], mask=reached[:, None], other=0),
                 tl.load(ks_ptr + key[:, None] * stride_ks + groups[None, :], mask=reached[:, None], other=127),
                 BLOCK, DIM)
    score = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
    score = (tl.maximum(score, 0.0) * weight[:, None]).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(score, axis=0).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + i * stride_out + j, tl.where(reached, total, float("-inf")), mask=j < width)


@triton.jit
def _dequant_rows_kernel(v_ptr, s_ptr, out_ptr, rows, stride_v, stride_s, stride_out, DIM: tl.constexpr,
                         BLOCK: tl.constexpr):
    """FP4 rows (``DIM / 2`` bytes, ``DIM / 32`` ue8m0 scales) to bf16, ``BLOCK`` rows a program."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = r < rows
    half = tl.arange(0, DIM // 2)
    groups = tl.arange(0, DIM // 32)
    v = _dequant(tl.load(v_ptr + r[:, None] * stride_v + half[None, :], mask=keep[:, None], other=0),
                 tl.load(s_ptr + r[:, None] * stride_s + groups[None, :], mask=keep[:, None], other=127), BLOCK, DIM)
    tl.store(out_ptr + r[:, None] * stride_out + tl.arange(0, DIM)[None, :], v, mask=keep[:, None])


@triton.jit
def _scores_bf16_kernel(q_ptr, w_ptr, k_ptr, starts_ptr, ends_ptr, out_ptr, n, width, keys, stride_q, stride_w,
                        stride_k, stride_out, HEADS: tl.constexpr, DIM: tl.constexpr, BLOCK: tl.constexpr,
                        QUERIES: tl.constexpr):
    """``_scores_rows_kernel`` on keys and queries already in bf16 (the same values): ``BLOCK`` keys and
    ``QUERIES`` consecutive queries a program, the key tile loaded again only where a query's row
    starts elsewhere (a prefill's queries mostly share one row). Four warps: with eight, DeepSeek-V4.1's
    32 index heads took 3.55 ms for 2048 queries over 8192 keys, with four 0.46 ms. (Two queries as one
    operand of twice the rows measured slower.)"""
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    heads = tl.arange(0, HEADS)
    d = tl.arange(0, DIM)
    first = tl.program_id(0) * QUERIES
    start = tl.load(starts_ptr + first).to(tl.int64)
    # Only keys that exist are read (a tile can run past the loaded keys: a memory fault otherwise).
    k = tl.load(k_ptr + (start + j)[:, None] * stride_k + d[None, :], mask=((j < width) & (start + j < keys))[:, None],
                other=0.0)
    for qi in range(QUERIES):
        i = first + qi
        if i < n:
            here = tl.load(starts_ptr + i).to(tl.int64)
            if here != start:
                start = here
                k = tl.load(k_ptr + (start + j)[:, None] * stride_k + d[None, :],
                            mask=((j < width) & (start + j < keys))[:, None], other=0.0)
            reached = (start + j < tl.load(ends_ptr + i)) & (j < width)
            q = tl.load(q_ptr + i * stride_q + heads[:, None] * DIM + d[None, :])
            weight = tl.load(w_ptr + i * stride_w + heads).to(tl.float32)
            score = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
            score = (tl.maximum(score, 0.0) * weight[:, None]).to(tl.bfloat16).to(tl.float32)
            total = tl.sum(score, axis=0).to(tl.bfloat16).to(tl.float32)
            tl.store(out_ptr + i * stride_out + j, tl.where(reached, total, float("-inf")), mask=j < width)


def dequant_rows(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """FP4 bytes ``[rows, dim / 2]`` with ue8m0 ``[rows, dim / 32]`` to bf16 ``[rows, dim]`` (exact)."""
    rows, half = data.shape
    out = torch.empty((rows, half * 2), dtype=torch.bfloat16, device=data.device)
    if rows:
        block = 32
        _dequant_rows_kernel[(triton.cdiv(rows, block),)](data, scales, out, rows, data.stride(0), scales.stride(0),
                                                          out.stride(0), DIM=half * 2, BLOCK=block, num_warps=4)
    return out


def scores_rows(q_data: torch.Tensor, q_scales: torch.Tensor, weights: torch.Tensor, k_data: torch.Tensor,
                k_scales: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor, width: int) -> torch.Tensor:
    """Each query's scores ``[n, width]`` fp32 over the loaded keys ``starts[i]`` onwards (``k_data``
    ``[keys, dim / 2]`` FP4 bytes, ``k_scales`` ``[keys, dim / 32]``), ``-inf`` from ``ends[i]`` on."""
    n, heads, half = q_data.shape
    out = torch.empty((n, width), dtype=torch.float32, device=q_data.device)
    if n == 0 or width == 0:
        return out
    q_data, q_scales = q_data.reshape(n, -1).contiguous(), q_scales.reshape(n, -1).contiguous()
    weights = weights.reshape(n, heads).contiguous()
    k_data, k_scales = k_data.contiguous(), k_scales.contiguous()
    starts, ends = starts.to(torch.int32).contiguous(), ends.to(torch.int32).contiguous()
    if n < 64:  # a few queries: decoding the FP4 in the scoring kernel is cheaper than two more passes
        _scores_rows_kernel[(n, triton.cdiv(width, TILE))](
            q_data, q_scales, weights, k_data, k_scales, starts, ends, out, width,
            q_data.stride(0), q_scales.stride(0), weights.stride(0), k_data.stride(0), k_scales.stride(0),
            out.stride(0), HEADS=heads, DIM=half * 2, BLOCK=TILE, num_warps=4)
        return out
    # Many queries over the same keys: each key and query decoded to bf16 once, not once a tile.
    q16 = dequant_rows(q_data.view(n * heads, half), q_scales.view(n * heads, -1))
    k16 = dequant_rows(k_data, k_scales)
    queries = 8
    _scores_bf16_kernel[(triton.cdiv(n, queries), triton.cdiv(width, 128))](
        q16, weights, k16, starts, ends, out, n, width, k16.shape[0], heads * half * 2, weights.stride(0),
        k16.stride(0), out.stride(0), HEADS=heads, DIM=half * 2, BLOCK=128, QUERIES=queries,
        num_warps=4)
    return out


def scores_paged(q_data: torch.Tensor, q_scales: torch.Tensor, weights: torch.Tensor, cache: torch.Tensor,
                 entries: int, block_table: torch.Tensor, lens: torch.Tensor, width: int, bounded: bool = False,
                 out: torch.Tensor | None = None) -> torch.Tensor:
    """Each query's scores ``[n, width]`` fp32 over the first ``width`` keys of its row, read through
    its pages ``block_table`` ``[n, pages]``; ``-inf`` from its ``lens`` on (the table there is not read).
    ``bounded``: only the tiles a query reaches are written, the rest of its row left unspecified (for a
    choice that reads each row up to its length: a decode step's width is the longest context's).
    ``q_data`` ``[n, heads, dim / 2]`` FP4 bytes, ``q_scales`` ``[n, heads, dim / 32]`` ue8m0 bytes,
    ``weights`` ``[n, heads]``; ``cache`` the keys' bytes ``[slots, dim / 2 + dim / 32]``."""
    n, heads, half = q_data.shape
    dim = half * 2
    if out is None:
        out = torch.empty((n, width), dtype=torch.float32, device=q_data.device)
    if n == 0 or width == 0:
        return out
    q_data, q_scales = q_data.reshape(n, -1).contiguous(), q_scales.reshape(n, -1).contiguous()
    weights = weights.reshape(n, heads).contiguous()
    table = block_table if block_table.stride(-1) == 1 else block_table.contiguous()
    lens = lens.reshape(n).to(torch.int32).contiguous()
    _scores_kernel[(n, triton.cdiv(width, TILE))](
        q_data, q_scales, weights, cache.view(torch.uint8), table, lens, out, width,
        q_data.stride(0), q_scales.stride(0), weights.stride(0), table.stride(0), out.stride(0),
        # One warp for DeepSeek-V4.1's 32 index heads: 11 us against 19 us on four (8 queries, 2560 keys).
        HEADS=heads, DIM=dim, ENTRIES=entries, BLOCK=TILE, BOUNDED=bounded, num_warps=1 if heads <= 32 else 4)
    return out
