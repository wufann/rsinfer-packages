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
from triton.language.extra import libdevice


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


@triton.jit
def _compress_kernel(score_ptr, kv_ptr, state_ptr, slot_ptr, pos_ptr, out_ptr, dim, ring, stride_slot,
                     stride_in, RATIO: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = d < dim
    s = tl.load(slot_ptr + t).to(tl.int64)
    pos = tl.load(pos_ptr + t).to(tl.int64)
    base = state_ptr + s * stride_slot
    # the token into its entry of the ring (score, then kv); its own member is taken from registers, the
    # group's earlier ones read from the ring
    sc = tl.load(score_ptr + t * stride_in + d, mask=m, other=0.0)
    kv = tl.load(kv_ptr + t * stride_in + d, mask=m, other=0.0)
    tl.store(base + ((pos % ring) * 2) * dim + d, sc, mask=m)
    tl.store(base + ((pos % ring) * 2 + 1) * dim + d, kv, mask=m)
    first = pos // RATIO * RATIO
    top = tl.full((BLOCK,), float("-inf"), dtype=tl.float32)
    for i in tl.static_range(RATIO):
        own = first + i == pos
        at = ((first + i) % ring) * 2
        top = tl.maximum(top, tl.where(own, sc, tl.load(base + at * dim + d, mask=m & ~own, other=0.0)))
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(RATIO):
        own = first + i == pos
        at = ((first + i) % ring) * 2
        total += tl.exp(tl.where(own, sc, tl.load(base + at * dim + d, mask=m & ~own, other=0.0)) - top)
    out = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(RATIO):
        own = first + i == pos
        at = ((first + i) % ring) * 2
        p = tl.exp(tl.where(own, sc, tl.load(base + at * dim + d, mask=m & ~own, other=0.0)) - top) / total
        out += tl.where(own, kv, tl.load(base + (at + 1) * dim + d, mask=m & ~own, other=0.0)) * p
    tl.store(out_ptr + t * dim + d, out.to(tl.bfloat16), mask=m)


def compress_decode(score: torch.Tensor, kv: torch.Tensor, state: torch.Tensor, slot: torch.Tensor,
                    positions: torch.Tensor, ratio: int) -> torch.Tensor:
    """``compose.compress_decode`` with ``common.pool`` for one token a row: each token (at ``positions``) into its
    row's ring ``state`` ``[slots, ring, 2, dim]`` fp32 (score, then kv), then the group it completes pooled (the
    softmax of the members' scores weighting their kv, per dim): ``[tokens, dim]`` bf16, unspecified for a token
    that completes no group. Rows of several tokens a step would race: not for them."""
    n, dim = kv.shape
    out = torch.empty((n, dim), dtype=torch.bfloat16, device=kv.device)
    if n == 0:
        return out
    assert score.stride() == kv.stride() and kv.stride(-1) == 1 and state.is_contiguous()
    _compress_kernel[(n, triton.cdiv(dim, 256))](score, kv, state, slot.contiguous(), positions.contiguous(), out, dim,
                                                state.shape[1], state.stride(0), kv.stride(0), RATIO=ratio, BLOCK=256,
                                                num_warps=2)
    return out


@triton.jit
def _fp4_round(v):
    """To the nearest e2m1 value, ties to even, keeping ``v``'s sign (``formats.to_fp4``; kernels-rocm's store)."""
    a = tl.abs(v)
    step = tl.where(a < 2.0, 0.5, tl.where(a < 4.0, 1.0, 2.0))
    r = libdevice.rint(a / step) * step
    return tl.where(v.to(tl.int32, bitcast=True) < 0, -r, r)


@triton.jit
def _pow2_ceil(t):
    bits = t.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    return (exponent << 23).to(tl.float32, bitcast=True)


@triton.jit
def _fp4_values(bytes_):
    codes = tl.join(bytes_ & 0xF, bytes_ >> 4).reshape(bytes_.shape[0], bytes_.shape[1] * 2)
    magnitude = codes & 7
    value = tl.where(magnitude < 2, magnitude.to(tl.float32) * 0.5,
                     (1.0 + (magnitude & 1).to(tl.float32) * 0.5) * tl.exp2(((magnitude >> 1) - 1).to(tl.float32)))
    return tl.where((codes & 8) != 0, -value, value)


@triton.jit
def _index_scores_kernel(iq_ptr, w_ptr, cs_ptr, pos_ptr, cache_ptr, table_ptr, lens_ptr, cand_ptr, out_ptr, width,
                         w_scale, stride_iq, stride_w, stride_cs, stride_table, stride_cand, stride_out,
                         HEADS: tl.constexpr, DIM: tl.constexpr, ROTARY: tl.constexpr, ENTRIES: tl.constexpr,
                         BLOCK: tl.constexpr, CBLOCK: tl.constexpr, CAND: tl.constexpr):
    """``quant_index_q`` and ``indexer.scores_paged`` (bounded) in one: each program rotates its query's heads
    (the last ``ROTARY`` values, rounded to bf16 as the store rounds them) and quantizes them to FP4 per 32 with
    power-of-two scales, the values the reference's records hold; scores its ``BLOCK`` keys; the head weights
    ``w * w_scale`` rounded to bf16 as the bf16 product is. ``CAND``: keys outside the row's candidate blocks
    (``cand_ptr`` a byte a block of ``CBLOCK``) score ``-inf``."""
    i = tl.program_id(0)
    tile = tl.program_id(1)
    length = tl.load(lens_ptr + i)
    if tile * BLOCK >= length:
        return
    if CAND:  # a tile with no candidate block: -inf, no key read
        j0 = tile * BLOCK + tl.arange(0, BLOCK)
        inside = (j0 < length) & (j0 < width)
        if tl.max(tl.load(cand_ptr + i * stride_cand + j0 // CBLOCK, mask=inside, other=0).to(tl.int32), axis=0) == 0:
            tl.store(out_ptr + i * stride_out + j0, tl.full((BLOCK,), float("-inf"), dtype=tl.float32), mask=j0 < width)
            return
    heads = tl.arange(0, HEADS)
    half = tl.arange(0, DIM // 2)
    groups = tl.arange(0, DIM // 32)
    # the query: [HEADS, DIM / 2] pairs (re, im), rotated on the last ROTARY / 2 pairs
    re = tl.load(iq_ptr + i * stride_iq + heads[:, None] * DIM + 2 * half[None, :]).to(tl.float32)
    im = tl.load(iq_ptr + i * stride_iq + heads[:, None] * DIM + 2 * half[None, :] + 1).to(tl.float32)
    pos = tl.load(pos_ptr + i).to(tl.int64)
    first = half - (DIM - ROTARY) // 2
    rotated = first >= 0
    cos = tl.load(cs_ptr + pos * stride_cs + first, mask=rotated, other=1.0)
    sin = tl.load(cs_ptr + pos * stride_cs + ROTARY // 2 + first, mask=rotated, other=0.0)
    new_re = tl.where(rotated[None, :], re * cos[None, :] - im * sin[None, :], re)
    new_im = tl.where(rotated[None, :], re * sin[None, :] + im * cos[None, :], im)
    v = tl.join(new_re, new_im).reshape(HEADS, DIM).to(tl.bfloat16).to(tl.float32)
    blocks = v.reshape(HEADS * DIM // 32, 32)
    scale = _pow2_ceil(tl.maximum(tl.max(tl.abs(blocks), axis=1), 6.0 * 2.0 ** -126) * (1.0 / 6.0))
    q = (_fp4_round(tl.clamp(blocks / scale[:, None], -6.0, 6.0)) * scale[:, None]).reshape(HEADS, DIM)
    q = q.to(tl.bfloat16)
    weight = (tl.load(w_ptr + i * stride_w + heads).to(tl.float32) * w_scale).to(tl.bfloat16).to(tl.float32)
    j = tile * BLOCK + tl.arange(0, BLOCK)
    reached = (j < length) & (j < width)
    if CAND:
        reached = reached & (tl.load(cand_ptr + i * stride_cand + j // CBLOCK, mask=reached, other=0) != 0)
    page = tl.load(table_ptr + i * stride_table + j // ENTRIES, mask=reached, other=0).to(tl.int64)
    base = page * (ENTRIES * (DIM // 2 + DIM // 32))
    entry = j % ENTRIES
    kb = tl.load(cache_ptr + base[:, None] + entry[:, None] * (DIM // 2) + half[None, :], mask=reached[:, None], other=0)
    ks = tl.load(cache_ptr + base[:, None] + ENTRIES * (DIM // 2) + entry[:, None] * (DIM // 32) + groups[None, :],
                 mask=reached[:, None], other=127)
    k = (_fp4_values(kb).reshape(BLOCK, DIM // 32, 32) * tl.exp2(ks.to(tl.float32) - 127.0)[:, :, None]).reshape(
        BLOCK, DIM).to(tl.bfloat16)
    score = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
    score = (tl.maximum(score, 0.0) * weight[:, None]).to(tl.bfloat16).to(tl.float32)
    total = tl.sum(score, axis=0).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + i * stride_out + j, tl.where(reached, total, float("-inf")), mask=j < width)


def index_scores(iq: torch.Tensor, weights: torch.Tensor, w_scale: float, cos_sin: torch.Tensor,
                 positions: torch.Tensor, cache: torch.Tensor, entries: int, table: torch.Tensor, lens: torch.Tensor,
                 out: torch.Tensor, candidates: torch.Tensor | None, cblock: int, rotary: int) -> torch.Tensor:
    """Each query's scores into ``out`` ``[n, width]`` (a view of rows 16-byte aligned) up to its length (the rest
    left as they were): ``iq`` ``[n, heads * dim]`` bf16 the indexer's queries before rotation, ``weights``
    ``[n, heads]`` its head weights before ``w_scale``, ``cache`` its keys' pages (``formats.key_sections``),
    ``candidates`` ``[n, blocks]`` bytes (nonzero: a candidate block of ``cblock`` keys) or None."""
    n, width = out.shape
    heads = weights.shape[1]
    dim = iq.shape[1] // heads
    if n == 0 or width == 0:
        return out
    iq, weights = iq.contiguous(), weights.contiguous()
    table = table if table.stride(-1) == 1 else table.contiguous()
    cand = candidates if candidates is not None else lens
    _index_scores_kernel[(n, triton.cdiv(width, 64))](
        iq, weights, cos_sin, positions, cache.view(torch.uint8), table, lens, cand, out, width, w_scale,
        iq.stride(0), weights.stride(0), cos_sin.stride(0), table.stride(0),
        candidates.stride(0) if candidates is not None else 0, out.stride(0),
        HEADS=heads, DIM=dim, ROTARY=rotary, ENTRIES=entries, BLOCK=64, CBLOCK=cblock, CAND=candidates is not None,
        num_warps=1 if heads <= 32 else 4)
    return out


@triton.jit
def _candidate_bitmap_kernel(ids_ptr, out_ptr, count, stride_ids, stride_out, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    for c0 in range(0, count, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        ids = tl.load(ids_ptr + i * stride_ids + c, mask=c < count, other=-1)
        tl.store(out_ptr + i * stride_out + ids, tl.full((BLOCK,), 1, dtype=tl.uint8), mask=ids >= 0)


def candidate_bitmap(ids: torch.Tensor, blocks: int) -> torch.Tensor:
    """A byte a block ``[n, blocks]``, 1 for the candidate blocks ``ids`` ``[n, k]`` (``-1``: none) of each row."""
    n, k = ids.shape
    out = torch.zeros((n, blocks), dtype=torch.uint8, device=ids.device)
    if n:
        _candidate_bitmap_kernel[(n,)](ids.contiguous(), out, k, k, blocks, BLOCK=1024, num_warps=4)
    return out


@triton.jit
def _every_row_kernel(pages_ptr, lens_ptr, out_ptr, count_ptr, stride_pages, stride_out, ENTRIES: tl.constexpr,
                      TOPK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    length = tl.minimum(tl.load(lens_ptr + i), TOPK)
    j = tl.arange(0, TOPK)
    page = tl.load(pages_ptr + i * stride_pages + j // ENTRIES, mask=j < length, other=0)
    tl.store(out_ptr + i * stride_out + j, tl.where(j < length, page * ENTRIES + j % ENTRIES, -1))
    tl.store(count_ptr + i, length)


def every_row(pages: torch.Tensor, lens: torch.Tensor, entries: int, topk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The top-k of rows whose lengths fit it, unscored: every row in order (SGLang's decode indexer when
    ``low_ratio_decode_rows_are_identity``), as cache rows of ``pages`` ``[n, pages]`` (``entries`` rows a
    page), ``-1`` past the length: the table ``[n, topk]`` int32 and each row's count."""
    n = lens.shape[0]
    if not lens.is_cuda:  # the same in torch
        j = torch.arange(topk, device=lens.device)
        count = lens.to(torch.int32).clamp(max=topk)
        page = pages.long().gather(1, (j // entries).clamp(max=pages.shape[1] - 1).expand(n, -1))
        return torch.where(j < count[:, None].long(), page * entries + j % entries, -1).to(torch.int32), count
    out = torch.empty((n, topk), dtype=torch.int32, device=lens.device)
    count = torch.empty(n, dtype=torch.int32, device=lens.device)
    if n:
        pages = pages if pages.stride(-1) == 1 else pages.contiguous()
        _every_row_kernel[(n,)](pages, lens, out, count, pages.stride(0), topk, ENTRIES=entries, TOPK=topk,
                                num_warps=4)
    return out, count


@triton.jit
def _stamp_kernel(out_ptr, at):
    dummy = tl.load(out_ptr + at)
    t = tl.inline_asm_elementwise("s_memrealtime $0\ns_waitcnt lgkmcnt(0)", "=s,s", [dummy], dtype=tl.int64,
                                  is_pure=False, pack=1)
    tl.store(out_ptr + at, t)


class Stamps:
    """``RSI_STAMPS=n`` (a diagnosis): the device's real-time clock (100 MHz) written between the kernels of a
    step, graphs included, where no profiler sees them; every n-th step prepared prints the time between the
    marks of the step run last (a replay's, as its graph recorded them), summed by name."""

    def __init__(self, every: int, device: torch.device) -> None:
        self.every, self.buf = every, torch.zeros(8192, dtype=torch.int64, device=device)
        self.names: list[str] = []
        self.graph_names: list[str] = []
        self.capturing = False
        self.calls = 0
        self.at = 0

    def start(self) -> None:
        self.at, self.names = 0, []
        self.capturing = torch.cuda.is_current_stream_capturing()

    def report(self) -> None:
        self.calls += 1
        names = self.graph_names
        if self.calls % self.every or not names:
            return
        torch.cuda.synchronize()
        t = self.buf[:len(names)].tolist()
        total: dict[str, float] = {}
        for i in range(1, len(names)):
            total[names[i]] = total.get(names[i], 0.0) + (t[i] - t[i - 1]) / 100
        import sys
        print(f"stamps: {(t[len(names) - 1] - t[0]) / 1e5:.2f} ms, {len(names)} marks: " + ", ".join(
            f"{k} {v / 1e3:.2f}" for k, v in sorted(total.items(), key=lambda kv: -kv[1])), file=sys.stderr, flush=True)

    def __call__(self, name: str) -> None:
        if self.at < self.buf.numel():
            _stamp_kernel[(1,)](self.buf, self.at)
            self.names.append(name)
            self.at += 1
            if self.capturing:
                self.graph_names = self.names
