"""The decode step's sparse attention over the caches (``ds.cache_attn@1``) on gfx950: a Gluon kernel
that reads the window's FP8 records and the compressed latents' FP4 records where they are, with no
gather into a values tensor first.

The kernel is SGLang's ``compact_attention_hip`` (``sglang/kernels/ops/attention/dsv4/
compact_attention_hip.py``, Apache-2.0), which carries aiter's gfx950 sparse decode tile
(``_qkpv_fp8``, from ``aiter/ops/triton/_gluon_kernels/gfx950/attention/pa_decode_sparse.py``
before ROCm/aiter#4919, MIT), with its split combine (``sparse_decode_reduce_hip.py``). SGLang's
V4.1 pages keep a page's values first and its scales after them; the records here
(``kernels.ds1017_formats``) keep each row's scales right after its own values, so a record is read
at ``row * bytes`` and its scales at ``row * bytes + values``. The arithmetic is SGLang's: the
records' values exactly (an FP8 value times a power of two, an FP4 value times an e4m3 scale: bf16
holds both), the scores and the sum in fp32 on the MFMA, the probabilities rounded to bf16 before
the values are weighted, as the references round them; the sink in the denominator once.
"""
# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportAttributeAccessIssue=false
# pyright: reportIndexIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportArgumentType=false, reportOperatorIssue=false, reportAssignmentType=false

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

DIM = 512
"""The head and record width the kernel is written for (DeepSeek-V4.1's)."""
FP8_RECORD = DIM + DIM // 32
"""A window record: 512 FP8 values, then their 16 ue8m0 scales."""
FP4_RECORD = DIM // 2 + DIM // 16
"""A latent record: 512 FP4 values (256 bytes), then their 32 e4m3 scales."""
TILE = 64
"""Records a program takes at once."""
MAX_SPLITS = 8
RCP_LN2 = gl.constexpr(1.4426950408889634)


@gluon.jit
def _load(cache, offset, valid, BUFFER: gl.constexpr):
    if BUFFER:
        return gl.amd.cdna4.buffer_load(cache, offset.to(gl.int32), valid, other=0)
    return gl.load(cache + offset, valid, 0)


@gluon.jit
def _records(cache, rows, valid, RECORD: gl.constexpr, FP4: gl.constexpr, BUFFER: gl.constexpr,
             G: gl.constexpr):
    """The records at ``rows`` as bf16 ``[TILE, 512]`` (invalid rows read as zeros)."""
    d = gl.arange(0, 512, layout=gl.SliceLayout(0, G))
    base = rows.to(gl.int64) * RECORD
    if FP4:
        PG: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [1, 4], [1, 0])
        pd = gl.arange(0, 256, layout=gl.SliceLayout(0, PG))
        packed_base = gl.convert_layout(base, gl.SliceLayout(1, PG))
        packed_valid = gl.convert_layout(valid, gl.SliceLayout(1, PG))
        packed = _load(cache, packed_base[:, None] + pd[None, :], packed_valid[:, None], BUFFER)
        value = gl.amd.cdna4.scaled_upcast(packed, gl.full((rows.shape[0], 512), 127, gl.uint8, G), gl.bfloat16,
                                           axis=1).to(gl.float32)
        scale = _load(cache, base[:, None] + 256 + d[None, :] // 16, valid[:, None], BUFFER).to(
            gl.float8e4nv, bitcast=True).to(gl.float32)
    else:
        value = _load(cache, base[:, None] + d[None, :], valid[:, None], BUFFER).to(
            gl.float8e4nv, bitcast=True).to(gl.float32)
        exponent = _load(cache, base[:, None] + 512 + d[None, :] // 32, valid[:, None], BUFFER).to(gl.int32)
        scale = gl.where(exponent == 0, 0x00400000, exponent << 23).to(gl.float32, bitcast=True)
        scale = gl.where(exponent == 255, float("nan"), scale)
    return (value * scale).to(gl.bfloat16)


@gluon.jit
def _tile(cache, indices, t, start, length, STRIDE: gl.constexpr, CAPACITY: gl.constexpr, RECORD: gl.constexpr,
          FP4: gl.constexpr, BUFFER: gl.constexpr, G: gl.constexpr, BLOCK: gl.constexpr):
    col = start + gl.arange(0, BLOCK, layout=gl.SliceLayout(1, G))
    row = gl.load(indices + t * STRIDE + col, col < length, -1)
    valid = (col < length) & (row >= 0) & (row < CAPACITY)
    return _records(cache, gl.where(valid, row, 0), valid, RECORD, FP4, BUFFER, G), valid


@gluon.jit
def _step(kv, valid, q_dot, m_i, l_i, acc, head_mask, smem, MF: gl.constexpr, H: gl.constexpr,
          BLOCK: gl.constexpr, SCALE: gl.constexpr):
    """One tile: QK on the MFMA, the online softmax (base 2), PV. Columns of invalid records -inf."""
    neg_inf = float("-inf")
    qk_scale = SCALE * RCP_LN2
    smem.store(kv)
    k = smem.permute([1, 0]).load(gl.DotOperandLayout(1, MF, 8))
    s = gl.amd.cdna4.mfma(q_dot, k, gl.zeros([16, BLOCK], gl.float32, layout=MF))
    mask = gl.convert_layout(valid, gl.SliceLayout(0, MF))[None, :]
    if H % 16 != 0:
        mask = gl.convert_layout(head_mask, gl.SliceLayout(1, MF))[:, None] & mask
    s = gl.where(mask, s, neg_inf)
    m_new = gl.maximum(m_i, gl.max(s, axis=1))
    m_new = gl.where(m_new > neg_inf, m_new, 0.0)
    m_new_s = m_new * qk_scale
    p = gl.exp2(s * qk_scale - m_new_s[:, None])
    alpha = gl.exp2(m_i * qk_scale - m_new_s)
    l_new = l_i * alpha + gl.sum(p, axis=1)
    v = smem.load(gl.DotOperandLayout(1, MF, 8))
    p_dot = gl.convert_layout(p.to(gl.bfloat16), gl.DotOperandLayout(0, MF, 8))
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, MF))[:, None]
    acc = gl.amd.cdna4.mfma(p_dot, v, acc)
    return m_new, l_new, acc


@gluon.jit
def _cache_attn_kernel(Q, K, E, I, EI, L, EL, Acc, Max, Sum, Out, Sink,
                       QS: gl.constexpr, QH: gl.constexpr, H: gl.constexpr,
                       KR: gl.constexpr, ER: gl.constexpr, KN: gl.constexpr, EN: gl.constexpr,
                       IS: gl.constexpr, EIS: gl.constexpr, NK: gl.constexpr, NE: gl.constexpr,
                       KFP4: gl.constexpr, EFP4: gl.constexpr, KBUFFER: gl.constexpr, EBUFFER: gl.constexpr,
                       SPLITS: gl.constexpr, SCALE: gl.constexpr, BLOCK: gl.constexpr,
                       CS=None, POS=None, CSS: gl.constexpr = 0, ROTARY: gl.constexpr = 0,
                       HAS_L: gl.constexpr = False, HAS_EL: gl.constexpr = False):
    """Grid (tokens, splits, head groups of 16). Split ``s`` takes tiles ``s``, ``s + SPLITS``, ... of
    each of the two lists (the window's records in ``K``, then the latents' in ``E``). ``ROTARY``: the
    queries' last ``ROTARY`` values rotated first by the token's position (``common.rope_fused``: the
    table ``CS`` of cosines then sines, ``CSS`` apart, at ``POS``; fp32, rounded to bf16). ``HAS_L`` /
    ``HAS_EL``: each token's count of listed rows ``L`` / ``EL`` (the rest of its list ``-1``): no tile past it."""
    t, split, hg = gl.program_id(0).to(gl.int64), gl.program_id(1), gl.program_id(2)
    MF: gl.constexpr = gl.amd.AMDMFMALayout(version=4, instr_shape=[16, 16, 16], transposed=True,
                                            warps_per_cta=[1, 4])
    G: gl.constexpr = gl.BlockedLayout([1, 16], [8, 8], [1, 4], [1, 0])
    QG: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [1, 4], [1, 0])
    hq = hg * 16 + gl.arange(0, 16, layout=gl.SliceLayout(1, QG))
    dq = gl.arange(0, 512, layout=gl.SliceLayout(0, QG))
    q = gl.load(Q + t * QS + hq[:, None] * QH + dq[None, :], hq[:, None] < H, 0)
    if ROTARY > 0:
        # (re, im) pairs: an even column re * cos - im * sin, an odd one re * sin + im * cos
        partner = gl.load(Q + t * QS + hq[:, None] * QH + (dq ^ 1)[None, :], hq[:, None] < H, 0).to(gl.float32)
        first = dq // 2 - (512 - ROTARY) // 2
        rotated = first >= 0
        pos = gl.load(POS + t).to(gl.int64)
        cos = gl.load(CS + pos * CSS + first, rotated, 1.0)
        sin = gl.load(CS + pos * CSS + ROTARY // 2 + first, rotated, 0.0)
        odd = (dq % 2) == 1
        qf = q.to(gl.float32)
        turned = gl.where(odd[None, :], partner * sin[None, :] + qf * cos[None, :],
                          qf * cos[None, :] - partner * sin[None, :])
        q = gl.where(rotated[None, :], turned, qf).to(gl.bfloat16)
    q_dot = gl.convert_layout(q, gl.DotOperandLayout(0, MF, 8))
    h = hg * 16 + gl.arange(0, 16, layout=gl.SliceLayout(1, MF))
    d = gl.arange(0, 512, layout=gl.SliceLayout(0, MF))
    m = gl.full((16,), -float("inf"), gl.float32, layout=gl.SliceLayout(1, MF))
    den = gl.zeros((16,), gl.float32, layout=gl.SliceLayout(1, MF))
    acc = gl.zeros((16, 512), gl.float32, layout=MF)
    smem = gl.allocate_shared_memory(gl.bfloat16, [BLOCK, 512],
                                     gl.PaddedSharedLayout.with_identity_for([[512, 8]], [BLOCK, 512], [1, 0]))
    for segment in gl.static_range(2):
        if segment == 0 or NE > 0:
            if segment == 0:
                indices, width, stride, capacity = I, NK, IS, KN
                cache, record, fp4, buffer = K, KR, KFP4, KBUFFER
                length = gl.minimum(gl.load(L + t), width) if HAS_L else width
            else:
                indices, width, stride, capacity = EI, NE, EIS, EN
                cache, record, fp4, buffer = E, ER, EFP4, EBUFFER
                length = gl.minimum(gl.load(EL + t), width) if HAS_EL else width
            # every listed row up to the count is read (``-1`` skipped)
            if split * BLOCK < length:
                kv, valid = _tile(cache, indices, t, split * BLOCK, length, stride, capacity, record, fp4, buffer, G,
                                  BLOCK)
                for start in range((split + SPLITS) * BLOCK, length, SPLITS * BLOCK):
                    next_kv, next_valid = _tile(cache, indices, t, start, length, stride, capacity, record, fp4,
                                                buffer, G, BLOCK)
                    m, den, acc = _step(kv, valid, q_dot, m, den, acc, h < H, smem, MF, H, BLOCK, SCALE)
                    kv, valid = next_kv, next_valid
                m, den, acc = _step(kv, valid, q_dot, m, den, acc, h < H, smem, MF, H, BLOCK, SCALE)
    if SPLITS == 1:
        sink = gl.load(Sink + h, h < H, -float("inf")).to(gl.float32)
        scaled_max = m * (SCALE * RCP_LN2)
        final_max = gl.maximum(scaled_max, sink * RCP_LN2)
        weight = gl.exp2(scaled_max - final_max)
        den = den * weight + gl.exp2(sink * RCP_LN2 - final_max)
        acc = acc * weight[:, None]
        out = gl.convert_layout((acc / den[:, None]).to(gl.bfloat16), QG)
        gl.store(Out + (t * H + hq[:, None]) * 512 + dq[None, :], out, hq[:, None] < H)
    else:
        off = (t * SPLITS + split) * H + h
        gl.store(Max + off, m * (SCALE * RCP_LN2), h < H)
        gl.store(Sum + off, den, h < H)
        gl.store(Acc + off[:, None] * 512 + d[None, :], acc, h[:, None] < H)


@triton.jit
def _combine_kernel(part_m, part_l, part_acc, sink_ptr, out_ptr, pm_stride_t, pm_stride_s, pa_stride_t, pa_stride_s,
                    pa_stride_h, out_stride_t, out_stride_h, SPLITS: tl.constexpr, D: tl.constexpr):
    """Grid (tokens, heads): the splits' partial sums (maxima in the base-2 domain) and the sink."""
    rcp_ln2: tl.constexpr = 1.4426950408889634
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    pm_base = t * pm_stride_t + h
    pa_base = t * pa_stride_t + h * pa_stride_h
    sink = tl.load(sink_ptr + h).to(tl.float32)
    m_final = sink * rcp_ln2
    for s in tl.static_range(SPLITS):
        m_final = tl.maximum(m_final, tl.load(part_m + pm_base + s * pm_stride_s))
    l_final = tl.full((), 0.0, tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)
    for s in tl.static_range(SPLITS):
        w = tl.exp2(tl.load(part_m + pm_base + s * pm_stride_s) - m_final)
        l_final = tl.fma(w, tl.load(part_l + pm_base + s * pm_stride_s), l_final)
        acc = tl.fma(w, tl.load(part_acc + pa_base + s * pa_stride_s + d), acc)
    l_final = l_final + tl.exp2(sink * rcp_ln2 - m_final)
    tl.store(out_ptr + t * out_stride_t + h * out_stride_h + d, (acc / l_final).to(out_ptr.dtype.element_ty))


def cache_attn(q: torch.Tensor, window: torch.Tensor, window_idx: torch.Tensor, latents: torch.Tensor | None,
               latent_idx: torch.Tensor | None, sink: torch.Tensor, scale: float,
               rope: tuple[torch.Tensor, torch.Tensor, int] | None = None,
               counts: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None)) -> torch.Tensor:
    """``ds.cache_attn@1``: ``q`` ``[tokens, heads, 512]`` bf16 over the window's records ``window``
    (any shape ending in the record) at the rows ``window_idx`` ``[tokens, w]`` and the latents' records
    ``latents`` at ``latent_idx`` ``[tokens, k]``, ``-1`` none (anywhere in a list: every listed row is
    read). ``rope``: ``q`` before its rotation, and the table, positions and rotary width that rotate it
    (``common.rope_fused``) in the kernel. ``counts``: each token's rows of the window's list and of the latents'
    (int32 ``[tokens]``; its list ``-1`` past them), the tiles past them left out. ``[tokens, heads, 512]`` bf16."""
    tokens, heads, dim = q.shape
    assert dim == DIM and q.dtype == torch.bfloat16, (q.shape, q.dtype)
    if tokens == 0:
        return torch.empty_like(q)
    q = q if q.stride(-1) == 1 else q.contiguous()
    k_rows = window.reshape(-1, window.shape[-1]).view(torch.uint8)
    assert k_rows.shape[-1] == FP8_RECORD, k_rows.shape
    # The indices as they come (int32 or int64): a conversion would be one more kernel a layer.
    idx = window_idx if window_idx.stride(-1) == 1 else window_idx.contiguous()
    if latents is not None and latent_idx is not None:
        e_rows = latents.reshape(-1, latents.shape[-1]).view(torch.uint8)
        assert e_rows.shape[-1] == FP4_RECORD, e_rows.shape
        e_idx = latent_idx if latent_idx.stride(-1) == 1 else latent_idx.contiguous()
        extra = e_idx.shape[1]
    else:
        e_rows, e_idx, extra = k_rows, idx, 0
    groups = triton.cdiv(heads, 16)
    cus = torch.cuda.get_device_properties(q.device).multi_processor_count
    splits = max(1, min(MAX_SPLITS, triton.cdiv(idx.shape[1] + extra, TILE), triton.cdiv(cus, tokens * groups)))
    out = torch.empty((tokens, heads, DIM), dtype=q.dtype, device=q.device)
    if splits == 1:
        acc = maximum = total = out
    else:
        acc = torch.empty((tokens, splits, heads, DIM), dtype=torch.float32, device=q.device)
        maximum = torch.empty((tokens, splits, heads), dtype=torch.float32, device=q.device)
        total = torch.empty_like(maximum)
    sink = sink.contiguous()
    lc, ec = counts
    lc = lc if lc is not None and lc.dtype == torch.int32 and lc.numel() >= tokens else None
    ec = ec if ec is not None and ec.dtype == torch.int32 and ec.numel() >= tokens and extra else None
    _cache_attn_kernel[(tokens, splits, groups)](
        q, k_rows, e_rows, idx, e_idx, lc if lc is not None else idx, ec if ec is not None else idx, acc, maximum,
        total, out, sink,
        QS=q.stride(0), QH=q.stride(1), H=heads, KR=k_rows.stride(0), ER=e_rows.stride(0),
        KN=k_rows.shape[0], EN=e_rows.shape[0], IS=idx.stride(0), EIS=e_idx.stride(0), NK=idx.shape[1], NE=extra,
        KFP4=False, EFP4=True, KBUFFER=k_rows.numel() < 2 ** 31, EBUFFER=e_rows.numel() < 2 ** 31,
        SPLITS=splits, SCALE=scale, BLOCK=TILE, num_warps=4,
        HAS_L=lc is not None, HAS_EL=ec is not None,
        **({} if rope is None else dict(CS=rope[0], POS=rope[1], CSS=rope[0].stride(0), ROTARY=rope[2])))
    if splits > 1:
        _combine_kernel[(tokens, heads)](
            maximum, total, acc, sink, out, maximum.stride(0), maximum.stride(1), acc.stride(0), acc.stride(1),
            acc.stride(2), out.stride(0), out.stride(1), SPLITS=splits, D=DIM, num_warps=1)
    return out
