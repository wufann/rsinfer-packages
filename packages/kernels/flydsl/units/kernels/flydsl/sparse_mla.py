"""A prefill's sparse attention (``ds.sparse_attn``) in a FlyDSL kernel for gfx950: each query token's 64
heads over the latent rows its list names (``source[idx]``, one row the key and the value; ``-1`` none),
with each head's sink in the denominator. ``compose``'s ``sparse_attn``, which ``sparse_attn_torch``
computes in batched torch calls.

One workgroup a token, four waves of 16 heads, 512 values a row:

- the token's list into LDS, the listed keys only and in their order (a stream compaction over the
  workgroup), so the blocks hold keys and a row with few listed keys runs few blocks;
- the keys in blocks of 32 rows gathered by global-to-LDS DMA, a key row (1 KiB) per wave instruction,
  into a ring of two slots; the next block's 8 rows a wave issues are spread over this block's score
  MFMAs, their ids read and made wave-uniform a step ahead;
- the scores transposed, ``S^T = K Q^T``, on 16x16x32 bf16 MFMAs, the query's rows of the wave in
  registers (loaded as whole rows and redistributed through LDS); an online softmax that starts from the
  sink and rescales the output lazily (``RESCALE_TH``);
- ``O^T = V^T P^T``: the probabilities rounded to bf16 are the B operand as the scores' accumulators hold
  them, the A operand the key rows read transposed (``ds_read_b64_tr_b16``) in the order of the scores'
  rows (the block's keys go to the LDS rows ``krow`` so that the two agree); LDS reads ``PF_QK`` /
  ``PF_PV`` ahead of their MFMAs (242 VGPRs, two workgroups a CU);
- the output staged through the free ring and stored as whole rows; tokens dealt to the XCDs in runs
  (``XCD_RUN``); with fewer than 512 tokens, each list split over workgroups and the partials merged.

Written by an agent run of FlyDSL-harness (task ``sparse_mla_prefill_dsv41``, run ``smla-1``,
2026-12-15) from this package's first kernel: 1.55x over it on the task (1.42x on 2048-token chunks,
2.4x on a 64-token tail) and 1.43x on 39 calls dumped from an 8K prefill of the model. Against
``sparse_attn_torch``: 1.5e-3 of the output (the probabilities rounded to bf16 against a running maximum,
a split's partial outputs to bf16, the sums in another order); aiter's ``mla_sparse_prefill`` 3e-3. A
token with no listed key gives 0, as the reference. The result does not depend on timing (no atomics)."""
# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportAttributeAccessIssue=false, reportCallIssue=false
# pyright: reportOperatorIssue=false, reportIndexIssue=false, reportArgumentType=false
# pyright: reportUntypedClassDecorator=false, reportUntypedFunctionDecorator=false, reportInvalidTypeForm=false
# pyright: reportGeneralTypeIssues=false

# No ``from __future__ import annotations``: ``fx.struct`` reads its fields' annotations as types.
import functools
import math
from typing import Any

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.kernels_common import create_llvm_ptr
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, ptr_arg
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from kernels.rocm.common import sparse_attn_torch


HEADS, D, BN, WAVES = 64, 512, 32, 4
"""Query heads, values a row, keys a block, waves (of 16 heads each) a workgroup."""
KSTRIDE = D + 16
"""Elements an LDS key row takes: 32 bytes past the row, so that the 16 rows a fragment reads spread over
the banks."""
SLOT = BN * KSTRIDE
OSTRIDE = D + 8  # elements an LDS output row takes in the epilogue
LOG2E = 1.4426950408889634
RESCALE_TH = 8.0
"""Lazy rescale: the probabilities stay relative to a stale maximum until a score passes it by more than
this (log2 units, so p <= 2^8), and the output is rescaled only then."""
NT = 2
"""Cache policy (nt) of the query loads and output stores with one workgroup a token: they stream past the
L2, which keeps the key rows the tokens share."""
XCD_RUN = 16
"""Tokens dealt to the 8 XCDs in runs of this many: neighbouring tokens share most keys (L2 reuse), and a
first chunk's lists of different lengths spread over the XCDs."""
PF_QK, PF_PV = 4, 2
"""LDS reads in flight ahead of the MFMAs that use them: key fragments (scores), V^T pairs (output)."""


def krow(group: int, j: int) -> int:
    """The LDS row of the key at position 8 ``group`` + ``j`` of a block: the scores' accumulators of lane
    group ``g`` hold rows 4 g .. 4 g + 3 and 16 + 4 g .. 16 + 4 g + 3, which become positions 8 g .. 8 g + 7
    of the probabilities' operand."""
    return 4 * group + j if j < 4 else 16 + 4 * group + (j - 4)


@functools.cache
def launcher(maxk: int, nsplit: int = 1, chunk: int = 0) -> Any:
    """The kernel for lists of at most ``maxk`` keys (a multiple of 1024). With ``nsplit`` > 1, workgroup
    (t, sp) takes list entries sp * chunk .. sp * chunk + chunk - 1 and writes its normalized partial output
    (bf16) to O at token sp * tokens + t and its log2-sum-exp to LSE."""
    ept = maxk // (WAVES * 64)  # list entries a thread compacts
    split = nsplit > 1

    @fx.struct
    class Shared:
        k: fx.Array[fx.BFloat16, 2 * SLOT, 16]
        ids: fx.Array[fx.Int32, maxk + 4 * BN, 16]
        counts: fx.Array[fx.Int32, WAVES, 16]

    def mfma(a: Any, b: Any, acc: Any) -> Any:
        return rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [a, b, acc, 0, 0, 0])

    def wait_dma() -> None:
        # the DMA is inline assembly the compiler does not count: wait for this wave's
        llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)

    @flyc.kernel(known_block_size=[WAVES * 64, 1, 1])
    def sparse_mla_kernel(O: fx.Pointer, Q: fx.Pointer, S: fx.Pointer, I: fx.Pointer, SINK: fx.Pointer,  # noqa: E741
                          LSE: fx.Pointer, scale_log2: fx.Float32, keys_all: fx.Int32, n_src: fx.Int32,
                          tokens: fx.Int32):
        zero0 = fx.Int32(0)
        # workgroups go round-robin over the 8 XCDs: give each XCD a contiguous run of tokens, whose lists
        # share most of their keys, so that its L2 serves the gathers
        bid = fx.Int32(fx.Index(fx.block_idx.x))
        per_xcd = tokens // 8
        t_x = (bid % 8) * per_xcd + bid // 8
        # runs of XCD_RUN tokens dealt to the XCDs in turn: contiguous enough for L2 reuse, interleaved
        # finely enough that lists of different lengths (a first chunk) spread over the XCDs
        jx = bid // 8
        t_c = ((jx // XCD_RUN) * 8 + bid % 8) * XCD_RUN + jx % XCD_RUN
        t_x = (tokens % (8 * XCD_RUN) == zero0).select(t_c, t_x)
        t = fx.Index((tokens % 8 == zero0).select(t_x, bid))
        tid = fx.Index(fx.thread_idx.x)
        wid = tid // 64
        lane = tid % 64
        ln = lane % 16
        lg = lane // 16
        head = wid * 16 + ln
        tok_bytes = HEADS * D * 2
        sp = fx.Int32(fx.Index(fx.block_idx.y))
        lo = sp * chunk
        keys = (keys_all - lo < fx.Int32(chunk)).select(keys_all - lo, fx.Int32(chunk)) if split else keys_all
        orow = fx.Int64(sp) * fx.Int64(tokens) + fx.Int64(t)
        q_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(Q)) + fx.Int64(t) * tok_bytes, num_records_bytes=tok_bytes)
        o_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(O)) + orow * tok_bytes, num_records_bytes=tok_bytes)
        lse_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(LSE)) + orow * (HEADS * 4), num_records_bytes=HEADS * 4)
        # past the source (the row a key that is none reads) the DMA reads zeros
        s_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(S)), num_records_bytes=fx.Int64(n_src) * (D * 2))
        i_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(I)) + (fx.Int64(t) * fx.Int64(keys_all) + fx.Int64(lo)) * 4,
            num_records_bytes=fx.Int64(keys) * 4)
        sink_rsrc = buffer_ops.create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(SINK)),
                                                                num_records_bytes=HEADS * 4)

        lds = fx.SharedAllocator().allocate(Shared).peek()
        kp = lds.k.ptr
        ip = lds.ids.ptr
        cp = lds.counts.ptr
        k_i64 = fx.Int64(fx.ptrtoint(kp))
        v8 = fx.Vector.make_type(8, fx.BFloat16)
        v4i = fx.Vector.make_type(4, fx.Int32)
        wid_s = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(wid).ir_value()))
        zero = fx.Int32(0)
        one = fx.Int32(1)

        def ids8(at: Any) -> list[Any]:
            """8 ids of the compacted list in LDS, from position ``at``."""
            lo = fx.Vector(fx.ptr_load(ip + fx.Int64(at), result_type=v4i))
            hi = fx.Vector(fx.ptr_load(ip + fx.Int64(at + 4), result_type=v4i))
            return [lo[j] if j < 4 else hi[j - 4] for j in range(8)]

        def kids_of(raw: list[Any], real: Any) -> list[Any]:
            """Wave-uniform key ids from 8 list entries (none, or not ``real``: the row past the source)."""
            out = []
            for j in range_constexpr(8):
                kid = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(raw[j]).ir_value()))
                out.append(((kid >= zero) & real).select(kid, n_src))
            return out

        def dma_row(kid: Any, j: int, slot: Any) -> None:
            row = wid_s * 4 + (j if j < 4 else 12 + j)  # krow(wid, j)
            lds_p = create_llvm_ptr(k_i64 + fx.Int64(fx.Int32(slot) * (SLOT * 2) + row * (KSTRIDE * 2)),
                                    fx.AddressSpace.Shared)
            vofs = fx.Int32(kid) * (D * 2) + fx.Int32(lane * 16)
            llvm.InlineAsmOp(None, [lds_p, vofs.ir_value(), s_rsrc, zero.ir_value()],
                             "s_mov_b32 m0, $0\n\ts_nop 0\n\tbuffer_load_dwordx4 $1, $2, $3 offen lds", "s,v,s,s",
                             has_side_effects=True)

        def dma_block(b: Any, slot: Any) -> None:
            """Block ``b``'s keys 8 ``wid`` .. 8 ``wid`` + 7 into ring slot ``slot``, a row an instruction:
            each lane brings 16 bytes, to M0 + 16 x lane. One wait state between writing M0 and the DMA
            that reads it (a hazard on gfx950: the s_nop)."""
            ids = ids8(fx.Index(b) * BN + wid * 8)
            for j in range_constexpr(8):
                kid = fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(ids[j]).ir_value()))
                kid = (kid >= zero).select(kid, n_src)
                row = wid_s * 4 + (j if j < 4 else 12 + j)  # krow(wid, j)
                lds_p = create_llvm_ptr(k_i64 + fx.Int64(fx.Int32(slot) * (SLOT * 2) + row * (KSTRIDE * 2)),
                                        fx.AddressSpace.Shared)
                vofs = kid * (D * 2) + fx.Int32(lane * 16)
                llvm.InlineAsmOp(None, [lds_p, vofs.ir_value(), s_rsrc, zero.ir_value()],
                                 "s_mov_b32 m0, $0\n\ts_nop 0\n\tbuffer_load_dwordx4 $1, $2, $3 offen lds", "s,v,s,s",
                                 has_side_effects=True)

        # the listed keys into LDS in their order: each thread's run of ept entries, its count, a scan of
        # the counts over the wave (shuffles) and over the waves (LDS); -1 to the end of the last block
        at0 = fx.Int32(tid * ept)
        got: list[Any] = []
        for h in range_constexpr(ept // 4):
            v = fx.Vector(buffer_ops.buffer_load(i_rsrc, at0 + 4 * h, vec_width=4, dtype=T.i32))
            got += [v[j] for j in range(4)]
        # the query after the list (the list is on the way to the first DMA, the query only to the scores)
        # this wave's 16 heads of the query, the scores' B operand: lane (n, g) holds values 32 s + 8 g .. + 7
        # (whole rows, 16 bytes a lane, redistributed through LDS before the first DMA)
        q_rows = [buffer_ops.buffer_load(q_rsrc, fx.Int32((wid * 16 + r) * D + lane * 8), vec_width=8, dtype=T.bf16,
                                         cache_modifier=0 if split else NT) for r in range_constexpr(16)]
        sink = fx.Float32(buffer_ops.buffer_load(sink_rsrc, fx.Int32(head), vec_width=1, dtype=T.f32))
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

        listed = [(at0 + j < keys) & (fx.Int32(got[j]) >= zero) for j in range(ept)]
        mine = zero
        for ok in listed:
            mine = mine + ok.select(one, zero)
        upto = mine
        for d in (1, 2, 4, 8, 16, 32):
            upto = upto + (fx.Int32(lane) >= fx.Int32(d)).select(fx.Int32(gpu.shuffle_up(upto, d, 64)), zero)
        if lane == fx.Index(63):
            fx.ptr_store(fx.Vector.from_elements([upto], dtype=fx.Int32), cp + fx.Int64(wid))
        gpu.barrier()
        per_wave = fx.Vector(fx.ptr_load(cp, result_type=v4i))
        dst = upto - mine
        total = zero
        for w in range_constexpr(WAVES):
            dst = dst + (wid_s > fx.Int32(w)).select(fx.Int32(per_wave[w]), zero)
            total = total + fx.Int32(per_wave[w])
        for j in range_constexpr(ept):
            if listed[j]:
                fx.ptr_store(fx.Vector.from_elements([fx.Int32(got[j])], dtype=fx.Int32), ip + fx.Int64(fx.Index(dst)))
            dst = dst + listed[j].select(one, zero)
        if tid < fx.Index(BN):
            fx.ptr_store(fx.Vector.from_elements([fx.Int32(-1)], dtype=fx.Int32), ip + fx.Int64(fx.Index(total) + tid))
        gpu.barrier()
        blocks = (fx.Index(total) + (BN - 1)) // BN
        qw_p = kp + fx.Int64(fx.Index(wid) * (16 * OSTRIDE) + lane * 8)
        for r in range_constexpr(16):
            fx.ptr_store(q_rows[r], qw_p + fx.Int64(r * OSTRIDE))
        qr_p = kp + fx.Int64(fx.Index(wid) * (16 * OSTRIDE) + ln * OSTRIDE + 8 * lg)
        q_frag = [fx.ptr_load(qr_p + fx.Int64(32 * s), result_type=v8) for s in range_constexpr(D // 32)]
        gpu.barrier()
        if fx.Index(0) < blocks:
            dma_block(fx.Index(0), fx.Index(0))
        wait_dma()
        gpu.barrier()

        # the online softmax from the sink: its maximum the sink's (log2 units), its sum exp(0) = 1
        lone = (lg == fx.Index(0)).select(fx.Float32(1.0), fx.Float32(0.0))
        l0 = (sp == zero).select(lone, fx.Float32(0.0)) if split else lone
        nblk = fx.Int32(blocks)
        init = [sink * LOG2E, l0] + [zero4] * (D // 16) + kids_of(ids8(fx.Index(1) * BN + wid * 8), one < nblk)
        res = init
        for b, carry in range(fx.Index(0), blocks, fx.Index(1), init=init):
            m_old = fx.Float32(carry[0])
            l_old = fx.Float32(carry[1])
            acc = [carry[2 + i] for i in range_constexpr(D // 16)]
            kids = [carry[2 + D // 16 + j] for j in range_constexpr(8)]
            cur = b % 2
            # the entries of block b + 2's DMA, for the next step
            raw2 = ids8(fx.Index(b + 2) * BN + wid * 8)
            # the compacted list holds its keys first: positions from ``total`` on are none
            pos0 = fx.Int32(b * BN + lg * 8)
            base = cur * SLOT
            s_acc = [zero4, zero4]
            order = [(s, kt) for s in range(D // 32) for kt in range(2)]

            def ld_k(i):
                s, kt = order[i]
                return fx.ptr_load(kp + fx.Int64(base + (16 * kt + ln) * KSTRIDE + 32 * s + 8 * lg), result_type=v8)
            kbuf = [ld_k(i) for i in range(PF_QK)]
            for i in range_constexpr(len(order)):
                s, kt = order[i]
                if i + PF_QK < len(order):
                    kbuf.append(ld_k(i + PF_QK))
                s_acc[kt] = mfma(kbuf[i], q_frag[s], s_acc[kt])
                if i % 4 == 3:
                    # the next block's rows into the other slot (freed by the barrier closing the step
                    # before), spread over the scores' MFMAs; past the list, zeros
                    dma_row(kids[i // 4], i // 4, 1 - cur)
            # lane (n, g): rows 16 kt + 4 g + i of the block, head n; the block's tail past the list is none
            xs = []
            for kt in range_constexpr(2):
                for i in range_constexpr(4):
                    xs.append((pos0 + (4 * kt + i) < total).select(
                        fx.Float32(fx.Vector(s_acc[kt])[i]) * scale_log2, fx.Float32(-math.inf)))
            top = xs[0]
            for x in xs[1:]:
                top = top.maximumf(x)
            for d in (16, 32):
                top = top.maximumf(top.shuffle_xor(fx.Int32(d), fx.Int32(64)))
            # lazy rescale: the probabilities stay relative to a stale maximum until a score passes it by
            # more than RESCALE_TH (log2 units; p <= 2^TH), so that the output is rarely rescaled
            need = top > m_old + fx.Float32(RESCALE_TH)
            anyneed = fx.Int64(rocdl.ballot(T.i64, need.ir_value())) != fx.Int64(0)
            m_new = anyneed.select(m_old.maximumf(top), m_old)
            alpha = (m_old - m_new).exp2()
            ps = [(x - m_new).exp2() for x in xs]
            psum = ps[0]
            for p in ps[1:]:
                psum = psum + p
            l_new = l_old * alpha + psum
            pb = fx.Vector.from_elements(ps, dtype=fx.Float32).to(fx.BFloat16)
            # V^T by transposed reads: in a lane group g, lane m addresses row krow(g, m // 4) (the upper four:
            # 16 rows on), columns 16 dt + 4 (m % 4); lane n gets the 4 rows' values of column 16 dt + n
            tr_base = k_i64 + fx.Int64((base + (4 * lg + ln // 4) * KSTRIDE + 4 * (ln % 4)) * 2)
            alpha4 = fx.Vector.filled(4, alpha, fx.Float32)
            acc_s = acc
            if anyneed:
                acc_s = [fx.Vector(acc[dt]) * alpha4 for dt in range_constexpr(D // 16)]
            new_acc = []
            def ld_v(dt):
                lo = rocdl.ds_read_tr16_b64(T.vec(4, T.i16), create_llvm_ptr(
                    tr_base + fx.Int64(32 * dt), fx.AddressSpace.Shared)).result
                hi = rocdl.ds_read_tr16_b64(T.vec(4, T.i16), create_llvm_ptr(
                    tr_base + fx.Int64(32 * dt + 16 * KSTRIDE * 2), fx.AddressSpace.Shared)).result
                return (lo, hi)
            vbuf = [ld_v(dt) for dt in range(PF_PV)]
            for dt in range_constexpr(D // 16):
                if dt + PF_PV < D // 16:
                    vbuf.append(ld_v(dt + PF_PV))
                lo, hi = vbuf[dt]
                a = fx.Vector(lo).shuffle(fx.Vector(hi), list(range(8))).bitcast(fx.BFloat16)
                new_acc.append(mfma(a, pb, acc_s[dt]))
            wait_dma()
            gpu.barrier()
            res = yield [m_new, l_new] + new_acc + kids_of(raw2, fx.Int32(b + 2) < nblk)
        l_fin = fx.Float32(res[1])
        for d in (16, 32):
            l_fin = l_fin + l_fin.shuffle_xor(fx.Int32(d), fx.Int32(64))
        has = l_fin > fx.Float32(0.0)
        inv = has.select(fx.Float32(1.0) / l_fin, fx.Float32(0.0))
        lse = has.select(fx.Float32(res[0]) + fx.Float32(fmath.log2(l_fin)), fx.Float32(-math.inf))
        if split:
            if lane < fx.Index(16):
                buffer_ops.buffer_store(lse, lse_rsrc, fx.Int32(head))
        inv4 = fx.Vector.filled(4, inv, fx.Float32)
        # the output through LDS (the key ring is free after the loop's closing barrier): this wave's 16 head
        # rows in LDS, then each row stored whole, 16 bytes a lane
        orow_p = kp + fx.Int64(fx.Index(wid) * (16 * OSTRIDE) + ln * OSTRIDE + 4 * lg)
        for dt in range_constexpr(D // 16):
            o = (fx.Vector(res[2 + dt]) * inv4).to(fx.BFloat16)
            fx.ptr_store(o, orow_p + fx.Int64(16 * dt))
        rd_p = kp + fx.Int64(fx.Index(wid) * (16 * OSTRIDE) + lane * 8)
        for r in range_constexpr(16):
            v = fx.ptr_load(rd_p + fx.Int64(r * OSTRIDE), result_type=v8)
            buffer_ops.buffer_store(v, o_rsrc, fx.Int32((wid * 16 + r) * D + lane * 8), cache_modifier=0 if split else NT)

    @flyc.kernel(known_block_size=[256, 1, 1])
    def merge_kernel(O: fx.Pointer, P: fx.Pointer, LSE: fx.Pointer, tokens: fx.Int32):
        # a thread: 8 values of one (token, head) row; the row's nsplit partials weighed by their lse
        g = fx.Index(fx.block_idx.x) * 256 + fx.Index(fx.thread_idx.x)
        row = fx.Int32(g // (D // 8))
        col = fx.Int32(g % (D // 8)) * 8
        rows = tokens * HEADS
        p_rsrc = buffer_ops.create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(P)),
                                                              num_records_bytes=fx.Int64(rows) * (nsplit * D * 2))
        l_rsrc = buffer_ops.create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(LSE)),
                                                              num_records_bytes=fx.Int64(rows) * (nsplit * 4))
        o_rsrc = buffer_ops.create_buffer_resource_from_addr(fx.Int64(fx.ptrtoint(O)),
                                                              num_records_bytes=fx.Int64(rows) * (D * 2))
        lses = [fx.Float32(buffer_ops.buffer_load(l_rsrc, fx.Int32(s) * rows + row, vec_width=1, dtype=T.f32))
                for s in range_constexpr(nsplit)]
        parts = [fx.Vector(buffer_ops.buffer_load(p_rsrc, (fx.Int32(s) * rows + row) * D + col, vec_width=8,
                                                  dtype=T.bf16)).to(fx.Float32) for s in range_constexpr(nsplit)]
        top = lses[0]
        for x in lses[1:]:
            top = top.maximumf(x)
        ws = [(x - top).exp2() for x in lses]
        tot = ws[0]
        for w in ws[1:]:
            tot = tot + w
        acc = parts[0] * fx.Vector.filled(8, ws[0], fx.Float32)
        for s in range_constexpr(1, nsplit):
            acc = acc + parts[s] * fx.Vector.filled(8, ws[s], fx.Float32)
        acc = acc * fx.Vector.filled(8, fx.Float32(1.0) / tot, fx.Float32)
        buffer_ops.buffer_store(acc.to(fx.BFloat16), o_rsrc, row * D + col)

    @flyc.jit
    def launch(O: fx.Pointer, Q: fx.Pointer, S: fx.Pointer, I: fx.Pointer, SINK: fx.Pointer,  # noqa: E741
               P: fx.Pointer, LSE: fx.Pointer,
               scale_log2: fx.Float32, keys: fx.Int32, n_src: fx.Int32, tokens: fx.Int32, stream: fx.Stream):
        if split:
            sparse_mla_kernel(P, Q, S, I, SINK, LSE, scale_log2, keys, n_src, tokens).launch(
                grid=(fx.Int64(tokens), nsplit, 1), block=(WAVES * 64, 1, 1), stream=stream)
            merge_kernel(O, P, LSE, tokens).launch(
                grid=(fx.Int64(tokens) * (HEADS * D // 8 // 256), 1, 1), block=(256, 1, 1), stream=stream)
        else:
            sparse_mla_kernel(O, Q, S, I, SINK, LSE, scale_log2, keys, n_src, tokens).launch(
                grid=(fx.Int64(tokens), 1, 1), block=(WAVES * 64, 1, 1), stream=stream)

    launch.compile_hints = {"waves_per_eu": 2}  # pyright: ignore[reportFunctionMemberAccess]
    return launch


def plan(tokens: int, keys: int) -> tuple[int, int]:
    """(nsplit, chunk): a token's list split over ``nsplit`` workgroups of ``chunk`` entries when there are
    too few tokens to fill the GPU (fewer than 512), merged by a second kernel; else (1, 0)."""
    ns = 1 if tokens >= 512 else max(1, min(4, -(-512 // tokens)))
    if ns <= 1:
        return 1, 0
    chunk = -(-(-(-keys // ns)) // BN) * BN
    return -(-keys // chunk), chunk


def sparse_attn(q: torch.Tensor, source: torch.Tensor, idx: torch.Tensor, sink: torch.Tensor, scale: float
                ) -> torch.Tensor:
    """``q`` ``[tokens, 64, 512]`` bf16 over the keys ``source[idx]`` (``source`` ``[slots, 512]`` bf16, the
    one latent both key and value; ``idx`` ``[tokens, keys]``, -1 for none), the sink in the denominator:
    ``[tokens, 64, 512]``. Other shapes and dtypes: ``sparse_attn_torch``."""
    tokens, heads, dim = q.shape
    slots = source.shape[0]
    keys = int(idx.shape[1])
    if (tokens == 0 or heads != HEADS or dim != D or q.dtype != torch.bfloat16 or source.dtype != torch.bfloat16
            or keys == 0 or slots * D * 2 >= 1 << 31):
        return sparse_attn_torch(q, source, idx, sink, scale)
    nsplit, chunk = plan(tokens, keys)
    maxk = -(-(chunk if nsplit > 1 else keys) // 1024) * 1024
    out = torch.empty((tokens, heads, dim), dtype=torch.bfloat16, device=q.device)
    # the split's partial outputs and their log-sum-exps (a placeholder without a split)
    part = torch.empty((nsplit * tokens if nsplit > 1 else 1, heads, dim), dtype=torch.bfloat16, device=q.device)
    lse = torch.empty((nsplit * tokens * heads,), dtype=torch.float32, device=q.device)
    q = q.contiguous()
    rows = source.contiguous()
    ids = idx.to(torch.int32).contiguous()
    sinks = sink.float().contiguous()
    _run_compiled(launcher(maxk, nsplit, chunk), ptr_arg(out, fx.BFloat16), ptr_arg(q, fx.BFloat16),
                  ptr_arg(rows, fx.BFloat16), ptr_arg(ids, fx.Int32), ptr_arg(sinks, fx.Float32),
                  ptr_arg(part, fx.BFloat16), ptr_arg(lse, fx.Float32), float(scale) * LOG2E, keys, int(slots),
                  int(tokens), fx.Stream(torch.cuda.current_stream(q.device).cuda_stream))
    return out
