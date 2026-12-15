"""A prefill's sparse attention (``ds.sparse_attn``) in a FlyDSL kernel for gfx950: each query token's 64
heads over the latent rows its list names (``source[idx]``, one row the key and the value; ``-1`` none),
with each head's sink in the denominator. ``compose``'s ``sparse_attn``, which ``sparse_attn_torch``
computes in batched torch calls.

One workgroup a token, four waves of 16 heads, 512 values a row:

- the token's list into LDS, the listed keys only and in their order (a stream compaction over the
  workgroup), so the blocks hold keys and a row with few listed keys runs few blocks;
- the keys in blocks of 32 rows gathered by global-to-LDS DMA, a key row (1 KiB) per wave instruction,
  into a ring of two slots: the next block's rows land while this one is computed;
- the scores transposed, ``S^T = K Q^T``, on 16x16x32 bf16 MFMAs, the query's rows of the wave held in
  registers; an online softmax that starts from the sink (its maximum the sink's, its sum 1);
- ``O^T = V^T P^T``: the probabilities rounded to bf16 are the B operand as the scores' accumulators hold
  them, and the A operand the key rows read transposed (``ds_read_b64_tr_b16``), in the order of the
  scores' rows: the block's keys go to the LDS rows ``krow`` so that the two agree.

Against ``sparse_attn_torch``: 2e-3 of the output (the probabilities rounded to bf16 against a running
maximum, the sums in another order); aiter's ``mla_sparse_prefill`` 3e-3. A token with no listed key
gives 0, as the reference."""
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
from flydsl.expr.typing import T

from kernels.rocm.common import sparse_attn_torch

HEADS, D, BN, WAVES = 64, 512, 32, 4
"""Query heads, values a row, keys a block, waves (of 16 heads each) a workgroup."""
KSTRIDE = D + 16
"""Elements an LDS key row takes: 32 bytes past the row, so that the 16 rows a fragment reads spread over
the banks."""
SLOT = BN * KSTRIDE
LOG2E = 1.4426950408889634


def krow(group: int, j: int) -> int:
    """The LDS row of the key at position 8 ``group`` + ``j`` of a block: the scores' accumulators of lane
    group ``g`` hold rows 4 g .. 4 g + 3 and 16 + 4 g .. 16 + 4 g + 3, which become positions 8 g .. 8 g + 7
    of the probabilities' operand."""
    return 4 * group + j if j < 4 else 16 + 4 * group + (j - 4)


@functools.cache
def launcher(maxk: int) -> Any:
    """The kernel for lists of at most ``maxk`` keys (a multiple of 1024)."""
    ept = maxk // (WAVES * 64)  # list entries a thread compacts

    @fx.struct
    class Shared:
        k: fx.Array[fx.BFloat16, 2 * SLOT, 16]
        ids: fx.Array[fx.Int32, maxk + BN, 16]
        counts: fx.Array[fx.Int32, WAVES, 16]

    def mfma(a: Any, b: Any, acc: Any) -> Any:
        return rocdl.mfma_f32_16x16x32_bf16(T.f32x4, [a, b, acc, 0, 0, 0])

    def wait_dma() -> None:
        # the DMA is inline assembly the compiler does not count: wait for this wave's
        llvm.InlineAsmOp(None, [], "s_waitcnt vmcnt(0)", "", has_side_effects=True)

    @flyc.kernel(known_block_size=[WAVES * 64, 1, 1])
    def sparse_mla_kernel(O: fx.Pointer, Q: fx.Pointer, S: fx.Pointer, I: fx.Pointer, SINK: fx.Pointer,  # noqa: E741
                          scale_log2: fx.Float32, keys: fx.Int32, n_src: fx.Int32):
        t = fx.Index(fx.block_idx.x)
        tid = fx.Index(fx.thread_idx.x)
        wid = tid // 64
        lane = tid % 64
        ln = lane % 16
        lg = lane // 16
        head = wid * 16 + ln
        tok_bytes = HEADS * D * 2
        q_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(Q)) + fx.Int64(t) * tok_bytes, num_records_bytes=tok_bytes)
        o_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(O)) + fx.Int64(t) * tok_bytes, num_records_bytes=tok_bytes)
        # past the source (the row a key that is none reads) the DMA reads zeros
        s_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(S)), num_records_bytes=fx.Int64(n_src) * (D * 2))
        i_rsrc = buffer_ops.create_buffer_resource_from_addr(
            fx.Int64(fx.ptrtoint(I)) + fx.Int64(t) * fx.Int64(keys) * 4, num_records_bytes=fx.Int64(keys) * 4)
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

        # this wave's 16 heads of the query, the scores' B operand: lane (n, g) holds values 32 s + 8 g .. + 7
        q_frag = [buffer_ops.buffer_load(q_rsrc, fx.Int32(head * D + 32 * s + 8 * lg), vec_width=8, dtype=T.bf16)
                  for s in range_constexpr(D // 32)]
        sink = fx.Float32(buffer_ops.buffer_load(sink_rsrc, fx.Int32(head), vec_width=1, dtype=T.f32))
        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

        # the listed keys into LDS in their order: each thread's run of ept entries, its count, a scan of
        # the counts over the wave (shuffles) and over the waves (LDS); -1 to the end of the last block
        at0 = fx.Int32(tid * ept)
        got: list[Any] = []
        for h in range_constexpr(ept // 4):
            v = fx.Vector(buffer_ops.buffer_load(i_rsrc, at0 + 4 * h, vec_width=4, dtype=T.i32))
            got += [v[j] for j in range(4)]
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
        if fx.Index(0) < blocks:
            dma_block(fx.Index(0), fx.Index(0))
        wait_dma()
        gpu.barrier()

        # the online softmax from the sink: its maximum the sink's (log2 units), its sum exp(0) = 1
        init = [sink * LOG2E, fx.Float32(1.0)] + [zero4] * (D // 16)
        res = init
        for b, carry in range(fx.Index(0), blocks, fx.Index(1), init=init):
            m_old = fx.Float32(carry[0])
            l_old = fx.Float32(carry[1])
            acc = [carry[2 + i] for i in range_constexpr(D // 16)]
            cur = b % 2
            # the next block into the other slot, which the barrier closing the step before freed
            if b + 1 < blocks:
                dma_block(b + 1, 1 - cur)
            ids = ids8(b * BN + lg * 8)
            base = cur * SLOT
            s_acc = [zero4, zero4]
            for s in range_constexpr(D // 32):
                for kt in range_constexpr(2):
                    a = fx.ptr_load(kp + fx.Int64(base + (16 * kt + ln) * KSTRIDE + 32 * s + 8 * lg), result_type=v8)
                    s_acc[kt] = mfma(a, q_frag[s], s_acc[kt])
            # lane (n, g): rows 16 kt + 4 g + i of the block, head n; the block's tail past the list is none
            xs = []
            for kt in range_constexpr(2):
                for i in range_constexpr(4):
                    xs.append((fx.Int32(ids[4 * kt + i]) >= zero).select(
                        fx.Float32(fx.Vector(s_acc[kt])[i]) * scale_log2, fx.Float32(-math.inf)))
            top = xs[0]
            for x in xs[1:]:
                top = top.maximumf(x)
            for d in (16, 32):
                top = top.maximumf(top.shuffle_xor(fx.Int32(d), fx.Int32(64)))
            m_new = m_old.maximumf(top)
            alpha = (m_old - m_new).exp2()
            ps = [(x - m_new).exp2() for x in xs]
            psum = ps[0]
            for p in ps[1:]:
                psum = psum + p
            for d in (16, 32):
                psum = psum + psum.shuffle_xor(fx.Int32(d), fx.Int32(64))
            l_new = l_old * alpha + psum
            pb = fx.Vector.from_elements(ps, dtype=fx.Float32).to(fx.BFloat16)
            # V^T by transposed reads: in a lane group g, lane m addresses row krow(g, m // 4) (the upper four:
            # 16 rows on), columns 16 dt + 4 (m % 4); lane n gets the 4 rows' values of column 16 dt + n
            tr_base = k_i64 + fx.Int64((base + (4 * lg + ln // 4) * KSTRIDE + 4 * (ln % 4)) * 2)
            alpha4 = fx.Vector.filled(4, alpha, fx.Float32)
            new_acc = []
            for dt in range_constexpr(D // 16):
                lo = rocdl.ds_read_tr16_b64(T.vec(4, T.i16), create_llvm_ptr(
                    tr_base + fx.Int64(32 * dt), fx.AddressSpace.Shared)).result
                hi = rocdl.ds_read_tr16_b64(T.vec(4, T.i16), create_llvm_ptr(
                    tr_base + fx.Int64(32 * dt + 16 * KSTRIDE * 2), fx.AddressSpace.Shared)).result
                a = fx.Vector(lo).shuffle(fx.Vector(hi), list(range(8))).bitcast(fx.BFloat16)
                new_acc.append(mfma(a, pb, fx.Vector(acc[dt]) * alpha4))
            wait_dma()
            gpu.barrier()
            res = yield [m_new, l_new] + new_acc
        inv4 = fx.Vector.filled(4, fx.Float32(1.0) / fx.Float32(res[1]), fx.Float32)
        for dt in range_constexpr(D // 16):
            o = (fx.Vector(res[2 + dt]) * inv4).to(fx.BFloat16)
            buffer_ops.buffer_store(o, o_rsrc, fx.Int32(head * D + 16 * dt + 4 * lg))

    @flyc.jit
    def launch(O: fx.Pointer, Q: fx.Pointer, S: fx.Pointer, I: fx.Pointer, SINK: fx.Pointer,  # noqa: E741
               scale_log2: fx.Float32, keys: fx.Int32, n_src: fx.Int32, tokens: fx.Int32, stream: fx.Stream):
        sparse_mla_kernel(O, Q, S, I, SINK, scale_log2, keys, n_src).launch(
            grid=(fx.Int64(tokens), 1, 1), block=(WAVES * 64, 1, 1), stream=stream)

    return launch


def sparse_attn(q: torch.Tensor, source: torch.Tensor, idx: torch.Tensor, sink: torch.Tensor, scale: float
                ) -> torch.Tensor:
    """``q`` ``[tokens, 64, 512]`` bf16 over the keys ``source[idx]`` (``source`` ``[slots, 512]`` bf16, the
    one latent both key and value; ``idx`` ``[tokens, keys]``, -1 for none), the sink in the denominator:
    ``[tokens, 64, 512]``. Other shapes and dtypes: ``sparse_attn_torch``."""
    tokens, heads, dim = q.shape
    slots = source.shape[0]
    if (tokens == 0 or heads != HEADS or dim != D or q.dtype != torch.bfloat16 or source.dtype != torch.bfloat16
            or idx.shape[1] == 0 or slots * D * 2 >= 1 << 31):
        return sparse_attn_torch(q, source, idx, sink, scale)
    maxk = -(-int(idx.shape[1]) // 1024) * 1024
    out = torch.empty((tokens, heads, dim), dtype=torch.bfloat16, device=q.device)
    q = q.contiguous()
    rows = source.contiguous()
    ids = idx.to(torch.int32).contiguous()
    sinks = sink.float().contiguous()
    _run_compiled(launcher(maxk), ptr_arg(out, fx.BFloat16), ptr_arg(q, fx.BFloat16), ptr_arg(rows, fx.BFloat16),
                  ptr_arg(ids, fx.Int32), ptr_arg(sinks, fx.Float32), float(scale) * LOG2E, int(idx.shape[1]),
                  int(slots), int(tokens), fx.Stream(torch.cuda.current_stream(q.device).cuda_stream))
    return out
