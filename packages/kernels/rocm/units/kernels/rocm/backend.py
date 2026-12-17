"""A DS 1017 backend on AMD GPUs from five library kernels: everything the backends ``aiter`` and
``flydsl`` do alike, written once, with what they call differently passed in.

- ``gemm(q, s, weight, scale, packed)``: the dense MXFP8 GEMM, ``q`` e4m3 ``[M, K]`` and ``s`` its ue8m0
  bytes ``[M, K / 32]`` (``common.quant_fp8``), the weight's FP8 bytes ``[N, K]`` as the model lays them out
  for this backend with their 32 x 32 ue8m0 scales ``[N / 32, K / 32]`` and the bytes the model keeps
  beside them (``packed``: DeepGEMM's packed scales, or one row of scales per weight row where the
  weights are preshuffled, ``formats.dense_preshuffle``); bf16 ``[M, N]``.
- ``sparse_attn(q, source, idx, sink, scale)``: a prefill's attention over the keys it loaded
  (``compose``'s ``sparse_attn``), ``[tokens, heads, dim]``.
- ``hc_seam``: the delayed mHC seam with the arguments and returns of aiter's Triton
  ``mhc_fused_post_pre_delayed_rmsnorm`` (four copies of the stream).
- ``mxfp8(x)``: ``x`` bf16 ``[M, K]`` (M > 0) as e4m3 ``[M, K]`` and its e8m0 exponents per 32
  ``[M, K / 32]``, the format MoRI carries and the routed experts read.
- ``experts(x, weights, ids, w13, p13, w2, p2, limit, expert_mask, num_local_tokens, scales, expected)``:
  the routed experts' weighted sum, bf16 ``[rows, dim]``, on the stacks as the model lays them out for
  this backend; ``x`` bf16, or MXFP8 with ``scales``; ``expert_mask`` the slots of all ranks, 1 for this
  rank's; ``num_local_tokens`` how many rows of a fixed-size buffer hold tokens (on the device);
  ``expected`` about how many that may be, as the host knows it (a hint for the kernels' tiles).
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from kernels import ds1017_compose as compose
from kernels.rocm import attention, common, indexer
from kernels.rocm.common import BLOCK, rows_of

Gemm = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

PURE = ("fake_quant_fp8", "fake_quant_fp4", "linear", "grouped_linear", "index_score", "rms_norm", "top", "silu",
        "pool", "engram_gate", "hc_mixes", "hc_pre", "hc_post", "moe_gate", "cache_attn", "store_cache",
        "load_values", "load_keys", "quant_index_q", "engram_hash", "engram_fetch")
"""The definitions both backends run as ``common`` has them."""

STEP_ROWS = 256
STACKED_ROWS = 64
"""Up to how many rows ``attn_qkv`` stacks ``wq_a`` and ``wkv`` (a decode step's: one launch less)."""
"""From how many rows of a rank in a step ``MoriEP.moe`` runs the shared expert beside the exchange
(a prefill's); fewer (a decode step's) in line."""

MORI_GROUP = "rsinfer.mori"
"""The name the comm group's process group is registered under for mori's symmetric heap."""

INDEX_SCORES = 1 << 26
"""Scores ``index_topk`` holds at once: a prefill chunk's queries over a long row's latents are scored and
chosen in blocks of queries (``[queries, width]`` fp32 and the sort's copies, about 1.3 GiB), not all at
once (8192 queries over a 128K-token row's 32K latents took 6 GiB more)."""


class Backend:
    """The DS 1017 definitions on the given library kernels: an attribute of each definition's name
    (``ds.<name>@1``), except ``ds.moe@1`` and ``ds.ep_experts@1`` (``MoriEP``'s, which holds buffers)."""

    def __init__(self, gemm: Gemm, sparse_attn: Callable[..., torch.Tensor], hc_seam: Callable[..., Any],
                 mxfp8: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
                 experts: Callable[..., torch.Tensor]) -> None:
        self.gemm, self.sparse_attn, self.hc_seam, self.mxfp8, self.experts = gemm, sparse_attn, hc_seam, mxfp8, experts
        self.stacked_rows = False
        """``gemm`` reads two weights' rows stacked as one weight (theirs and their packed scales one after the
        other): a decode step's ``wq_a`` and ``wkv`` in one GEMM (``attn_qkv``)."""
        self._stacked: dict[tuple[Any, ...], tuple[tuple[int, ...], torch.Tensor, torch.Tensor]] = {}
        self.bmm_fp8: Callable[..., torch.Tensor] | None = None
        """A batched MXFP8 GEMM over (16, 16)-preshuffled weights with 32 x 32 block scales, its output
        quantized as ``quant_fp8`` in its epilogue (FlyDSL's ``run_bmm_a8w8_mxfp8_gfx950``): ``wo_a`` in FP8
        (``attn_out``)."""
        self._wo_a: dict[tuple[Any, ...], tuple[int, torch.Tensor, torch.Tensor]] = {}
        for name in PURE:
            setattr(self, name, getattr(common, name))
        self.pieces = compose.Pieces(rms_norm=common.rms_norm, rotate=common.rotate,
                                     fake_quant_fp8=common.fake_quant_fp8, fake_quant_fp4=common.fake_quant_fp4,
                                     index_score=common.index_score, top=common.top, pool=common.pool,
                                     linear_fp8=self.linear_fp8, silu=common.silu, rope=common.rope_fused)
        """The pieces above, for ``kernels.ds1017_compose``."""

    # ------------------------------------------------------------ the dense FP8 GEMM

    def linear_fp8(self, x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                   packed: torch.Tensor | None = None) -> torch.Tensor:
        """``x @ weight.T`` with ``x`` quantized to FP8 per 32 (``common.quant_fp8``, the reference's
        rounding) and the FP8 ``weight`` with its ue8m0 32 x 32 block scales and ``packed``, in ``x``'s
        dtype, on ``gemm``."""
        rows = rows_of(x)
        n = weight.shape[0]
        if rows.shape[0] == 0:
            return x.new_empty((*x.shape[:-1], n))
        q, s = common.quant_fp8(rows)
        if packed is None:
            raise ValueError("the dense FP8 GEMM takes the weight's packed scales too")
        return self.gemm(q, s, weight, scale, packed).view(*x.shape[:-1], n).to(x.dtype)

    def attn_qkv(self, x: torch.Tensor, wq_a: torch.Tensor, sq_a: torch.Tensor, pq_a: torch.Tensor,
                 wkv: torch.Tensor, skv: torch.Tensor, pkv: torch.Tensor, q_norm: torch.Tensor, eps: float,
                 wq_b: torch.Tensor, sq_b: torch.Tensor, pq_b: torch.Tensor, iwq_b: torch.Tensor | None,
                 isq_b: torch.Tensor | None, ipq_b: torch.Tensor | None, heads: int, head_dim: int
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """``compose.attn_qkv`` with ``x`` quantized once for ``wq_a`` and ``wkv``, and ``q_norm`` with the
        quantization of its output in one kernel, once for ``wq_b`` and the indexer's ``wq_b``."""
        rows = rows_of(x)
        if rows.shape[0] == 0 or rows.dtype != torch.bfloat16 or wq_a.shape[0] > 8192:
            return compose.attn_qkv(self.pieces, x, wq_a, sq_a, pq_a, wkv, skv, pkv, q_norm, eps, wq_b, sq_b, pq_b,
                                    iwq_b, isq_b, ipq_b, heads, head_dim)
        q8, s8 = common.quant_fp8(rows)
        if self.stacked_rows and rows.shape[0] <= STACKED_ROWS:
            w, p = self._stack(wq_a, pq_a, wkv, pkv)
            both = self.gemm(q8, s8, w, sq_a, p)  # the consumers read rows by their stride
            qr, kv = both[:, :wq_a.shape[0]], both[:, wq_a.shape[0]:]
        else:
            qr = self.gemm(q8, s8, wq_a, sq_a, pq_a)
            kv = self.gemm(q8, s8, wkv, skv, pkv)
        r8, rs8 = common.rms_quant(qr, q_norm, eps)
        q = self.gemm(r8, rs8, wq_b, sq_b, pq_b).unflatten(-1, (heads, head_dim))
        iq = (self.gemm(r8, rs8, iwq_b, isq_b, ipq_b)
              if iwq_b is not None and isq_b is not None and ipq_b is not None else None)
        return q, kv, iq

    def shared_expert(self, x: torch.Tensor, w13: torch.Tensor, s13: torch.Tensor, p13: torch.Tensor,
                      w2: torch.Tensor, s2: torch.Tensor, p2: torch.Tensor, limit: float) -> torch.Tensor:
        """``compose.shared_expert`` in four calls: ``x`` quantized once, ``w1`` and ``w3`` in one GEMM, the
        clamps, SwiGLU and ``w2``'s input quantization in one Triton kernel, the ``w2`` GEMM. The GEMM's
        columns are the two products the reference takes."""
        rows = rows_of(x)
        if rows.shape[0] == 0 or rows.dtype != torch.bfloat16 or w13.shape[0] % 64:
            return compose.shared_expert(self.pieces, x, w13, s13, p13, w2, s2, p2, limit)
        q, s = common.quant_fp8(rows)
        aq, as_ = common.swiglu_quant(self.gemm(q, s, w13, s13, p13), limit)
        return self.gemm(aq, as_, w2, s2, p2).view(*x.shape[:-1], w2.shape[0]).to(x.dtype)

    def _fp8_wo_a(self, wo_a: torch.Tensor, groups: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """``wo_a`` ``[groups * rank, K]`` bf16 as ``bmm_fp8`` reads it: e4m3 ``[groups, rank, K]`` in the
        (16, 16) preshuffle and the E8M0 codes of its 32 x 32 blocks ``[groups, rank / 32, K / 32]``; None if
        the weight is not MXFP8 at 32 x 32 blocks to the bit (a checkpoint's FP8 weight dequantized). Made
        once a load of the weight (its storage and version)."""
        key = (wo_a.data_ptr(), wo_a.shape, groups)
        hit = self._wo_a.get(key)
        if hit is None or hit[0] != wo_a._version:
            n, k = wo_a.shape
            with torch.inference_mode(False):
                blocks = wo_a.detach().float().view(n // 32, 32, k // 32, 32)
                amax = blocks.abs().amax(dim=(1, 3))
                e = torch.ceil(torch.log2(amax.clamp_min(2.0 ** -126) / 448.0)).clamp(-127, 127)
                scale = torch.exp2(e)[:, None, :, None]
                q = (blocks / scale).to(torch.float8_e4m3fn)
                if not torch.equal((q.float() * scale).to(wo_a.dtype), wo_a.detach().view(n // 32, 32, k // 32, 32)):
                    self._wo_a[key] = (wo_a._version, torch.empty(0), torch.empty(0))
                    return None
                q = q.view(n, k).view(n // 16, 16, k // 32, 2, 16).permute(0, 2, 3, 1, 4).reshape(n, k)
                codes = (e + 127).to(torch.uint8).view(groups, n // groups // 32, k // 32)
                hit = self._wo_a[key] = (wo_a._version, q.view(groups, n // groups, k).contiguous(),
                                         codes.contiguous().view(torch.float8_e8m0fnu))
        return (hit[1], hit[2]) if hit[1].numel() else None

    def _stack(self, w1: torch.Tensor, p1: torch.Tensor, w2: torch.Tensor, p2: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor]:
        """``w1`` over ``w2`` and their packed scales so (``stacked_rows``), made once a load of the weights
        (their storage and version: a reload in place makes them again)."""
        parts = (w1, p1, w2, p2)
        key = tuple((t.data_ptr(), t.shape) for t in parts)
        vers = tuple(t._version for t in parts)
        hit = self._stacked.get(key)
        if hit is None or hit[0] != vers:
            with torch.inference_mode(False):
                w = torch.cat([w1.detach(), w2.detach()]).contiguous()
                p = torch.cat([p1.detach().reshape(-1), p2.detach().reshape(-1)]).contiguous()
            hit = self._stacked[key] = (vers, w, p)
        return hit[1], hit[2]

    def attn_out(self, o: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int, groups: int,
                 wo_a: torch.Tensor, wo_b: torch.Tensor, so_b: torch.Tensor, po_b: torch.Tensor) -> torch.Tensor:
        """``compose.attn_out`` with the inverse rotation and the FP8 rounding in one kernel
        (``common.unrope_quant``), and ``wo_b``'s quantization reading ``wo_a``'s per-group products where
        the einsum leaves them (``[tokens, groups, rank]`` in another order: no copy to flatten them). The
        same values."""
        t, _, d = o.shape
        if t == 0 or o.dtype != torch.bfloat16 or d < BLOCK or d & (d - 1) or o.shape[1] % groups:
            return compose.attn_out(self.pieces, common.grouped_linear, o, cos_sin, positions, rotary, groups, wo_a,
                                    wo_b, so_b, po_b)
        if self.bmm_fp8 is not None and wo_a.dtype == torch.bfloat16:
            fp8 = self._fp8_wo_a(wo_a, groups)
            if fp8 is not None:
                # wo_a's products in FP8 (the bf16 weight is MXFP8 to the bit), wo_b's input quantized in the
                # GEMM's epilogue
                wq, ws = fp8
                xq, xs = common.unrope_quant_fp8(o, cos_sin, positions, rotary)
                rank = wo_a.shape[0] // groups
                y = torch.empty((t, groups, rank), dtype=torch.float8_e4m3fn, device=o.device)
                ys = torch.empty((t, groups * rank // BLOCK), dtype=torch.uint8, device=o.device)
                self.bmm_fp8(xq.view(t, groups, -1), wq, xs.view(t, groups, -1).view(torch.float8_e8m0fnu), ws, y,
                             y_scale_out=ys.view(torch.float8_e8m0fnu))
                return self.gemm(y.view(t, -1), ys, wo_b, so_b, po_b).to(o.dtype)
        x = common.unrope_quant(o, cos_sin, positions, rotary)
        y = common.grouped_linear(x.view(t, groups, -1), wo_a.view(groups, wo_a.shape[0] // groups, -1))
        if y.stride(-1) != 1 or y.shape[-1] % BLOCK:
            y = y.contiguous()
        q, s = common.quant_fp8(y)
        return self.gemm(q, s, wo_b, so_b, po_b).to(o.dtype)

    def cache_attn_out(self, q: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int,
                       window: torch.Tensor, window_idx: torch.Tensor, latents: torch.Tensor | None,
                       latent_idx: torch.Tensor | None, sink: torch.Tensor, scale: float, groups: int,
                       wo_a: torch.Tensor, wo_b: torch.Tensor, so_b: torch.Tensor, po_b: torch.Tensor,
                       window_cnt: torch.Tensor | None = None, latent_cnt: torch.Tensor | None = None) -> torch.Tensor:
        """``compose.cache_attn_out`` with this backend's ``attn_out``."""
        if q.dtype == torch.bfloat16 and q.shape[-1] == attention.DIM and rotary:
            # the queries' rotation in the attention kernel (the same bits as rope_fused before it)
            o = attention.cache_attn(q if q.stride(-1) == 1 else q.contiguous(), window, window_idx, latents,
                                     latent_idx, sink.contiguous(), scale, (cos_sin, positions, rotary),
                                     (window_cnt, latent_cnt))
        else:
            o = common.cache_attn(common.rope_fused(q, cos_sin, positions, rotary), window, window_idx, latents,
                                  latent_idx, sink, scale)
        return self.attn_out(o, cos_sin, positions, rotary, groups, wo_a, wo_b, so_b, po_b)

    def sparse_attn_out(self, q: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int,
                        source: torch.Tensor, idx: torch.Tensor, sink: torch.Tensor, scale: float, groups: int,
                        wo_a: torch.Tensor, wo_b: torch.Tensor, so_b: torch.Tensor, po_b: torch.Tensor) -> torch.Tensor:
        """``compose.sparse_attn_out`` with this backend's ``sparse_attn`` and ``attn_out``."""
        o = self.sparse_attn(common.rope_fused(q, cos_sin, positions, rotary), source, idx, sink, scale)
        return self.attn_out(o, cos_sin, positions, rotary, groups, wo_a, wo_b, so_b, po_b)

    def engram(self, index: int, x: torch.Tensor, held: torch.Tensor | None, scales: torch.Tensor | None,
               ids: torch.Tensor | None, embed_weight: torch.Tensor, embed_scale: torch.Tensor,
               wkv_w: torch.Tensor, wkv_s: torch.Tensor, wkv_p: torch.Tensor,
               q_weight: torch.Tensor, k_weight: torch.Tensor, eps: float, inplace: bool = False) -> torch.Tensor:
        return compose.engram(self.pieces, common.engram_gate, index, x, held, scales, ids, embed_weight, embed_scale,
                              wkv_w, wkv_s, wkv_p, q_weight, k_weight, eps)

    # ------------------------------------------------------------ the mHC seam

    def hc_step(self, x: torch.Tensor | None, residual: torch.Tensor, pre: torch.Tensor, post: torch.Tensor | None,
                comb: torch.Tensor | None, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
                norm_weight: torch.Tensor, norm_eps: float, iters: int, hc_eps: float, stage: Any = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``compose.hc_step`` in ``hc_seam`` (four copies of the stream; other counts: the torch calls). The
        reference's post mix is ``2 * sigmoid``: the seam's ``hc_post_mult_value``."""
        if residual.shape[1] != 4:
            return compose.hc_step(common.hc_post, common.hc_mixes, common.hc_pre, common.rms_norm, x, residual, pre,
                                   post, comb, fn, scale, base, norm_weight, norm_eps, iters, hc_eps)
        stream, new_post, new_comb, layer_input, new_pre = self.hc_seam(
            residual.contiguous(), fn.contiguous(), scale.contiguous(), base.contiguous(), norm_eps, hc_eps, hc_eps,
            2.0, iters, pre, x, post, comb, norm_weight=norm_weight, norm_eps=norm_eps)
        return layer_input, stream, new_pre, new_post.squeeze(-1), new_comb

    # ------------------------------------------------------------ the rest, as compose has them

    def moe_experts(self, x: torch.Tensor, weights: torch.Tensor, indices: torch.Tensor, w13: torch.Tensor,
                    p13: torch.Tensor, w2: torch.Tensor, p2: torch.Tensor, limit: float) -> torch.Tensor:
        """On one rank: slot ``i`` holds expert ``i``. Its shapes do not follow the values: a graph records it."""
        if x.shape[0] == 0:
            return x.new_zeros(x.shape, dtype=torch.float32)
        return self.experts(x, weights, indices, w13, p13, w2, p2, limit, expected=x.shape[0]).float()

    def rope(self, x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, rotary: int,
             inverse: bool = False) -> torch.Tensor:
        return compose.rope(self.pieces, x, cos_sin, positions, rotary, inverse)

    def transform(self, x: torch.Tensor, norm: torch.Tensor | None, eps: float, cos_sin: torch.Tensor | None,
                  positions: torch.Tensor | None, rotary: int, fmt: str, out: torch.Tensor | None = None
                  ) -> torch.Tensor:
        return compose.transform(self.pieces, x, norm, eps, cos_sin, positions, rotary, fmt, out)

    def index_topk(self, q_data: torch.Tensor, q_scales: torch.Tensor, weights: torch.Tensor, k_data: torch.Tensor,
                   k_scales: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor, longest: int, topk: int, mode: str,
                   candidates: torch.Tensor | None, topk_blocks: int, block: int,
                   cache: dict[Any, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Every query over as many keys from its row's first as the longest row of the step has
        (``-inf`` past its own; one read of that count back to the host), scored in a Triton kernel
        (``indexer``); the choice ``compose``'s. The reference scores each row over its own latents: what
        it gives a query is the same (the rest of the width is never chosen), so the result is too."""
        width = min(longest, int((ke - ks).max().item())) if ks.numel() else 0
        n = q_data.shape[0]
        blocks = max(1, -(-n * width // INDEX_SCORES))
        step = max(1, -(-n // blocks))  # even blocks: one of under 64 queries would score in another kernel
        bests: list[torch.Tensor] = []
        chosens: list[torch.Tensor] = []
        for a in range(0, max(n, 1), step):  # queries are independent: blocks of them choose as all at once
            b = min(n, a + step)
            score = indexer.scores_rows(q_data[a:b], q_scales[a:b], weights[a:b], k_data, k_scales, ks[a:b], ke[a:b],
                                        width)
            best, chosen = compose.choose(self.pieces, score, (ke[a:b] - ks[a:b])[:, None].long(), topk, mode,
                                          None if candidates is None else candidates[a:b], topk_blocks, block)
            bests.append(torch.where(best >= 0, best + ks[a:b, None].long(), compose.NONE))
            if chosen is not None:
                chosens.append(chosen)
        best = bests[0] if len(bests) == 1 else torch.cat(bests)
        return best, (None if not chosens else chosens[0] if len(chosens) == 1 else torch.cat(chosens))

    def index_topk_paged(self, q_data: torch.Tensor, q_scales: torch.Tensor, weights: torch.Tensor,
                         cache: torch.Tensor, entries: int, block_table: torch.Tensor, lens: torch.Tensor, width: int,
                         topk: int, mode: str, candidates: torch.Tensor | None, topk_blocks: int, block: int,
                         step_cache: dict[Any, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The scores in a Triton kernel over the cache's pages (``indexer``), the choice ``compose``'s."""
        score = indexer.scores_paged(q_data, q_scales, weights, cache, entries, block_table, lens, width)
        return compose.choose_paged(self.pieces, score, entries, block_table, lens, topk, mode, candidates,
                                    topk_blocks, block)

    def compress(self, score: torch.Tensor, kv: torch.Tensor, state: torch.Tensor, seq_slot: torch.Tensor,
                 cu_q: torch.Tensor, cu_k: torch.Tensor, cu_c: torch.Tensor, c_seq: torch.Tensor, ratio: int
                 ) -> torch.Tensor:
        return compose.compress(self.pieces, score, kv, state, seq_slot, cu_q, cu_k, cu_c, c_seq, ratio)

    def compress_decode(self, score: torch.Tensor, kv: torch.Tensor, state: torch.Tensor, slot: torch.Tensor,
                        context_lens: torch.Tensor, ratio: int) -> torch.Tensor:
        return compose.compress_decode(self.pieces, score, kv, state, slot, context_lens, ratio)


class MoriEP:
    """The routed experts among ranks on MoRI's expert-parallel dispatch and combine, as SGLang's
    ``moriep`` dispatcher runs them on MI355X: each rank sends its tokens to the ranks that hold their
    experts and gets back their weighted sums, through mori's symmetric heap and in kernels alone, so a
    step records into a graph. One op for this unit's instance (its buffers in the heap), sized for
    ``max_tokens`` of a rank in a step: every rank of a step exchanges through it, whichever rank replays
    a decode graph and whichever runs a prefill eagerly. The routed experts and the quantizer are the
    backend's (``Backend.experts``, ``Backend.mxfp8``).

    The heap itself is set up once per process, over the comm group's process group (mori's
    ``shmem_torch_process_group_init``, collective): the name it is registered under says it was."""

    def __init__(self, max_tokens: int, backend: Backend) -> None:
        self.max_tokens, self.backend = max_tokens, backend
        self._op: Any = None
        self._key: tuple[int, ...] = ()
        self._mask: torch.Tensor | None = None
        self._stream: torch.cuda.Stream | None = None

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
            data_type=torch.float8_e4m3fn, rank=group.rank, world_size=group.size, hidden_dim=hidden,
            scale_dim=hidden // 32, scale_type_size=1, max_token_type_size=2,
            max_num_inp_token_per_rank=self.max_tokens, num_experts_per_rank=local, num_experts_per_token=topk,
            warp_num_per_block=16,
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
        (``None``: slot ``i`` holds expert ``i``). Tokens go to the ranks of their slots (dispatch), each
        rank runs its slots on what it got (``Backend.experts``, the received count on the device), and the
        weighted sums come back and are added up (combine, in bf16)."""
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
            xq, xs = self.backend.mxfp8(x.to(torch.bfloat16).contiguous())
        else:  # a rank with no tokens still takes part (a quantizer launches no grid of zero rows)
            xq = torch.empty((0, x.shape[1]), dtype=torch.float8_e4m3fn, device=x.device)
            xs = torch.empty((0, x.shape[1] // 32), dtype=torch.float8_e8m0fnu, device=x.device)
        rx, rw, rs, rids, count = op.dispatch(xq, weights.float().contiguous(), xs, at)
        out = self.backend.experts(rx, rw, rids, w13, p13, w2, p2, limit, self._mask, count, rs,
                                   x.shape[0] * group.size)
        return op.combine(out, None, at)[0][:x.shape[0]]

    def moe(self, group: Any, x: torch.Tensor, gate_weight: torch.Tensor, gate_bias: torch.Tensor,
            gate_bf16: torch.Tensor, w13: torch.Tensor, p13: torch.Tensor, w2: torch.Tensor, p2: torch.Tensor,
            sw13: torch.Tensor, ss13: torch.Tensor, sp13: torch.Tensor, sw2: torch.Tensor, ss2: torch.Tensor,
            sp2: torch.Tensor, topk: int, route_scale: float, limit: float, to_physical: torch.Tensor | None = None,
            copies: torch.Tensor | None = None, taken: torch.Tensor | None = None,
            valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """``ds.moe@1`` (``compose.moe``): among ranks with ``ep_experts``. Reads nothing back from the
        device, one rank or several: a graph records it."""
        b = self.backend
        if group.size == 1 and x.dtype == torch.bfloat16 and x.is_cuda and x.shape[0]:
            # the gate on its bf16 weight (the checkpoint's; the fp32 one its exact copy: the same products)
            # compose.moe's: the routed sum (bf16 out of the experts) and the shared expert's added in fp32 and
            # rounded once, in one kernel (four in compose's)
            if w13.shape[0] == gate_weight.shape[0] + 1:
                # the shared expert fused (dsv4.shared_fused): the stacks' last slot, every token's last choice
                weights, indices = common.moe_gate(x, gate_bf16, gate_bias, topk, route_scale,
                                                   shared_slot=gate_weight.shape[0], index_dtype=torch.int32)
                return b.experts(x, weights, indices, w13, p13, w2, p2, limit, expected=x.shape[0])
            weights, indices = common.moe_gate(x, gate_bf16, gate_bias, topk, route_scale, index_dtype=torch.int32)
            routed = b.experts(x, weights, indices, w13, p13, w2, p2, limit, expected=x.shape[0])
            return common.add_round(routed, b.shared_expert(x, sw13, ss13, sp13, sw2, ss2, sp2, limit))
        if group.size == 1 or x.dtype != torch.bfloat16:
            return compose.moe(common.moe_gate, b.moe_experts, self.ep_experts, b.shared_expert, group, x,
                               gate_weight, gate_bias, (w13, p13, w2, p2), (sw13, ss13, sp13, sw2, ss2, sp2), topk,
                               route_scale, limit, to_physical, copies, taken)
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
            shared = b.shared_expert(x, sw13, ss13, sp13, sw2, ss2, sp2, limit)
        weights, indices = common.moe_gate(x, gate_weight, gate_bias, topk, route_scale)
        where = compose.slots(to_physical, copies, indices) if to_physical is not None and copies is not None else None
        routed = self._exchange(group, x, weights, indices, w13, p13, w2, p2, limit, where, taken)
        if beside:
            main.wait_stream(side)
        return routed + shared

    def _side(self, device: torch.device) -> torch.cuda.Stream:
        """The shared expert's stream on ``device``: every use first waits for the main stream, so what
        it allocates is never reused under a kernel still queued there."""
        if self._stream is None or self._stream.device != device:
            self._stream = torch.cuda.Stream(device)
        return self._stream
