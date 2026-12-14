"""The last step of a deterministic MoE on the expert-parallel receive buffer: the sum of each token's
``topk`` per-slot outputs, over the rows that hold tokens only.

Under MoRI the receive buffer is sized for the most any step can send a rank ((``sched.token_budget``
+ ``batch.max_rows``) x ranks = 8224 rows), while a decode step fills a few dozen of them; a reduction
that reads every row was the largest kernel of a decode step (RSInfer doc/rsi/2026-11-25-rocm-port.md
§7). ``reduce_rows`` does the same sums in the same order as aiter's FlyDSL ``moe_reduction`` (fp32,
slot 0 first, a slot whose expert is not this rank's adds 0, rounded once to the output dtype) and
stops at the received count, which only the device knows.
"""
# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportCallIssue=false, reportArgumentType=false
# pyright: reportGeneralTypeIssues=false, reportUntypedFunctionDecorator=false, reportAttributeAccessIssue=false
# pyright: reportIndexIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 1024


@triton.jit
def _reduce_kernel(x_ptr, y_ptr, mask_ptr, ids_ptr, count_ptr, model_dim, stride_xt, stride_xk, stride_y,
                   TOPK: tl.constexpr, USE_MASK: tl.constexpr, BLOCK: tl.constexpr):
    """Grid (programs, column blocks): program ``p`` sums the rows ``p``, ``p + programs``, ... below
    the received count."""
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inside = cols < model_dim
    count = tl.load(count_ptr)
    for t in range(tl.program_id(0), count, tl.num_programs(0)):
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for k in tl.static_range(TOPK):
            v = tl.load(x_ptr + t * stride_xt + k * stride_xk + cols, mask=inside, other=0.0).to(tl.float32)
            if USE_MASK:
                expert = tl.load(ids_ptr + t * TOPK + k)
                held = (expert >= 0) & (tl.load(mask_ptr + tl.maximum(expert, 0)) != 0)
                v = tl.where(held, v, 0.0)
            acc = acc + v
        tl.store(y_ptr + t * stride_y + cols, acc.to(y_ptr.dtype.element_ty), mask=inside)


PROGRAMS = 256
"""Row programs: one per CU (MI355X), enough for a prefill's thousands of rows to stream."""


def reduce_rows(target: torch.Tensor, out: torch.Tensor, token_num: int, topk: int, model_dim: int,
                expert_mask: torch.Tensor | None, topk_ids: torch.Tensor | None, count: torch.Tensor) -> None:
    """``out[t] = sum_k target[t, k]`` for the rows ``t < count[0]`` (``target`` ``[token_num, topk,
    model_dim]`` in any view), masked as aiter masks them."""
    x = target.view(token_num, topk, model_dim)
    use_mask = expert_mask is not None and topk_ids is not None
    mask = expert_mask.to(torch.int32) if use_mask else count  # pyright: ignore[reportOptionalMemberAccess]
    ids = topk_ids.to(torch.int32).contiguous() if use_mask else count  # pyright: ignore[reportOptionalMemberAccess]
    _reduce_kernel[(min(token_num, PROGRAMS), triton.cdiv(model_dim, BLOCK))](
        x, out, mask, ids, count, model_dim, x.stride(0), x.stride(1), out.stride(0),
        TOPK=topk, USE_MASK=use_mask, BLOCK=BLOCK, num_warps=4)


class Counted:
    """The received count of the MoE call in flight (the exchange sets it around the call), for a
    reduction hooked into a library that does not take it as an argument."""

    def __init__(self) -> None:
        self.count: torch.Tensor | None = None
