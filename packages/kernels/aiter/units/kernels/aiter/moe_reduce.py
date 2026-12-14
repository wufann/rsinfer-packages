"""The last step of aiter's deterministic MoE (``AITER_FLYDSL_FORCE_REDUCE``) for the expert-parallel
buffers: the sum of each token's ``topk`` per-slot outputs, over the rows that hold tokens only.

aiter's FlyDSL ``moe_reduction`` reads every row of the buffer it is given. Under MoRI that buffer is
the receive buffer, sized for the most any step can send a rank ((``sched.token_budget`` +
``batch.max_rows``) x ranks = 8224 rows), while a decode step fills a few dozen of them: 104 us a
layer, the largest kernel of a decode step (doc/rsi/2026-11-25-rocm-port.md §7). This kernel does
the same sums in the same order (fp32, slot 0 first, a slot whose expert is not this rank's adds 0,
rounded once to the output dtype) and stops at the received count, which only the device knows.

It replaces aiter's ``aiter.ops.flydsl.moe_kernels._run_moe_reduction`` while ``kernels.aiter`` is
loaded (``hook``, a revocable effect), for the calls ``MoriEP`` makes with a count; every other call
goes to aiter's own.
"""
# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportAttributeAccessIssue=false
# pyright: reportIndexIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportArgumentType=false

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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
    """The received count of the call in flight (``MoriEP`` sets it around its ``fused_moe``)."""

    def __init__(self) -> None:
        self.count: torch.Tensor | None = None


def hook(counted: Counted) -> Callable[[], None]:
    """Route aiter's reduction through ``reduce_rows`` while ``counted.count`` is set; the undo puts
    aiter's function back."""
    from aiter.ops.flydsl import moe_kernels

    original: Callable[..., Any] = moe_kernels._run_moe_reduction  # pyright: ignore[reportPrivateUsage]

    def run(target: torch.Tensor, out: torch.Tensor, token_num: int, topk: int, model_dim: int,
            expert_mask: torch.Tensor | None = None, topk_ids: torch.Tensor | None = None, stream: Any = None,
            is_fp8: bool = False, topk_weights: torch.Tensor | None = None, *args: Any, **kwargs: Any) -> None:
        count = counted.count
        if count is None or is_fp8 or topk_weights is not None or stream is not None or args \
                or out.dtype not in (torch.bfloat16, torch.float16):
            return original(target, out, token_num, topk, model_dim, expert_mask, topk_ids, stream, is_fp8,
                            topk_weights, *args, **kwargs)
        reduce_rows(target, out, token_num, topk, model_dim, expert_mask, topk_ids, count)

    moe_kernels._run_moe_reduction = run  # pyright: ignore[reportPrivateUsage]

    def undo() -> None:
        moe_kernels._run_moe_reduction = original  # pyright: ignore[reportPrivateUsage]

    return undo
