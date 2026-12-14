"""aiter's deterministic MoE (``AITER_FLYDSL_FORCE_REDUCE``) ends in a FlyDSL ``moe_reduction`` that reads
every row of the buffer it is given. Under MoRI that buffer is the receive buffer, sized for the most
any step can send a rank, while a decode step fills a few dozen of its rows: 104 us a layer, the
largest kernel of a decode step (RSInfer doc/rsi/2026-11-25-rocm-port.md §7).

``hook`` replaces aiter's ``aiter.ops.flydsl.moe_kernels._run_moe_reduction`` while ``kernels.aiter`` is
loaded (a revocable effect) with ``kernels.rocm.reduce.reduce_rows``, which stops at the received
count, for the calls the exchange makes with a count set; every other call goes to aiter's own.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from kernels.rocm.reduce import Counted, reduce_rows


def hook(counted: Counted) -> Callable[[], None]:
    """Route aiter's reduction through ``reduce_rows`` while ``counted.count`` is set; the undo puts
    aiter's function back."""
    from aiter.ops.flydsl import moe_kernels  # pyright: ignore[reportMissingImports]

    original: Callable[..., Any] = moe_kernels._run_moe_reduction  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType, reportUnknownVariableType]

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
