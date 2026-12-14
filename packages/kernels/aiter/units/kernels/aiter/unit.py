"""``kernels.aiter``: the DS 1017 definitions (``kernels.ds1017``) on AMD GPUs under ROCm (MI355X,
gfx950), the backend ``aiter``: AMD's kernel library aiter (its CK, assembly, Triton and FlyDSL
kernels), called the way SGLang calls it on ROCm, and batched torch calls where no aiter kernel has
been brought over yet (``ops``; doc/rsi/2026-11-25-rocm-port.md). It needs a ROCm build of torch, a
GPU and the ``aiter`` package; without any of them the unit registers nothing.

Every definition the layers call is solved here: a backend named in the config runs its own kernels
only, and the start fails on a definition it left out (stage2-contract.md §5.5.3)."""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from core.contracts.kernels import Implementation, Solution

BACKEND = "aiter"

SOLUTIONS = ("ds.fake_quant_fp8@1", "ds.fake_quant_fp4@1", "ds.linear_fp8@1", "ds.linear@1", "ds.grouped_linear@1",
             "ds.index_score@1", "ds.rms_norm@1", "ds.rope@1", "ds.sparse_attn@1", "ds.cache_attn@1",
             "ds.transform@1", "ds.store_cache@1", "ds.load_values@1", "ds.load_keys@1", "ds.quant_index_q@1",
             "ds.index_topk@1", "ds.index_topk_paged@1", "ds.compress@1", "ds.compress_decode@1", "ds.hc_mixes@1",
             "ds.hc_pre@1", "ds.hc_post@1", "ds.moe_gate@1", "ds.moe_experts@1", "ds.top@1", "ds.silu@1", "ds.pool@1",
             "ds.engram_gate@1", "ds.shared_expert@1", "ds.engram_hash@1", "ds.hc_step@1", "ds.moe@1",
             "ds.ep_experts@1", "ds.engram_fetch@1", "ds.attn_qkv@1", "ds.cache_attn_out@1", "ds.sparse_attn_out@1",
             "ds.engram@1")
"""Every definition of ``kernels.ds1017``; the function in ``ops`` has the definition's name."""

AITER = frozenset({"ds.linear_fp8@1", "ds.moe_experts@1", "ds.ep_experts@1", "ds.moe@1", "ds.hc_step@1",
                   "ds.cache_attn@1", "ds.cache_attn_out@1", "ds.sparse_attn@1", "ds.sparse_attn_out@1"})
"""The definitions whose own work runs on an aiter kernel (the compositions that call them gain too)."""
TRITON = frozenset({"ds.index_topk_paged@1", "ds.index_topk@1", "ds.store_cache@1", "ds.quant_index_q@1",
                    "ds.load_values@1"})
"""The definitions whose own work runs on a Triton kernel of this unit."""

HOST_DEPENDENT = frozenset({"ds.index_topk@1", "ds.compress@1", "ds.load_values@1", "ds.load_keys@1",
                            "ds.engram_fetch@1"})
"""What reads the host or has shapes the values decide, as the references of ``kernels.ds1017``: not
capturable. The routed experts are not among them here: aiter's MoE and MoRI's exchange read nothing
back from the device, on one rank or several."""

EP = (("ds.ep_experts@1", "ep_experts"), ("ds.moe@1", "moe"))
"""The definitions ``kernels.rocm.backend.MoriEP`` solves, with this instance's buffers in mori's symmetric heap."""


FORCE_REDUCE = "AITER_FLYDSL_FORCE_REDUCE"
BYPASS_TUNED = "AITER_BYPASS_TUNE_CONFIG"


def environment(name: str, value: str) -> Callable[[], None]:
    """Set an environment variable of this process; the undo puts back what was there."""
    before = os.environ.get(name)
    os.environ[name] = value

    def undo() -> None:
        if before is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = before

    return undo


def deterministic_moe() -> Callable[[], None]:
    """``FORCE_REDUCE`` and ``BYPASS_TUNED`` set, and aiter's cache of the kernels it picked per shape
    emptied: in a process that already ran its MoE (this unit reloaded) the cached picks would stay.
    The undo puts both back and empties the cache again."""
    from aiter.fused_moe import get_2stage_cfgs  # pyright: ignore[reportMissingImports]

    undos = [environment(FORCE_REDUCE, "1"), environment(BYPASS_TUNED, "1")]
    get_2stage_cfgs.cache_clear()

    def undo() -> None:
        for each in reversed(undos):
            each()
        get_2stage_cfgs.cache_clear()

    return undo


def library(name: str) -> str:
    try:
        return f"{name}=={version(name)}"
    except PackageNotFoundError:
        return name


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        devices = ctx.platform.devices()
        if not devices or "cuda" not in devices[0].capabilities or importlib.util.find_spec("aiter") is None:
            return
        import torch

        if not torch.version.hip:
            return
        from kernels.aiter import moe_reduce, ops
        from kernels.rocm.backend import MoriEP

        # aiter's MXFP4 MoE adds its experts' outputs up with atomics by default, so two runs of a step
        # differ in the last bits (and a recorded graph replays other values than the eager step it was
        # recorded from). Its FlyDSL second stage writes each choice's output and adds them in order
        # with the first set: the same bits every time, at about 8% of the call's time. Its tuned
        # tables pick other second-stage kernels for DeepSeek-V4.1's shapes from 512 rows on (the
        # expert-parallel buffer has thousands), which decide atomics by name and do not hear the first:
        # the second keeps to the kernels that do (about a third slower there; doc/rsi/2026-11-25-rocm-port.md).
        ctx.effect(deterministic_moe, label="deterministic MoE kernels")
        aiter, triton = library("amd-aiter"), library("triton")
        moe = ops.AiterMoE()
        backend = ops.backend(moe)
        # A rank's tokens in a step at most: what the expert-parallel buffers hold.
        mori_ep = MoriEP(config["sched.token_budget"] + config["batch.max_rows"], backend)
        ctx.effect(lambda: mori_ep.close, label="expert-parallel buffers")
        # aiter's deterministic MoE ends in a reduction over the whole receive buffer; the received
        # count bounds it (kernels/aiter/moe_reduce.py).
        ctx.effect(lambda: moe_reduce.hook(moe.counted), label="count-bounded MoE reduction")
        bound = dict(EP)
        for definition in SOLUTIONS:
            solution = f"{BACKEND}.{definition}"
            name = bound.get(definition, definition.split(".", 1)[1].split("@")[0])
            fn = getattr(mori_ep, name) if definition in bound else getattr(backend, name)
            owner = f"kernels.rocm.backend:{'MoriEP' if definition in bound else 'Backend'}.{name} ({ops.__name__})"
            used = aiter if definition in AITER else triton if definition in TRITON else "torch"
            ctx.register("kernels.catalog@1", Implementation(
                Solution(solution, definition, owner, library=used, capturable=definition not in HOST_DEPENDENT,
                         requires=["cuda"]), fn),
                label=f"solution {solution}")
