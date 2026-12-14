"""Standalone verification test for ``kernels-flydsl``: CPU-only, so it checks what the unit is without an
AMD GPU (it registers nothing) and that it solves every DS 1017 definition. The kernels themselves are
checked on an MI355X (DESIGN.md, "Verification")."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


class _Ctx:
    """What ``Unit.__init__`` reads of its context: a platform with no GPU."""

    def __init__(self) -> None:
        self.platform = SimpleNamespace(devices=lambda: [SimpleNamespace(capabilities=frozenset({"cpu"}))])
        self.registered: list[Any] = []

    def register(self, *args: Any, **kwargs: Any) -> None:
        self.registered.append(args)

    def effect(self, *args: Any, **kwargs: Any) -> None:
        self.registered.append(args)


def test_kernels_flydsl_registers_nothing_without_an_amd_gpu() -> None:
    from kernels.flydsl.unit import Unit

    ctx = _Ctx()
    Unit(ctx, {"sched.token_budget": 2048, "batch.max_rows": 8})
    assert ctx.registered == []


def test_kernels_flydsl_solves_every_ds1017_definition() -> None:
    from kernels.ds1017.unit import DEFINITIONS
    from kernels.flydsl.unit import EP, FLYDSL, HOST_DEPENDENT, SOLUTIONS, TRITON

    assert set(SOLUTIONS) == {d[0] for d in DEFINITIONS}
    assert len(SOLUTIONS) == len(set(SOLUTIONS))
    assert (FLYDSL | TRITON | HOST_DEPENDENT | {d for d, _ in EP}) <= set(SOLUTIONS)
    assert not FLYDSL & TRITON
