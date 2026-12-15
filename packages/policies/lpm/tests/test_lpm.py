"""Standalone verification tests for ``policy-lpm`` (``policies.lpm``)."""

from __future__ import annotations

from typing import Any

from core.contracts.policy import ORDER, Candidate
from policies.lpm.unit import Lpm, Unit


class _FakeCtx:
    def __init__(self) -> None:
        self.provided: dict[str, Any] = {}

    def provide(self, service: str, obj: Any) -> None:
        self.provided[service] = obj


def waiting(request: int, arrival: int, matched: int) -> Candidate:
    return Candidate(request=request, arrival=arrival, prompt=4096, planned=matched, output=0, max_tokens=16)


def test_lpm_tries_the_longest_cached_prefix_first_and_ties_by_arrival() -> None:
    cands = [waiting(1, 10, 0), waiting(2, 20, 2048), waiting(3, 30, 0), waiting(4, 40, 4000), waiting(5, 50, 2048)]
    assert Lpm().order(cands) == [4, 2, 5, 1, 3]
    assert Lpm().order([]) == []


def test_lpm_unit_provides_order_service() -> None:
    ctx = _FakeCtx()
    Unit(ctx, {})
    assert ctx.provided[ORDER].order([waiting(1, 1, 0), waiting(2, 2, 64)]) == [2, 1]
