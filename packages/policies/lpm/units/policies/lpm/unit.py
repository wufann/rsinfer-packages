"""``policy.order@1``: longest prefix match first.

SGLang's ``schedule_policy = "lpm"`` (``CacheAwarePolicy.LPM``): waiting requests are tried by how
much of their prompt the prefix cache holds, most first; of equal matches, the one that came first.
A waiting request's ``planned`` is that match, in the domain it would be admitted to (``core.sched``
routes it to the domain whose cache holds most of it). A request that shares a prefix with a running
one starts after the shared part: it takes less of the step's token budget, and in multi-turn agent
traffic the next turn of a running conversation is served before a cold one. As SGLang's, it does
not age: under a steady stream of hits a cold request waits (``policy-fcfs`` never lets one overtake).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from core.contracts.policy import ORDER, Candidate


class Lpm:
    def order(self, waiting: Sequence[Candidate]) -> list[int]:
        return [c.request for c in sorted(waiting, key=lambda c: (-c.planned, c.arrival))]


class Unit:
    def __init__(self, ctx: Any, config: Any) -> None:
        ctx.provide(ORDER, Lpm())
