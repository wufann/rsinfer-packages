"""A DS 1017 worker in a process of its own (``spawn``: the parent's ``sys.path`` comes along, so this module
is found by name), one rank of a tensor parallel group or alone, that records what each attention and MoE
sublayer took and gave (``Layers.attention``, ``Layers.moe``: after the ranks' sum). Given the inputs another
run recorded (``inject``), each sublayer takes those instead of its own: then a sublayer's output depends on
its arithmetic alone, not on how far the rounding of the ones before it carried (a tiny random model
amplifies it, through the indexer's and the gate's choices)."""

from __future__ import annotations

from typing import Any


def record(calls: list[tuple[Any, Any]], inject: list[Any] | None) -> None:
    import torch

    from layers.ds1017.unit import Layers

    attention, moe = Layers.attention, Layers.moe

    def taken(x: torch.Tensor) -> torch.Tensor:
        return x if inject is None else torch.from_numpy(inject[len(calls)]).to(x.dtype)

    def recorded(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        calls.append((x.float().numpy().copy(), y.float().numpy().copy()))  # not shared memory
        return y

    def attention_(self: Any, layer: int, x: torch.Tensor, w: Any, selected: Any = None) -> torch.Tensor:
        x = taken(x)
        return recorded(x, attention(self, layer, x, w, selected))

    def moe_(self: Any, layer: int, x: torch.Tensor, w: Any) -> torch.Tensor:
        x = taken(x)
        return recorded(x, moe(self, layer, x, w))

    Layers.attention, Layers.moe = attention_, moe_  # pyright: ignore[reportAttributeAccessIssue]


def run_rank(rank: int, size: int, rendezvous: str, cfg: dict[str, Any], weights: str, prompts: dict[int, list[int]],
             steps: int, chunk: int | None, inject: list[Any] | None, out: Any, extra: dict[str, Any] | None = None
             ) -> None:
    """Generate ``steps`` tokens for each prompt with ``dsv4.tp = size`` (and the config ``extra``); put (rank,
    tokens, logits, the sublayers' inputs and outputs) on ``out``, or (rank, None, the error)."""
    try:
        import torch

        from _ds1017_support import DSWorker, driver

        torch.set_num_threads(1)
        calls: list[tuple[Any, Any]] = []
        record(calls, inject)
        comm = {"comm.size": size, "comm.rendezvous": rendezvous, "comm.device_backend": "gloo"} if size > 1 else {}
        w = DSWorker(cfg, **{"weights.path": weights, "dsv4.tp": size, **comm, **(extra or {})}, rank=rank)
        try:
            d = driver(w)
            for row, prompt in prompts.items():
                d.add(row, prompt)
            logits = d.generate(list(prompts), steps, chunk)
            out.put((rank, {row: list(d.requests[row].outputs) for row in prompts},
                     {row: [t.float().numpy().copy() for t in v] for row, v in logits.items()}, calls))
        finally:
            w.close()
    except BaseException as e:  # noqa: BLE001 - the parent shows it
        import traceback

        out.put((rank, None, f"{e!r}\n{traceback.format_exc()}", None))
