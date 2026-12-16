"""DSpark (``models.ds1017.dspark``) on the CPU: a tiny DS 1017 with two draft layers, a random checkpoint
in the real checkpoint's formats, the reference kernels. Verification makes speculation exact: greedy
tokens with DSpark are the tokens without it, whatever the drafts were; the drafts here are only
checked to be whole and, when they are the target's own tokens, accepted whole."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from core.contracts.columns import Column, ragged
from core.contracts.records import AddedRow, BatchPlan, RowDelta, StateAssign, StateOps
from core.contracts.sampling import SamplingParams
from models.ds1017_config import DSConfig
from _ds1017_support import DSWorker, checkpoint, driver, tiny_config
from _graphs_support import with_verify_graphs

PROMPT = [5, 9, 17, 33, 2, 77, 100, 3, 8, 21, 60, 61, 62, 90, 91, 92, 93, 14, 15, 16, 101]
BLOCK = 3
SPARE = 4


def dspark_config() -> dict[str, Any]:
    """The tiny model and two window-only draft layers after it, conditioned on layers 3 and 5."""
    return tiny_config(compress_ratios=[0, 2, 2, 1, 1, 1, 0, 0], num_nextn_predict_layers=2,
                       dspark_block_size=BLOCK, dspark_noise_token_id=127, dspark_target_layer_ids=[3, 5],
                       dspark_markov_rank=16, dspark_n_routed_experts=4, dspark_num_experts_per_tok=2)


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    cfg = dspark_config()
    return cfg, checkpoint(tmp_path_factory.mktemp("dspark"), cfg)


@pytest.fixture
def spec(model: tuple[dict[str, Any], Path]) -> Iterator[DSWorker]:
    w = DSWorker(model[0], **{"weights.path": str(model[1]), "spec.algorithm": "dspark",
                              "spec.num_draft_tokens": BLOCK + 1, "dsv4.slot_spare": SPARE})
    try:
        yield w
    finally:
        w.close()


def test_the_config_has_draft_layers_and_a_cut_one_has_none(model: tuple[dict[str, Any], Path]) -> None:
    cfg = DSConfig.from_hf(model[0])
    cfg.check()
    assert cfg.dspark and list(cfg.draft_layers) == [6, 7] and cfg.dspark_target_layer_ids == (3, 5)
    text = {**model[0]["text_config"], "num_hidden_layers": 4, "compress_ratios": [0, 2, 2, 1]}
    assert not DSConfig.from_hf(text).dspark


def test_draft_layers_load_with_dspark_only(model: tuple[dict[str, Any], Path], spec: DSWorker) -> None:
    plain = DSWorker(model[0], **{"weights.path": str(model[1])})
    try:
        m = plain.service("model@1")
        assert m.block_drafter is None and not any(n.startswith("mtp.") for n in m.weights.bind("").buffers())
    finally:
        plain.close()
    m = spec.service("model@1")
    held = m.weights.bind("").buffers()
    assert m.block_drafter is not None and m.draft_tokens == BLOCK + 1
    assert held["mtp.0.ffn.experts.w13.weight"].shape[0] == 4 and "mtp.1.markov_head.head.weight" in held
    assert held["mtp.0.main_proj.weight"].shape == (64, 128)
    with pytest.raises(Exception, match="spec.num_draft_tokens = 3: DSpark verifies"):
        DSWorker(model[0], **{"weights.path": str(model[1]), "spec.algorithm": "dspark", "spec.num_draft_tokens": 3,
                              "dsv4.slot_spare": SPARE})
    with pytest.raises(Exception, match="dsv4.slot_spare = 1: DSpark verifies 4 tokens a row"):
        DSWorker(model[0], **{"weights.path": str(model[1]), "spec.algorithm": "dspark",
                              "spec.num_draft_tokens": BLOCK + 1, "dsv4.slot_spare": 1})


def plain_tokens(model: tuple[dict[str, Any], Path], count: int) -> list[int]:
    w = DSWorker(model[0], **{"weights.path": str(model[1])})
    try:
        d = driver(w)
        d.add(0, PROMPT)
        d.generate([0], count)
        return list(d.requests[0].outputs)
    finally:
        w.close()


@pytest.mark.parametrize("graphs", [False, True])
def test_greedy_tokens_with_dspark_are_the_tokens_without_it(model: tuple[dict[str, Any], Path], spec: DSWorker,
                                                             graphs: bool) -> None:
    """Eagerly, and with the verify steps replayed from a graph bucket (the stand-in recorder)."""
    want = plain_tokens(model, 14)
    replays = with_verify_graphs(spec, [1, 2], BLOCK + 1) if graphs else []
    ex, page = spec.service("executor@1"), spec.service("state.kv.paged@1").page_size
    bufs = spec.service("worker.batch@1").binding.buffers()
    d = BLOCK + 1
    pages = list(range(-(-len(PROMPT) // page)))
    plan = BatchPlan(Column.of("i32", [0]), Column.of("i32", [len(PROMPT)]), Column.of("i32", [0]),
                     Column.of("i64", PROMPT), Column.of("u8", [0]), "prefill", 0, d,  # as the scheduler plans
                     next_tokens=Column.of("i64", [-1]), prompt_lengths=Column.of("i32", [len(PROMPT)]))
    state = StateOps([StateAssign("kv.paged", Column.of("i32", [0]), *ragged("i32", [pages])),
                      StateAssign("swa.slots", Column.of("i32", [0]), *ragged("i32", [[0]]))], [], [])
    delta = RowDelta([AddedRow(0, 100, SamplingParams(temperature=0.0, seed=0))], Column.of("i32", []), True)
    got = [int(t) for t in ex.submit(1, delta, plan, state).finish().tokens.values()]
    drafts = bufs["spec.drafts"]
    assert drafts.shape[-1] >= BLOCK
    computed, epoch, whole = len(PROMPT), 1, False
    while len(got) < len(want):
        epoch += 1
        if epoch == 3:  # the target's own next tokens as drafts: all of them are accepted
            oracle = want[len(got):len(got) + BLOCK]
            if len(oracle) == BLOCK:
                drafts[1] = torch.tensor(oracle, dtype=drafts.dtype)
        need = -(-(computed + d) // page) - len(pages)
        new = list(range(len(pages), len(pages) + max(need, 0)))
        pages += new
        assigns = [StateAssign("kv.paged", Column.of("i32", [0]), *ragged("i32", [new]))] if new else []
        step = BatchPlan(Column.of("i32", [0]), Column.of("i32", [1]), Column.of("i32", [computed]),
                         Column.of("i64", []), Column.of("u8", [1]), "decode", 0, d,
                         prompt_lengths=Column.of("i32", [len(PROMPT)]))
        out = [int(t) for t in ex.submit(epoch, RowDelta([], Column.of("i32", []), False), step,
                                         StateOps(assigns, [], [])).finish().tokens.values()]
        whole |= len(out) == d
        got += out
        computed += len(out)
    assert got[:len(want)] == want
    assert whole, "the target's own tokens as drafts were not all accepted"
    assert not graphs or (replays and set(replays) == {1})


def test_spare_ring_entries_change_no_result(model: tuple[dict[str, Any], Path]) -> None:
    """Every slot state a ring by position with spare entries (``dsv4.slot_spare``): prompts in one piece
    and in chunks, rows side by side, decode steps, a prefix checkpoint restored into siblings, all as
    without spare entries, bit for bit."""
    from test_ds1017 import PROMPTS, generate, same

    runs = {}
    for spare in (0, SPARE):
        w = DSWorker(model[0], **{"weights.path": str(model[1]), "dsv4.slot_spare": spare})
        try:
            runs[spare] = (generate(w, [0, 1, 2]), generate(w, [0, 1], chunk=5), siblings(w))
        finally:
            w.close()
    (a_ids, a_logits), (a_chunk_ids, a_chunk), a_sib = runs[0]
    (b_ids, b_logits), (b_chunk_ids, b_chunk), b_sib = runs[SPARE]
    assert a_ids == b_ids and a_chunk_ids == b_chunk_ids
    same(a_logits, b_logits, [0, 1, 2])
    same(a_chunk, b_chunk, [0, 1])
    assert a_sib[0] == b_sib[0]
    for x, y in zip(a_sib[1], b_sib[1], strict=True):
        assert torch.equal(x, y)
    assert len(PROMPTS) == 3


def siblings(w: DSWorker) -> tuple[list[int], list[torch.Tensor]]:
    """A prompt checkpointed mid-window, overwritten, then restored into a child (``StateCopy``)."""
    from core.contracts.records import StateCopy
    from test_ds1017 import PROMPTS

    d = driver(w)
    prefix = PROMPTS[0][:12]
    parent = d.add(0, prefix + [55, 54, 53, 52])
    snapshot = d.next_slot
    d.next_slot += 1
    d.step({0: len(prefix)}, [StateCopy("swa.slots", "after", Column.of("i32", [parent.slot]),
                                        Column.of("i32", [snapshot]))])
    d.step({0: 4})
    child = d.add(1, prefix + PROMPTS[1])
    child.pages, child.computed = parent.pages[:len(prefix) // d.page_size], len(prefix)
    restore = StateCopy("swa.slots", "before", Column.of("i32", [snapshot]), Column.of("i32", [child.slot]))
    first = d.step({1: len(PROMPTS[1])}, [restore]).logits[0].clone()
    logits = [first, *d.generate([1], 5)[1]]
    return list(child.outputs), logits
