"""DS 1017 tensor parallel (``dsv4.tp``) on the CPU: two ranks over gloo, each with half of every backbone
layer's heads and of every expert's intermediate dimensions, compute each attention and MoE sublayer as one
rank with the whole model does, to the rounding of their partial sums (bf16, added in fp32 here): one rank
given the very inputs the two took, sublayer by sublayer (``_tp_support``), gives the same outputs within a
few bf16 steps of its largest value. Whole generations drift apart (a tiny random model amplifies a rounding through the
indexer's and the gate's choices), so they are not compared; the ranks of the group agree exactly."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from models.ds1017_config import DSConfig
from _ds1017_support import DSWorker, checkpoint, tiny_config
from _tp_support import run_rank
from test_ds1017 import PROMPTS

TP = 2
STEPS = 3


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    cfg = tiny_config()
    return cfg, checkpoint(tmp_path_factory.mktemp("ds1017-tp"), cfg)


def ranks(model: tuple[dict[str, Any], Path], size: int, prompts: dict[int, list[int]], chunk: int | None, tmp: Path,
          inject: list[Any] | None = None, **extra: Any) -> list[tuple[Any, Any, Any]]:
    """Each rank's tokens, logits and sublayer calls (``_tp_support.run_rank``), in rank order."""
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    meet = f"file://{tmp / f'meet{size}-{len(extra)}'}"
    procs = [ctx.Process(target=run_rank, args=(r, size, meet, model[0], str(model[1]), prompts, STEPS, chunk,
                                                inject, out, extra)) for r in range(size)]
    for p in procs:
        p.start()
    got: dict[int, Any] = {}
    try:
        for _ in procs:
            rank, tokens, logits, calls = out.get(timeout=600)
            if tokens is None:
                raise AssertionError(f"rank {rank} failed:\n{logits}")
            got[rank] = (tokens, logits, calls)
    finally:
        for p in procs:
            p.join(timeout=60)
            if p.is_alive():
                p.kill()
    return [got[r] for r in range(size)]


@pytest.mark.parametrize("chunk", [None, 5])
def test_tensor_parallel_sublayers_compute_what_one_rank_does(model: tuple[dict[str, Any], Path], chunk: int | None,
                                                            tmp_path: Path) -> None:
    """Prompts in one piece and in chunks, then decode steps: every sublayer of every step."""
    prompts = {0: PROMPTS[0], 1: PROMPTS[1]}
    group = ranks(model, TP, prompts, chunk, tmp_path)
    (ids, logits, calls), (ids1, logits1, calls1) = group
    assert ids == ids1
    for row in prompts:
        for a, b in zip(logits[row], logits1[row], strict=True):
            assert np.array_equal(a, b)  # every rank samples from the same sum
    for (x, y), (x1, y1) in zip(calls, calls1, strict=True):
        assert np.array_equal(x, x1) and np.array_equal(y, y1)
    ((_, _, alone),) = ranks(model, 1, prompts, chunk, tmp_path, [x for x, _ in calls])
    assert len(alone) == len(calls) > 2 * 6 * STEPS - 1
    for i, ((x, y), (xa, ya)) in enumerate(zip(calls, alone, strict=True)):
        assert np.array_equal(x, xa)
        np.testing.assert_allclose(y, ya, atol=4 * 2.0 ** (np.floor(np.log2(np.abs(ya).max() + 1e-30)) - 7),
                                   rtol=0, err_msg=f"sublayer call {i} ({'attention' if i % 2 == 0 else 'MoE'})")


def test_engram_tables_on_the_host_give_what_split_ones_do(model: tuple[dict[str, Any], Path], tmp_path: Path) -> None:
    """``dsv4.engram_placement = host``: one table on the host for both ranks, each having loaded half of
    its rows, read where it is; the same rows as the ranks exchange of tables split over them."""
    prompts = {0: PROMPTS[0], 1: PROMPTS[2]}
    split = ranks(model, TP, prompts, 5, tmp_path)
    host = ranks(model, TP, prompts, 5, tmp_path, **{"dsv4.engram_placement": "host"})
    for (ids, logits, _), (ids_h, logits_h, _) in zip(split, host, strict=True):
        assert ids == ids_h
        for row in prompts:
            for a, b in zip(logits[row], logits_h[row], strict=True):
                assert np.array_equal(a, b)
    ((alone, alone_logits, _),) = ranks(model, 1, prompts, 5, tmp_path, **{"dsv4.engram_placement": "host"})
    ((plain, plain_logits, _),) = ranks(model, 1, prompts, 5, tmp_path)
    assert alone == plain
    for row in prompts:
        for a, b in zip(alone_logits[row], plain_logits[row], strict=True):
            assert np.array_equal(a, b)


def test_a_rank_holds_its_part_of_each_backbone_layer(model: tuple[dict[str, Any], Path]) -> None:
    cfg = DSConfig.from_hf(model[0])
    local = cfg.tp_local(TP)
    assert (local.num_attention_heads, local.o_groups, local.moe_intermediate_size) == (
        cfg.num_attention_heads // TP, cfg.o_groups // TP, cfg.moe_intermediate_size // TP)
    with pytest.raises(ValueError, match="dsv4.tp = 3: num_attention_heads"):
        cfg.tp_local(3)
    with pytest.raises(Exception, match="dsv4.tp = 2: 1, or every rank"):
        DSWorker(model[0], **{"weights.path": str(model[1]), "dsv4.tp": TP})
