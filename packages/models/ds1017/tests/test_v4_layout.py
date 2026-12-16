"""DS 1017 with SGLang's V4 KV records (``dsv4.kv_layout = v4``: the window's and the compressed latents',
``formats.pack_v4``, as the AMD monokernel reads them) on the CPU: the records, and the model laid out every
way ``test_ds1017`` lays it out agreeing with itself bit for bit."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from kernels import ds1017_formats as formats
from models.ds1017_config import DSConfig, SLOT_KIND, states
from _ds1017_support import DSWorker, checkpoint, driver, tiny_config
from _graphs_support import with_graphs
from test_ds1017 import PROMPTS, generate, same

V4 = {"dsv4.kv_layout": "v4"}


@pytest.fixture(scope="module")
def model(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    cfg = tiny_config(head_dim=512, qk_rope_head_dim=64, index_head_dim=64)  # the record's 448 + 64 values
    return cfg, checkpoint(tmp_path_factory.mktemp("ds1017-v4"), cfg)


@pytest.fixture
def worker(model: tuple[dict[str, Any], Path]) -> Iterator[DSWorker]:
    w = DSWorker(model[0], **{"weights.path": str(model[1]), **V4})
    try:
        yield w
    finally:
        w.close()


def fresh(model: tuple[dict[str, Any], Path]) -> DSWorker:
    return DSWorker(model[0], **{"weights.path": str(model[1]), **V4})


def test_a_v4_record_holds_448_values_in_e4m3_per_64_and_64_in_bf16() -> None:
    g = torch.Generator().manual_seed(0)
    values = torch.randn(9, 512, generator=g) * torch.logspace(-3, 3, 9)[:, None]
    values[3, :64] = 0.0  # a block of zeros: the least scale
    records = formats.pack_v4(values)
    assert records.shape == (9, formats.V4_RECORD) and records.dtype == torch.uint8
    held = formats.unpack_v4(records)
    torch.testing.assert_close(held[:, 448:], values[:, 448:].to(torch.bfloat16).float(), rtol=0, atol=0)
    # the values a record holds are held as they are (a block whose largest value fell to a power of two
    # may take a scale half as large: other bytes, the same values)
    assert torch.equal(formats.unpack_v4(formats.pack_v4(held)), held)
    blocks = values[:, :448].unflatten(-1, (7, 64))
    scale = 2.0 ** (records[:, 576:583].float() - 127)
    assert bool((blocks.abs().amax(-1) <= 448 * scale).all()) and bool((records[:, 583] == 0).all())
    assert bool((records[3, 576] == 127 - 22).item())  # 1e-4 / 448 rounds up to 2 ** -22
    torch.testing.assert_close(held[:, :448], values[:, :448], rtol=2 ** -3, atol=0)
    assert torch.equal(formats.unpack_record(records), held)


def test_the_states_take_v4_records_for_the_window_and_the_latents(model: tuple[dict[str, Any], Path]) -> None:
    cfg = DSConfig.from_hf(model[0])
    for decl in states(cfg, 4, 0, "v4"):
        for name, (shape, _) in decl.tensors.items():
            if name in ("ring", "kv"):
                assert shape[-1] == formats.V4_RECORD, (decl.layer, name, shape)
            if name == "ik":
                assert shape[-1] == cfg.index_head_dim // 2 + cfg.index_head_dim // 32
    with pytest.raises(ValueError, match="dsv4.kv_layout"):
        states(cfg, 4, 0, "v5")


def test_prompts_in_chunks_rows_side_by_side_and_decode_agree(model: tuple[dict[str, Any], Path],
                                                              worker: DSWorker) -> None:
    whole = generate(worker, [0, 1, 2])
    w = fresh(model)
    try:
        pieces = generate(w, [0, 1, 2], chunk=5)
    finally:
        w.close()
    assert pieces[0] == whole[0]
    same(pieces[1], whole[1], [0, 1, 2])
    for row in (0, 1):
        w = fresh(model)
        try:
            alone = generate(w, [row])
        finally:
            w.close()
        assert alone[0][row] == whole[0][row]
        same(alone[1], whole[1], [row])
    # a decoded token is computed as the same token of a prompt: what decode steps left is what a prefill leaves
    w = fresh(model)
    try:
        d = driver(w)
        d.add(0, PROMPTS[0] + whole[0][0][:-1])
        forced = d.generate([0], 1)
    finally:
        w.close()
    assert torch.equal(forced[0][0], whole[1][0][-1])


def test_a_graph_bucket_step_gives_the_eager_one(model: tuple[dict[str, Any], Path], worker: DSWorker) -> None:
    eager = generate(worker, [0, 1, 2])
    w = fresh(model)
    try:
        replays = with_graphs(w, [1, 4])
        graphs = generate(w, [0, 1, 2])
    finally:
        w.close()
    assert graphs[0] == eager[0]
    same(graphs[1], eager[1], [0, 1, 2])
    assert replays


def test_the_ring_holds_the_v4_records_of_the_window(worker: DSWorker) -> None:
    """After a prompt, a window-only layer's ring entries are ``pack_v4`` records (a 584-byte row each)."""
    d = driver(worker)
    d.add(0, PROMPTS[0])
    d.step({0: len(PROMPTS[0])})
    ring = worker.service("state.swa.slots@1").bind(0).buffers()["ring"]
    assert ring.shape[-1] == formats.V4_RECORD
    written = ring.flatten(0, 1)[ring.flatten(0, 1).ne(0).any(-1)]
    assert written.shape[0] >= 8  # the window's entries (the last 8 of the prompt) at least
    held = formats.unpack_v4(written)
    assert bool(held[:, 448:].abs().sum(-1).gt(0).all()) and bool((written[:, 583] == 0).all())
    assert torch.equal(formats.unpack_v4(formats.pack_v4(held)), held)
    assert SLOT_KIND == "swa.slots"
