"""Standalone package verification tests for ``kernels-reference`` (no GPU/torch_graph/layers deps)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
import torch

from core.common.framework import FrameworkModules
from core.common.ids import Identity, UnitId
from core.common.manifest import load_manifest
from core.contracts.kernels import CAPTURE, Definition, Implementation, Selected, Solution
from core.kernels.unit import KernelCatalog
from core.manifest.checks import check_tree
from kernels.reference import ops
from kernels.reference.unit import DEFINITIONS, reference_id
from platforms.torch_eager import TorchEagerPlatform
from tests.framework.support import PROC
from tests.units.support.engine_tree import assembled_engine
from unit.runtime import ProcessPlan, ReloadPlan, UnitRuntime, UnitSpec

ENGINE = assembled_engine()
CATALOG, REFERENCE = UnitId("core.kernels"), UnitId("kernels.reference")


def _spec(uid: UnitId) -> UnitSpec:
    return UnitSpec(load_manifest(ENGINE / Path(*uid.split(".")) / "unit.toml").unwrap())


def test_reference_kernel_selection_and_capture_fallback() -> None:
    cat = KernelCatalog(["cuda", "sm_100"])
    undo_def = cat.register(Definition("attn.paged@1", "", "reference.attn.paged"))
    cat.register(Implementation(Solution("reference.attn.paged", "attn.paged@1", "m:f"), lambda: "ref"))
    assert cat.select("attn.paged@1", {"head_dim": 256}) == Selected("reference.attn.paged", fallback=True)
    undo = cat.register(
        Implementation(
            Solution("fast.attn", "attn.paged@1", "m:g", shapes={"head_dim": [128, 256]}, requires=["sm_100"]),
            lambda: "fast",
        )
    )
    assert cat.call("attn.paged@1", {"head_dim": 128}) == "fast"
    undo()
    assert cat.call("attn.paged@1", {"head_dim": 128}) == "ref"
    cat.register(
        Implementation(
            Solution("graph.attn", "attn.paged@1", "m:g", capturable=True, requires=[CAPTURE]),
            lambda: "graph",
        )
    )
    assert cat.select("attn.paged@1", {}, capture=True) == Selected("graph.attn", fallback=False)
    undo_def()
    with pytest.raises(LookupError, match="no kernel definition"):
        cat.select("attn.paged@1", {})


def test_reference_kernel_unit_loads_reloads_and_unloads_cleanly() -> None:
    rt = UnitRuntime(PROC, platform=TorchEagerPlatform())
    rt.load_process_plan(ProcessPlan(PROC, Identity("k-ref"), [_spec(CATALOG), _spec(REFERENCE)])).unwrap()
    try:
        unit = rt.instance(CATALOG)
        assert unit is not None
        cat: KernelCatalog = getattr(unit, "catalog")
        names = [name for name, *_ in DEFINITIONS]
        assert [d.name for d in cat.definitions()] == sorted(names)
        x, w = torch.randn(3, 8), torch.randn(8)
        assert torch.equal(
            cat.call("norm.gemma_rms@1", {}, x, w, 1e-6),
            cast(torch.Tensor, ops.gemma_rms_norm(x, w, 1e-6)),
        )
        assert cat.select("norm.gemma_rms@1", {}).fallback
        rt.reload(ReloadPlan(units_to_reload=[_spec(REFERENCE)])).unwrap()
        assert [d.name for d in cat.definitions()] == sorted(names)
        assert all(cat.solutions(n) == [reference_id(n)] for n in names)
        assert {d.name for d in cat.definitions() if d.batch_invariant} == {n for n, *_, inv in DEFINITIONS if inv}
    finally:
        rt.unload_all().unwrap()
    assert cat.definitions() == [] and cat.solutions("norm.gemma_rms@1") == []


def test_reference_kernel_unit_passes_manifest_rules() -> None:
    errors, _ = check_tree(ENGINE, None, FrameworkModules.default())
    assert [e for e in errors if e.subject in (CATALOG, REFERENCE)] == []


def test_sampling_leaves_fp32_inference_logits_as_they_are() -> None:
    """A model that returns fp32 logits made under ``inference_mode``: the temperature does not
    write them (an in-place update of an inference tensor fails outside that mode)."""
    with torch.inference_mode():
        logits = torch.randn(2, 50)
    before = logits.clone()
    out = ops.sample(logits, [0.7, 1.0], [1.0, 0.9], [-1, 5], [1, 2], [3, 4])
    assert out.dtype == torch.int32 and out.shape == (2,) and torch.equal(logits, before)
    assert torch.equal(out, ops.sample(logits, [0.7, 1.0], [1.0, 0.9], [-1, 5], [1, 2], [3, 4]))
