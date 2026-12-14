"""Standalone verification test for ``kernels-rocm``: CPU-only (no Triton there, so the modules are read,
not imported). The shared backend solves every DS 1017 definition: ``Backend``'s methods, the library
kernels it is built with that are definitions themselves (``sparse_attn``), the pure definitions it takes
from ``common`` as they are (``PURE``), and ``MoriEP``'s two."""

from __future__ import annotations

import ast
from pathlib import Path


def _source(module: str) -> ast.Module:
    import kernels.rocm

    return ast.parse((Path(kernels.rocm.__file__).parent / f"{module}.py").read_text())


def test_the_shared_backend_solves_every_ds1017_definition() -> None:
    from kernels.ds1017.unit import DEFINITIONS

    tree = _source("backend")
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    methods = {c: {f.name for f in classes[c].body if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")}
               for c in ("Backend", "MoriEP")}
    pure = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "PURE")
    common = {n.name for n in _source("common").body if isinstance(n, ast.FunctionDef)}
    assert set(pure) <= common, set(pure) - common
    init = next(f for f in classes["Backend"].body if isinstance(f, ast.FunctionDef) and f.name == "__init__")
    given = {a.arg for a in init.args.args[1:]}
    solved = (methods["Backend"] - {"close"}) | given | set(pure) | {"moe", "ep_experts"}
    wanted = {d[0].split(".", 1)[1].split("@")[0] for d in DEFINITIONS}
    assert wanted <= solved, wanted - solved
