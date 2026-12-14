"""Standalone verification test for ``kernels-ds1017``."""

from __future__ import annotations

import torch


def test_kernels_ds1017_definitions() -> None:
    from kernels.ds1017.unit import DEFINITIONS, Unit
    assert len(DEFINITIONS) > 0 and Unit is not None


def test_dense_preshuffle_round_trip() -> None:
    """The preshuffled layout moves every byte of a weight once and holds its scales one row per weight
    row; back, the checkpoint's bytes and the packed scales again. A weight that does not fit stays."""
    from kernels import ds1017_formats as formats

    g = torch.Generator().manual_seed(0)
    for n, k in ((64, 256), (1280, 5120), (48, 128)):
        weight = torch.randint(0, 256, (n, k), dtype=torch.uint8, generator=g)
        scale = torch.randint(100, 140, (-(-n // 32), k // 32), dtype=torch.uint8, generator=g)
        packed = formats.pack_scales(formats.block_rows(scale, n))
        w0, p0 = weight.clone(), packed.clone()
        formats.dense_preshuffle(weight, scale, packed, to=True)
        tiles = weight.view(n // 16, k // 32, 2, 16, 16)
        assert torch.equal(tiles[1, 2, 1, 3], w0[16 + 3, 2 * 32 + 16:2 * 32 + 32])
        assert torch.equal(formats.row_scales(packed, n, k), formats.block_rows(scale, n))
        formats.dense_preshuffle(weight, scale, packed, to=False)
        assert torch.equal(weight, w0) and torch.equal(packed, p0)
    odd = torch.randint(0, 256, (40, 96), dtype=torch.uint8, generator=g)
    before = odd.clone()
    formats.dense_preshuffle(odd, torch.zeros(2, 3, dtype=torch.uint8), torch.zeros(1, 40, 4, dtype=torch.uint8), True)
    assert torch.equal(odd, before)
