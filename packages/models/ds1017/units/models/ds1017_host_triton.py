"""The device's gather of Engram host table rows (``ds1017_host.rows``): one program a row, the table read
through its device address, as SGLang's ``engram_gather`` passes a pinned host table (LICENSE.sglang in
``kernels/rocm``)."""

# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportUntypedFunctionDecorator=false, reportIndexIssue=false

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gather(w_base, s_base, ids, out_w, out_s, WIDTH: tl.constexpr, SW: tl.constexpr, SWP: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    row = tl.load(ids + i).to(tl.int64)
    col = tl.arange(0, WIDTH)
    tl.store(out_w + i * WIDTH + col, tl.load(w_base.to(tl.pointer_type(tl.uint8)) + row * WIDTH + col))
    sc = tl.arange(0, SWP)
    m = sc < SW
    s = tl.load(s_base.to(tl.pointer_type(tl.uint8)) + row * SW + sc, mask=m, other=0)
    tl.store(out_s + i * SW + sc, s, mask=m)


def gather(w_ptr: int, s_ptr: int, ids: torch.Tensor, width: int, sw: int) -> tuple[torch.Tensor, torch.Tensor]:
    flat = ids.reshape(-1)
    if not flat.is_contiguous():
        flat = flat.contiguous()
    out_w = torch.empty((*ids.shape, width), dtype=torch.uint8, device=ids.device)
    out_s = torch.empty((*ids.shape, sw), dtype=torch.uint8, device=ids.device)
    if flat.numel():
        _gather[(flat.numel(),)](w_ptr, s_ptr, flat, out_w, out_s, WIDTH=width, SW=sw,
                                 SWP=triton.next_power_of_2(sw), num_warps=1)
    return out_w, out_s
