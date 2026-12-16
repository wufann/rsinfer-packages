"""DS 1017's Engram tables in host memory (``dsv4.engram_placement = "host"``), as SGLang's ``--engram-config
'{"placement": "cpu"}'`` keeps them (srt/layers/engram.py, ``_HostTable``; LICENSE.sglang in ``kernels/rocm``):
the two tables take about 200 GiB, more than a card has beside the rest of the model once tensor
parallelism splits nothing of them. A library shared by ``models.ds1017`` (the tables) and
``layers.ds1017`` (the rows a step reads), not a unit.

- One table for all the ranks of the group on the host (``/dev/shm``, mapped by each), every rank
  writing its part of the rows as it loads them (``models.ds1017``'s ``weight_rows``), so the
  checkpoint is read once; alone, private memory. Page-locked and mapped for the device
  (``hipHostRegister``): a kernel reads the rows where they are.
- ``rows``: the rows of ``ids`` as bytes and scales, gathered on the device by a Triton kernel through the
  table's device address (no copy through the host, no collective: it may run inside a graph). On the
  CPU, an index.
"""

from __future__ import annotations

import ctypes
import mmap
import os
from typing import Any

import torch


class HostTable:
    """A table ``[rows, width]`` (bytes) in host memory, readable by the device's kernels."""

    def __init__(self, name: str, shape: tuple[int, ...], group: Any) -> None:
        self.shape = shape
        nbytes = max(1, int(torch.Size(shape).numel()))
        if group.size > 1:
            import torch.distributed as dist

            # The file is rank 0's: the others open it once it is there, and it goes once all have it
            # (the mappings stay).
            path = f"/dev/shm/rsinfer-{name}-{_first_pid(group)}"
            if group.rank == 0:
                os.ftruncate(made := os.open(path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600), nbytes)
                os.close(made)
            dist.barrier()
            fd = os.open(path, os.O_RDWR)
            self.mm = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            os.close(fd)
            dist.barrier()
            if group.rank == 0:
                os.unlink(path)
        else:
            self.mm = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                                prot=mmap.PROT_READ | mmap.PROT_WRITE)
        if hasattr(mmap, "MADV_HUGEPAGE"):
            self.mm.madvise(mmap.MADV_HUGEPAGE)  # where the kernel gives huge pages to it, fewer misses
        self.tensor = torch.frombuffer(self.mm, dtype=torch.uint8)[:torch.Size(shape).numel()].view(shape)
        self.device_ptr = 0
        if torch.cuda.is_available():
            cudart = torch.cuda.cudart()
            assert cudart is not None
            err = int(cudart.cudaHostRegister(self.tensor.data_ptr(), nbytes, 2))  # mapped: a device address
            if err:
                raise RuntimeError(f"Engram host table {name}: cudaHostRegister of {nbytes} bytes failed ({err})")
            self.device_ptr = _device_ptr(self.tensor.data_ptr())


def _first_pid(group: Any) -> int:
    (pids,), _ = group.gather([torch.tensor([os.getpid()], dtype=torch.int64)])
    return int(pids[0])


def _device_ptr(host_ptr: int) -> int:
    """Where a kernel reads registered host memory: the host address under CUDA's UVA; HIP may map it
    elsewhere (``hipHostGetDevicePointer``)."""
    if torch.version.hip is None:
        return host_ptr
    # The runtime torch loaded (the one that registered the memory), not another copy of it.
    with open("/proc/self/maps") as maps:
        path = next((line.split()[-1] for line in maps if "libamdhip64" in line), "libamdhip64.so")
    hip = ctypes.CDLL(path)
    hip.hipHostGetDevicePointer.restype = ctypes.c_int
    hip.hipHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
    out = ctypes.c_void_p()
    err = hip.hipHostGetDevicePointer(ctypes.byref(out), ctypes.c_void_p(host_ptr), 0)
    if err or not out.value:
        raise RuntimeError(f"hipHostGetDevicePointer failed ({err})")
    return int(out.value)


def allocate(name: str, shape: tuple[int, ...], group: Any) -> torch.Tensor:
    """A host table for the declared tensor ``name`` (an Engram table's bytes or scales): its tensor, which
    keeps the mapping."""
    return HostTable(name.replace(".", "-"), shape, group).tensor


def device_addresses(weight: torch.Tensor, scale: torch.Tensor, addresses: dict[int, int]) -> tuple[int, int]:
    """Where a kernel reads a table's bytes and scales: a host table's mapped device addresses (``addresses``: the
    caller's cache), or a card's tensors' own."""
    if weight.is_cuda:
        return weight.data_ptr(), scale.data_ptr()
    w, s = (addresses.get(t.data_ptr()) or addresses.setdefault(t.data_ptr(), _device_ptr(t.data_ptr()))
            for t in (weight, scale))
    return w, s


def rows(weight: torch.Tensor, scale: torch.Tensor, ids: torch.Tensor, addresses: dict[int, int]
         ) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows ``ids`` (any shape, on the device) of a host table's bytes ``weight`` ``[rows, width]`` and
    scales ``scale`` ``[rows, width / 32]``: ``[*ids.shape, width]`` and ``[*ids.shape, width / 32]`` u8.
    ``addresses``: the caller's host address -> device address of the tables read so far."""
    if not ids.is_cuda:
        at = ids.long()
        return weight[at], scale[at]
    from models.ds1017_host_triton import gather

    w, s = (addresses.get(t.data_ptr()) or addresses.setdefault(t.data_ptr(), _device_ptr(t.data_ptr()))
            for t in (weight, scale))
    return gather(w, s, ids, weight.shape[-1], scale.shape[-1])
