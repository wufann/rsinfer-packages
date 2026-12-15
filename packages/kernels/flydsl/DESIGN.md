# kernels-flydsl Package Design

Registers the backend `flydsl` for every DS1017 kernel definition (`kernels-ds1017`) on AMD MI355X / MI350X
(gfx950): the compositions the backend `aiter` runs too (`kernels-rocm`), with FlyDSL kernels where that
backend calls aiter's library. FlyDSL's kernels ship inside the `aiter` package (`aiter.ops.flydsl`, FlyDSL
0.5 in `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x`); this backend imports aiter for those only, and one
kernel is its own (`sparse_mla.py`). Select it with `dsv4.backend = "flydsl"` (`serve --ds-backend flydsl`).
On a host without an AMD GPU, ROCm torch, `flydsl` or `aiter`, the unit registers nothing. RSInfer's
`doc/rsi/2026-12-14-flydsl-backend.md` records the work and the measurements.

## What runs where

| Definitions | Kernel |
|---|---|
| `ds.linear_fp8`, the GEMMs inside `attn_qkv`, `shared_expert`, `attn_out`, `engram` | FlyDSL's preshuffled MXFP8 GEMM (`run_gemm_a8w8_mxfp8`), the kernel per shape and rows from `ops.GEMM_TILES`; the weights preshuffled in place by the model (`dense.layout = 1`, `formats.dense_preshuffle`), their scales one row per weight row in the packed scales' bytes |
| `ds.moe_experts` | aiter's A8W4 MoE pipeline on its FlyDSL kernels alone (`ops.FlyMoE`): sorting, the tokens' E8M0 scales sorted, stage 1 (gate/up interleaved, SiLU with the SwiGLU limit) quantizing its output to MXFP8, stage 2 writing each choice's weighted output, the count-bounded sum (`kernels-rocm`); expert stacks in aiter's layout (`experts.layout = 2`) |
| `ds.ep_experts`, `ds.moe` (several ranks) | MoRI IntraNode dispatch (MXFP8, FlyDSL's per-32 quantizer) and combine (bf16) around `FlyMoE`; tiles for a decode step's rows or a prefill's by the rows the exchange expects; shared expert on a side stream from 256 rows |
| `ds.hc_step` | FlyDSL's mega mHC (`flydsl_mega_mhc`), one kernel |
| `ds.sparse_attn`, `ds.sparse_attn_out` (prefill) | `sparse_mla.py`, a FlyDSL kernel of this package: the token's key list compacted in the kernel, key rows gathered into LDS by DMA, 16x16x32 bf16 MFMAs, V read transposed; tuned by an agent run of FlyDSL-harness (see "Tuning") |
| the rest | as `kernels-aiter`: Gluon decode attention, Triton indexer / cache / glue, `kernels.ds1017` compositions (`kernels-rocm`) |

## Numerics

- Bit for bit the backend `aiter`: the dense GEMM with FlyDSL's own tile pick (the tuned tiles: the same or
  within 6e-8), the dispatch quantizer (aiter's `per_1x32`), the MoE's sorting and scale sort.
- Rounded elsewhere: stage 1 quantizes the routed experts' hidden values to FP8 with the power of two over
  amax / 240 (aiter's quantizer: amax / 448): 1.7% of the routed sum apart from `aiter.fused_moe`, both 2.6%
  from the exact sum (layer 36's weights); the mHC seam against aiter's Triton one 3e-7 (8 rows) to 3e-5
  (2048); the sparse prefill attention 1.5e-3 from `sparse_attn_torch` on the model's own inputs (aiter's
  kernel 3e-3).
- Determinism: every kernel here writes its outputs without atomics (stage 2 per choice, the GEMM tiles
  chosen among the deterministic ones); the graph self-check and repeated requests give the same bits.

## Tuning

`GEMM_TILES`: for DS1017's eight dense shapes and 1, 8, 32, 128, 512, 2048 rows, the fastest of FlyDSL's
`mxpsh` candidates by a two-stage search (tiles at a plain variant, then the variants of the three best
tiles), each timed in a CUDA graph over enough weight copies (768 MiB) that they leave the caches, and kept
only if five reruns gave the same bits. The MoE's two tile sets (`FEW`, `MANY`) from a sweep of FlyDSL's
registered A8W4 kernels at 32, 512 and 6000 received rows; `MANY_FROM` where they cross.

`sparse_mla.py`: the first version was written by hand (the stream compaction, the DMA ring, the
transposed V reads); the current one is the best kernel of FlyDSL-harness's run `smla-1` (task
`sparse_mla_prefill_dsv41`, whose rows and inputs are calibrated on inputs dumped from an 8K prefill):
LDS reads prefetched ahead of the MFMAs, lazy rescale, output staged through LDS, XCD-aware token order,
a split of the lists over workgroups below 512 tokens. 1.55x over the first version on the task, 1.43x
on the 39 dumped calls (2026-12-15).

## Verification

CPU (Gate 3): `tests/test_kernels_flydsl.py`. On MI355X / MI350X (manual): the per-kernel probes against
the backend `aiter`'s kernels and the torch references, the engine with `--ds-backend flydsl` (graph
self-check, text checks, repeated requests), and 8K/1K concurrency 32 on DP4+EP4 against the backend `aiter`
on the same node.

## Adapting to another AMD arch

FlyDSL compiles per arch, but these kernels use gfx950's instructions (16x16x32 bf16 and scaled FP8/FP4
MFMAs, `ds_read_b64_tr_b16`, 16-byte global-to-LDS DMA): another arch needs its own paths in `sparse_mla.py`
and FlyDSL's GEMM / MoE / mHC kernels for it, and the tables retuned.
