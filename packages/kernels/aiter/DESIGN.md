# kernels-aiter Package Design

Registers the backend `aiter` for every DS1017 kernel definition (`kernels-ds1017`) on AMD MI355X (gfx950),
calling AMD's kernel libraries the way SGLang does on ROCm. What it shares with `kernels-flydsl` (the Triton
and Gluon kernels, the compositions, MoRI's exchange) is in `kernels-rocm`; `ops.py` holds aiter's five calls. Select it with `dsv4.backend = "aiter"`
(`serve --ds-backend aiter`). On a host without an AMD GPU, ROCm torch or `aiter`, the unit registers nothing.
The port and both optimization rounds are recorded in RSInfer's `doc/rsi/2026-11-25-rocm-port.md`.

## What runs where

| Definitions | Kernel |
|---|---|
| `ds.linear_fp8`, the GEMMs inside `attn_qkv`, `shared_expert`, `attn_out` | aiter `gemm_a8w8_blockscale` (MXFP8, ue8m0 32x32 weight scales), activations quantized by a Triton kernel |
| `ds.moe_experts` | aiter `fused_moe`, A8W4 per 1x32, gate/up interleaved (`formats.aiter_expert_layout`, `experts.layout = 2`) |
| `ds.ep_experts`, `ds.moe` (several ranks) | MoRI IntraNode dispatch (MXFP8) and combine (bf16) around aiter `fused_moe`; the last reduction bounded by the received count (`kernels-rocm`'s `reduce.py`, hooked into aiter by `moe_reduce.py`); shared expert on a side stream from 256 rows |
| `ds.hc_step` | aiter `mhc_fused_post_pre_delayed_rmsnorm` (Triton) |
| `ds.sparse_attn`, `ds.sparse_attn_out` (prefill) | aiter `mla_sparse_prefill`, keys compacted on device |
| `ds.cache_attn`, `ds.cache_attn_out` (decode) | Gluon kernel adapted from SGLang's `compact_attention_hip` (`kernels-rocm`: `kernels/rocm/attention.py`, `LICENSE.sglang`) |
| `ds.index_topk`, `ds.index_topk_paged` | Triton scores (`kernels-rocm`: `indexer.py`), choice as `kernels.ds1017`'s compose |
| `ds.store_cache`, `ds.quant_index_q`, `ds.load_values` | Triton (`kernels-rocm`: `store.py`), record bytes identical to the reference |
| the rest | `kernels.ds1017` compose with Triton pieces (RoPE, fake quant, rms+quant, swiglu+quant, gate top-k) |

## Numerics

- Bit-identical to the previous step of the port: MXFP8 dispatch vs bf16 dispatch, fused `attn_out`,
  `load_values` (all 256 byte values), the count-bounded reduction vs aiter's, `quant_fp8` vs the reference quantizer.
- Different rounding from the reference: the routed weight multiplies an expert's output (not its SwiGLU
  before FP8); decode attention sums in another order (2e-3 of the output).
- Determinism: aiter's MoE uses atomics by default; the unit sets `AITER_FLYDSL_FORCE_REDUCE` and
  `AITER_BYPASS_TUNE_CONFIG` (an effect, undone on unload). Top-k ties go to the lower index (stable
  sort): `torch.topk` ties are not deterministic on ROCm and broke the graph self-check.

## Verification

CPU (Gate 3): `tests/test_kernels_aiter.py`. On MI355X (manual): the engine with `--ds-backend aiter`,
graph self-check, text checks, the bit-exactness probes, and 8K/1K concurrency 32 on DP4+EP4
(2026-11-26: 1118 output tok/s, TPOT 23.3 ms; SGLang DP4+EP4 1179 tok/s on the same node).

## Adapting to another AMD arch

aiter and MoRI pick their kernels per arch; the Triton and Gluon kernels here were tuned on gfx950
(e.g. the indexer's warps per head count). Add the arch to `[compat] archs`, rerun the probes, and
check the MoE configs aiter picks for DS1017's shapes.
