# kernels-rocm Package Design

A library (no unit) shared by the AMD backends `kernels-aiter` (`aiter`) and `kernels-flydsl` (`flydsl`) for DS1017 on gfx950.

- `common.py`: Triton kernels written for the port (FP8 per 32 with the reference's power-of-two scale, fused RoPE / inverse RoPE + FP8, RMSNorm + FP8, SwiGLU + FP8, the gate's top-k) and the reference's torch calls.
- `attention.py` (Gluon decode attention over the FP8/FP4 cache records, adapted from SGLang's `compact_attention_hip`; `LICENSE.sglang`), `indexer.py` (Triton indexer scores), `store.py` (Triton cache store / load), `reduce.py` (the MoE's count-bounded reduction).
- `backend.py`: `Backend`, the DS1017 definitions written once on five injected library kernels (dense MXFP8 GEMM, sparse prefill attention, mHC seam, MXFP8 quantizer, routed experts), and `MoriEP`, MoRI's expert-parallel exchange around the backend's routed experts. The GEMM gets the weight's packed-scale bytes too (`kernels-flydsl` keeps row scales there, `formats.dense_preshuffle`); the routed experts get the rows the step expects (`expected`: the exchange's rows x ranks), a hint for the tiles.

A backend package builds one `Backend` with its kernels and registers its methods (`kernels/aiter/ops.py`, `unit.py`). The FP8 quantizations here are bit for bit the reference's; the port's notes (RSInfer `doc/rsi/2026-11-25-rocm-port.md`) record the numerics of each kernel.
