# ds1017 Package Design

- **Model Family**: `DeepseekV41ForCausalLM` (`deepseek_v41`, `deepseek_v41_text`).
- **Units**: `models.ds1017` + `layers.ds1017` + shared config `models/ds1017_config.py`.
- **State Requirements**: `kv.paged` (compressed latent KV + indexer keys), `swa.slots` (sliding-window ring + Engram token tail), `expert.placement` (dynamic EPLB routing).
- **Accelerators**:
  - `kernels-ds1017`: always installed reference & Triton composition ops (CPU + CUDA + ROCm).
  - `kernels-tilelang`: SM90/SM100 TileLang sparse attention kernels.
  - `kernels-deepinfer`: SM100 DeepInfer FP4/FP8 fused MoE megakernels.
  - `kernels-aiter`: AMD MI355X (`rocm/gfx950`) aiter + MoRI + Triton op pack (`--ds-backend aiter`); the expert stacks are laid out in aiter's MXFP4 MoE layout (`experts.layout = 2`) when its `ds.moe@1` is chosen.
  - `kernels-flydsl`: the same on FlyDSL kernels (`--ds-backend flydsl`); the expert stacks in aiter's layout too, and the dense FP8 weights preshuffled for FlyDSL's MXFP8 GEMM (`dense.layout = 1`, `formats.dense_preshuffle`) when the definitions that take them are `flydsl.*` solutions.
- **Porting Notes**: To target a new GPU architecture (e.g. `sm103`), keep `ds1017` unchanged and adapt `kernels-deepinfer` / `kernels-tilelang` via `rsinfer pkg adapt`.
