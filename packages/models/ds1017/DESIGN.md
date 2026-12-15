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

## DSpark (speculative decoding, 0.3.0)

`spec.algorithm = "dspark"`, `spec.num_draft_tokens = dspark_block_size + 1`: the checkpoint's draft layers
(`mtp.*`) are loaded (each rank holds all of a draft layer's experts) and `model.block_drafter` is
`models.ds1017.dspark.DSparkDrafter` (after the reference implementation's `forward_spec`): the target's
streams into `dspark_target_layer_ids` (`forward_hidden`, positions in `hidden_at`) become, per draft layer,
keys in a per-row ring of the sliding window; a block of the last token and noise tokens attends over the
ring and itself, and the Markov head's bias makes the drafts one after another (greedy). Every operation is
a kernel catalog definition (the prefill table, eager).

A verify step (`draft_tokens > 0`) is laid out on the host as a chunk of each row; `layers.ds1017` keeps the
slot states it overwrites (ring entries at its positions, the compressors' groups still filling, the Engram
look-back, `Verify`) and `commit` rewinds a row to the last token it accepted, and makes a `StateTrack`
checkpoint inside the step the same way. CPU test: greedy tokens with DSpark equal those without it, and the
target's own tokens as drafts are accepted whole (`tests/test_dspark.py`). Not yet: verify graphs, GPU
numbers, the drafts' sampling (greedy only), synthetic acceptance.
