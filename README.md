# mini-titan

A trimmed extract of [torchtitan](https://github.com/pytorch/torchtitan) (HEAD
`08f7c391b`) containing the full training infrastructure and exactly three
model families: DeepSeek V3, DeepSeek V4, and Kimi K3. No other model code is
present (llama3 / qwen3* / flux / gpt_oss / muse_glimmer / kimi_k2_7 are
excluded, as are experiments/, rl/, and the multi-model integration suites).

## Layout (mirrors upstream torchtitan)

```
torchtitan/                 core: train.py/trainer.py/training_engine.py +
                            config/ components/ distributed/ hf_datasets/
                            observability/ ops/ protocols/ quantization/ tools/
torchtitan/models/          common/ + deepseek_v3/ + deepseek_v4/ + kimi_k3/
torchtitan_recipes/         tests/models/{deepseek_v3,deepseek_v4,kimi_k3}.py,
                            models/deepseek_v3.py (full-size recipe),
                            overrides/{fused_mla,fused_swiglu}.py
tests/                      unit tests for the three models + local assets
run_train.sh, requirements.txt, pyproject.toml, .ci/docker/requirements-vlm.txt
```

## Vendored code (kept 3-model-only)

Kimi K3 upstream imports its MoonViT vision encoder and DistMuon recipe
helpers from the kimi_k2_7 package. Those pieces were vendored into Kimi K3
instead of copying the kimi_k2_7 model:

- `torchtitan/models/kimi_k3/moonvit.py` <- kimi_k2_7/vision_encoder.py
  (whole file; imports only torch + models/common)
- `set_moonvit_sharding_config` appended to `torchtitan/models/kimi_k3/sharding.py`
- `_per_expert_compute_layout` / `_align_dist_muon_expert_compute_layouts`
  vendored into `torchtitan_recipes/tests/models/kimi_k3.py`

Also trimmed: `ConfigLoader._trainer_config` no longer falls back to
`torchtitan.rl` (rl/ is not included).

## Usage

Same as upstream. Environment needs nightly torch (>= 2.16.0.dev, for
`analyze_pipeline_activation_liveness`) plus requirements.txt; Kimi K3
additionally needs .ci/docker/requirements-vlm.txt (torchvision, av).

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NGPU=4 \
  MODULE=torchtitan_recipes.tests.models.deepseek_v4 \
  CONFIG=deepseek_v4_debugmodel_fsdp2_tp2_ep2 ./run_train.sh
```

## Validation performed (4x L20, torch 2.16.0.dev20261007+cu130)

- import closure: every torchtitan*/torchtitan_recipes* import resolves
  inside this tree; compileall clean
- `--print-config` for deepseek_v3_debugmodel, deepseek_v4_debugmodel_
  fsdp2_tp2_ep2, kimi_k3_debugmodel
- GPU training: deepseek_v4 (fsdp2_tp2_ep2) exit 0; deepseek_v3 10 steps
  exit 0 with CUDA graphs disabled (upstream repo behaves identically on
  sm89: torch._grouped_mm's fallback path is not CUDA-graph-capturable --
  an environment limit, not an extraction artifact)
- pytest tests/unit_tests/cpu/ : 17 passed
- kimi_k3_debugmodel validated to config-build level (KDA kernels need
  SM90+, so training requires H100/H20-class GPUs)
