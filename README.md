# mini-titan

A trimmed extract of [torchtitan](https://github.com/pytorch/torchtitan) (HEAD
`08f7c391b`) containing the full training infrastructure and exactly four
model families: DeepSeek V3, DeepSeek V4, Kimi K3, and Qwen3. No other model
code is present (llama3 / qwen3_5* / flux / gpt_oss / muse_glimmer / kimi_k2_7
are excluded, as are experiments/, rl/, and the multi-model integration suites).

## Layout (mirrors upstream torchtitan)

```
torchtitan/                 core: train.py/trainer.py/training_engine.py +
                            config/ components/ distributed/ hf_datasets/
                            observability/ ops/ protocols/ quantization/ tools/
torchtitan/models/          common/ + deepseek_v3/ + deepseek_v4/ + kimi_k3/ +
                            qwen3/
torchtitan_recipes/         tests/models/{deepseek_v3,deepseek_v4,kimi_k3,qwen3}.py,
                            models/{deepseek_v3,qwen3}.py (full-size recipes),
                            overrides/{fused_mla,fused_swiglu}.py
tests/                      unit tests for the four models + local assets
scripts/                    standalone debug/helper entrypoints (upstream scripts/ location)
run_train.sh, requirements.txt, pyproject.toml, .ci/docker/requirements-vlm.txt
```

## Vendored code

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

## Qwen3 (dense only)

`torchtitan/models/qwen3/` and its recipes come from upstream `08f7c391b`
with Qwen3's MoE support removed. The dense flavors are untouched
(debugmodel, 0.6B, 1.7B, 4B, 8B, 14B, 32B); the verified full-size recipe is
`torchtitan_recipes.models.qwen3:qwen3_14b`. What was dropped:

- `flavors.py`: `_build_qwen3_moe_layers`, the `debugmodel_moe` / `30B-A3B` /
  `235B-A22B` flavors, and the Megatron-style scaled init only they used
- `model.py`: `Qwen3TransformerBlock` always builds `feed_forward`; the MoE
  load-balancing optimizer hook is gone (the base-class default is a no-op)
- `sharding.py` and `state_dict_adapter.py`: no `enable_ep` and no expert
  weights; the adapter derives from `StateDictAdapter` like upstream's llama3
- `torchtitan_recipes/tests/models/qwen3.py`: the `*_moe*` and
  `qwen3_30b_a3b` configs

Upstream has moved on since `08f7c391b` (518 commits as of `3f967b109`). Its
qwen3 now sets sharding inside the flavor builders and depends on infra this
tree does not have (`models/base/`, `VocabParallelEmbedding`,
`activation_remat`, `LocalCompileConfig`). Every qwen3-touching commit in that
range is part of that refactor, so taking a newer qwen3 means porting the
refactor first.

## MFU on L20

Two pieces are synced from upstream `qwen3-repro` (`51bb731d4`, on top of
`3f967b109`) so that the MFU this tree prints for Qwen3 means the same thing
as upstream's:

- `torchtitan/tools/utils.py`: the L20's dense BF16 peak, 119.5 TFLOPS.
  Before, an L20 fell back to the A100's 312 TFLOPS and every MFU was 2.6x
  too low. An unlisted GPU still falls back to A100 here; upstream now
  returns `None` and prints no MFU.
- The per-microbatch FLOPs estimate, in place of the per-token constant:
  `models/common/flops.py` (byte-identical to upstream),
  `BaseAttention.Config.flops` / `GQAttention.Config.flops`, and
  `Decoder.Config.get_parameter_counts` / `build_flops_estimator`, wired
  through `TrainingEngine` (one estimate per microbatch, summed into
  `ForwardBackwardResult.num_flops`), `Trainer` (accumulated per log window,
  averaged over the DP mesh) and `MetricsProcessor.log(num_flops=...)`.
  The old formula charged every token `max_context_length` attention keys;
  the new one charges each query its `position + 1` and skips padding. On
  real c4 microbatches that is 1.5x fewer FLOPs at context 4096 and 2.3x at
  8192.

Qwen3 is the only model on the new estimate. DeepSeek V3/V4 and Kimi K3
keep `get_nparams_and_flops`: their attention configs have no `flops`, which
`build_flops_estimator` detects with an empty-batch probe and reports as
`NotImplementedError`. The engine then falls back to per-token FLOPs times
the microbatch token budget, which is the number the old metrics path
produced.

Where this tree deviates from upstream's implementation: `FlopsEstimator`
lives in `protocols/model.py`; the inner forward/backward runners return a
`ForwardBackwardResult` whose `num_flops` defaults to 0 and
`forward_backward()` fills it in; `GQAttention.Config.flops` rejects inner
attentions that are not quadratic kernels (KDA exists in this tree);
`dist_mean` was added to `distributed/utils.py`.

## Usage

Same as upstream. Environment needs nightly torch (>= 2.16.0.dev, for
`analyze_pipeline_activation_liveness`) plus requirements.txt; Kimi K3
additionally needs .ci/docker/requirements-vlm.txt (torchvision, av).

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 NGPU=4 \
  MODULE=torchtitan_recipes.tests.models.deepseek_v4 \
  CONFIG=deepseek_v4_debugmodel_fsdp2_tp2_ep2 ./run_train.sh

CUDA_VISIBLE_DEVICES=4,5 NGPU=2 \
  MODULE=torchtitan_recipes.tests.models.qwen3 \
  CONFIG=qwen3_debugmodel ./run_train.sh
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

Qwen3 (added 2026-12-22, torch 2.16.0.dev20261007+cu130, 2x L20):

- imports resolve inside this tree; compileall clean
- `--print-config` builds 7 of the 11 qwen3 configs. The other 4 need what
  this box lacks: `qwen3_debugmodel_flex_flash` needs Hopper/Blackwell, and
  the three `*_nvfp4` configs need a torchao with the NVFP4 training
  prototype
- GPU training: `qwen3_debugmodel` ran 10 steps, exit 0, both with FSDP over
  2 GPUs (loss 7.55 -> 5.22) and with TP=2 + sequence parallelism (7.61 ->
  5.23). Losses are not comparable across runs: `debug.seed` defaults to
  None, so each run initializes differently
- the MoE removal leaves the dense path untouched: under a fixed seed, the
  code before and after gives the same dense flavor configs, sharding
  configs, initialized weights and forward logits
- `python -m unittest discover -s tests/unit_tests/cpu -t .`: 21 passed
  (15 pre-existing + 6 in `test_qwen3.py`). `test_deepseek_v4_compressor.py`
  is pytest-only and pytest is not installed in .venv-dsv4, so it is not
  covered by this run

MFU (added 2026-12-22, 1x L20):

- `qwen3_0_6b` at seq_len 4096 (16,384 tokens per step): the trainer's own
  steady-state MFU (steps 4-10, after warmup and CUDA graph recording) is
  52.7%. Upstream `qwen3-repro` prints 57.5-58.6% at 36,864 tokens per step
  on the same GPU; attention backend, `max_num_documents` and tokens per
  step are not matched, so the gap is not attributed
- the FLOPs behind those steps were cross-checked against upstream's own
  `build_flops_estimator` on the same microbatches: within 0.06% per step,
  which is the log's rounding
- DeepSeek V4 keeps its old TFLOPS: `deepseek_v4_debugmodel_fsdp2_tp2_ep2`
  exits 0, and single-GPU `deepseek_v4_debugmodel` prints the same TFLOPS
  as the committed code did before this change. That single-GPU config
  fails at its CUDA graph step on this box (`Cannot copy between CPU and
  CUDA tensors during CUDA graph capture`) both before and after
- adds `test_flops_estimators.py` (6 tests) and `test_tools_utils.py` (1);
  CPU suite now 28 passed, the 21 above plus these 7
