set -xeuo pipefail

WHEELS_DIR=${WHEELS_DIR:-./wheels_nightly_cu130}

for wheel in \
  "torch-2.16.0.dev20261007+cu130-cp312-cp312-manylinux_2_28_x86_64.whl" \
  "triton-3.9.0+gitaad2a60d-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
do
  if [ ! -f "${WHEELS_DIR}/${wheel}" ]; then
    echo "Missing ${wheel} in ${WHEELS_DIR}" >&2
    exit 1
  fi
done

# Install uv only if missing; tolerate PEP 668 (externally managed) hosts.
if ! command -v uv >/dev/null 2>&1; then
  pip install uv -i http://pypi.vip.vip.com/simple --trusted-host pypi.vip.vip.com \
    || pip install uv -i http://pypi.vip.vip.com/simple --trusted-host pypi.vip.vip.com --break-system-packages
fi

# check .venv existence
if [ ! -f ".venv-dsv4/bin/activate" ]; then
  uv venv .venv-dsv4
fi

source .venv-dsv4/bin/activate

# 1. Install the local nightly wheels first. --no-deps is required: the
#    resolver must not try to resolve torch deps against the unreachable
#    nightly index; step 2 covers them from the mirror.
uv pip install --no-deps "${WHEELS_DIR}/torch-"*.whl "${WHEELS_DIR}/triton-"*.whl

# 2. Everything else from the internal mirror. The already-installed nightly
#    torch satisfies torch_remat's torch>=2.10.0, and uv keeps installed
#    pre-releases (verified: it is not replaced by the mirror's stable).
uv pip install -r requirements.txt jax --index-url http://pypi.vip.vip.com/simple

# 3. Optional, kimi_k3 only: VLM deps, all available on the mirror.
# uv pip install torchvision av --index-url http://pypi.vip.vip.com/simple

# Defaults to GPUs 0,1,2,3; override with e.g. CUDA_VISIBLE_DEVICES=4,5,6,7.
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3} NGPU=4 \
  MODULE=torchtitan_recipes.tests.models.deepseek_v4 CONFIG=deepseek_v4_debugmodel_fsdp2_tp2_ep2 \
  ./run_train.sh
