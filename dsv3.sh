set -xeuo pipefail

# Offline environment setup for the DeepSeek V3 debugmodel example, mirroring
# dsv4.sh. Usage: ./dsv3.sh <wheels_dir>
#
# <wheels_dir> must contain the pre-downloaded nightly wheels (same set as
# dsv4.sh):
#   torch-2.16.0.dev20261007+cu130-cp312-cp312-manylinux_2_28_x86_64.whl
#   triton-3.9.0+gitaad2a60d-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
#
# Note specific to this example: deepseek_v3_debugmodel leaves CUDA graphs
# enabled. On GPUs below compute capability 9.0 (e.g. L20/sm89), the
# torch._grouped_mm fallback path is not CUDA-graph-capturable and training
# dies at the first captured step (verified: the upstream repo fails the same
# way). This script detects the compute capability and, below 9.0, runs the
# smoke training with CUDA graphs disabled.
WHEELS_DIR=${1:?Usage: ./dsv3.sh <wheels_dir> (pre-downloaded torch/triton nightly wheels)}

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
if [ ! -f ".venv-dsv3/bin/activate" ]; then
  uv venv .venv-dsv3
fi

source .venv-dsv3/bin/activate

# 1. Install the local nightly wheels first. --no-deps is required: the
#    resolver must not try to resolve torch deps against the unreachable
#    nightly index; step 2 covers them from the mirror.
uv pip install --no-deps "${WHEELS_DIR}/torch-"*.whl "${WHEELS_DIR}/triton-"*.whl

# 2. Everything else from the internal mirror. The already-installed nightly
#    torch satisfies torch_remat's torch>=2.10.0, and uv keeps installed
#    pre-releases (verified: it is not replaced by the mirror's stable).
uv pip install -r requirements.txt --index-url http://pypi.vip.vip.com/simple

# 3. Smoke run. Below compute capability 9.0, use a driver that disables CUDA
#    graphs (run_train.sh has no flag for it); otherwise use run_train.sh.
# No pipe here: under `set -o pipefail`, `nvidia-smi | head -n1` can die with
# SIGPIPE (exit 141) when head stops reading early.
_COMPUTE_CAPS=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)
COMPUTE_CAP=${_COMPUTE_CAPS%%$'\n'*}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
NGPU=${NGPU:-4}

if awk -v cc="${COMPUTE_CAP}" 'BEGIN { exit !(cc + 0 < 9.0) }'; then
  echo "compute capability ${COMPUTE_CAP} < 9.0: disabling CUDA graphs for the smoke run"
  DRIVER=$(mktemp --suffix=.py)
  cat > "${DRIVER}" <<'EOF'
import torch

from torchtitan.observability.logging import init_logger
from torchtitan.config import ConfigLoader
from torchtitan.trainer import Trainer

init_logger()
config = ConfigLoader().load()
config.training.disable_cuda_graphs = True
trainer = config.build()
try:
    trainer.train()
finally:
    trainer.close()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
EOF
  trap 'rm -f "${DRIVER}"' EXIT
  # Script-path execution puts the script's dir (a tmpdir) first on sys.path;
  # the repo root must be importable for the torchtitan source tree.
  export PYTHONPATH="$(pwd)$([ -n "${PYTHONPATH:-}" ] && echo ":${PYTHONPATH}")"
  torchrun --nproc_per_node="${NGPU}" --rdzv_backend c10d --rdzv_endpoint="localhost:0" \
    --local-ranks-filter 0 --role rank --tee 3 "${DRIVER}" \
    --module torchtitan_recipes.tests.models.deepseek_v3 --config deepseek_v3_debugmodel
else
  NGPU="${NGPU}" \
  MODULE=torchtitan_recipes.tests.models.deepseek_v3 CONFIG=deepseek_v3_debugmodel \
  ./run_train.sh
fi
