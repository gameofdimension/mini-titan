# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""Run the qwen3_0_6b recipe with a smaller context than its 40960 default.

``run_train.sh`` calls the recipe with no arguments, and the CLI has no way to
pass ``seq_len``, which also sets the microbatch size (4 * seq_len tokens per
DP rank). This mirrors ``torchtitan/train.py::main()`` and only swaps the CLI
config load for an in-process one.

Launch it with torchrun directly (run_train.sh always goes through
torchtitan.train), from the repo root, inside the training venv. Verified on
4x L20 (10 steps, 9.6 GiB per GPU, ~2.5 s/step):

    PYTHONPATH=. CUDA_VISIBLE_DEVICES=4,5,6,7 SEQ_LEN=8192 FULL_AC=1 \
    torchrun --nproc_per_node=4 --rdzv_backend c10d --rdzv_endpoint="localhost:0" \
        --local-ranks-filter 0 --role rank --tee 3 scripts/debug_qwen3_0_6b.py

Environment:
    SEQ_LEN   context length (default 2048); the microbatch is 4 * SEQ_LEN tokens per DP rank
    STEPS     training steps (default: the recipe's 10)
    FULL_AC   set to 1 to recompute every transformer block (FullAC) instead of
              the recipe's SelectiveAC, which saves everything for a dense model
"""

import logging
import os

import torch

from torchtitan.observability import structured_logger as sl
from torchtitan.observability.logging import init_logger
from torchtitan.trainer import Trainer
from torchtitan_recipes.tests.models.qwen3 import qwen3_0_6b

logger = logging.getLogger(__name__)


def build_config() -> Trainer.Config:
    config = qwen3_0_6b(seq_len=int(os.environ.get("SEQ_LEN", "2048")))
    if "STEPS" in os.environ:
        config.training.steps = int(os.environ["STEPS"])
    if os.environ.get("FULL_AC") == "1":
        from torchtitan.distributed.activation_checkpoint import FullAC

        config.activation_checkpoint = FullAC.Config()
    return config


def main() -> None:
    init_logger()
    config = build_config()

    # NOTE: internal meta tooling relies on source="training".
    sl.init_structured_logger(
        source="training",
        output_dir=config.dump_folder,
        enable=config.debug.enable_structured_logging,
    )
    sl.log_trace_instant("structured_logger_started")

    trainer: Trainer | None = None
    try:
        trainer = config.build()
        trainer.train()
    except Exception:
        if trainer:
            trainer.close()
        raise
    else:
        trainer.close()
        if torch.distributed.is_initialized():
            with sl.log_trace_span("torch_distributed_teardown"):
                torch.distributed.destroy_process_group()
        logger.info("Process group destroyed")


if __name__ == "__main__":
    main()
