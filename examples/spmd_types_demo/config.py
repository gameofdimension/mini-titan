# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""mini dense LLM 的超参 (需满足整除约束)."""

from __future__ import annotations


class Config:
    vocab_size = 10240
    dim = 256  # 需被 n_heads 和 tp 整除
    n_layers = 8
    n_heads = 16  # 需被 tp 整除
    seq_len = 1024
    global_batch = 32  # 需被 dp 整除
    lr = 1e-4
    seed = 1234
