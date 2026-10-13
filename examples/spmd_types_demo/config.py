# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""mini dense LLM 的超参 (需满足整除约束)."""

from __future__ import annotations


class Config:
    vocab_size = 256
    dim = 64  # 需被 n_heads 和 tp 整除
    n_layers = 2
    n_heads = 4  # 需被 tp 整除
    seq_len = 64
    global_batch = 8  # 需被 dp 整除
    lr = 0.5
    seed = 1234
