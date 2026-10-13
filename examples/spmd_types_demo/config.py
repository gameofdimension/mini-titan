# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""mini dense LLM 的超参 (需满足整除约束)."""

from __future__ import annotations

import torch


class Config:
    vocab_size = 10240
    dim = 256  # 需被 n_heads 和 tp 整除
    n_layers = 8
    n_heads = 16  # 需被 tp 整除
    # float64 下 SDPA 只有 math 后端 (flash/mem-efficient 仅支持半精度),
    # 注意力矩阵 O(T^2) 会被物化保存, seq 需保持适中以控制显存.
    seq_len = 256
    global_batch = 32  # 需被 dp 整除
    lr = 1e-4
    seed = 1234

    # 验证必须在 float64 下进行: fp32 时, 跨拓扑的集合通信归约顺序差异会给梯度
    # 带来 ~1e-7 的重结合噪声, 而 AdamW 的 m/(sqrt(v)+eps) 在真实梯度同样微小的
    # 分量上近似 sign(g), 会把噪声放大成 O(lr) 的随机步长, 与单卡 ground truth
    # 的 loss 对比会被破坏. float64 把重结合噪声压到 ~1e-16.
    # (配合入口处的 torch.use_deterministic_algorithms: 那解决的是另一种噪声
    #  来源 -- CUDA 非确定性内核的运行间差异, 同样会被 AdamW 放大.)
    dtype = torch.float64
