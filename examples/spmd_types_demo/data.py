# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""确定性初始化与合成数据.

所有 rank 用相同种子构造完全一致的"全局"初始权重和同一份全局 batch,
这是后续一切 ground truth 对比的前提.
"""

from __future__ import annotations

import torch

from config import Config


def build_full_state(cfg: Config, device: torch.device) -> dict[str, torch.Tensor]:
    """用固定种子的 CPU 生成器构造全局(未切分)初始权重."""
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
    D, V = cfg.dim, cfg.vocab_size

    def init(*shape, fan_in: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) / (fan_in**0.5)).to(
            device=device, dtype=cfg.dtype
        )

    state: dict[str, torch.Tensor] = {}
    state["embed"] = init(V, D, fan_in=D)
    for i in range(cfg.n_layers):
        state[f"l{i}_norm1"] = torch.ones(D, dtype=cfg.dtype, device=device)
        state[f"l{i}_qw"] = init(D, D, fan_in=D)
        state[f"l{i}_qb"] = torch.zeros(D, dtype=cfg.dtype, device=device)
        state[f"l{i}_kw"] = init(D, D, fan_in=D)
        state[f"l{i}_kb"] = torch.zeros(D, dtype=cfg.dtype, device=device)
        state[f"l{i}_vw"] = init(D, D, fan_in=D)
        state[f"l{i}_vb"] = torch.zeros(D, dtype=cfg.dtype, device=device)
        state[f"l{i}_ow"] = init(D, D, fan_in=D)
        state[f"l{i}_ob"] = torch.zeros(D, dtype=cfg.dtype, device=device)
        state[f"l{i}_norm2"] = torch.ones(D, dtype=cfg.dtype, device=device)
        state[f"l{i}_up_w"] = init(4 * D, D, fan_in=D)
        state[f"l{i}_up_b"] = torch.zeros(4 * D, dtype=cfg.dtype, device=device)
        state[f"l{i}_down_w"] = init(D, 4 * D, fan_in=4 * D)
        state[f"l{i}_down_b"] = torch.zeros(D, dtype=cfg.dtype, device=device)
    state["final_norm"] = torch.ones(D, dtype=cfg.dtype, device=device)
    state["head_w"] = init(V, D, fan_in=D)
    return state


def synth_batch(cfg: Config, device: torch.device, step: int):
    """合成输入: 随机起点 + 逐步 +1 (mod vocab) 的可学习规律.

    种子含 step: 每步生成一份新数据, 但所有 rank (以及 ground truth 运行)
    在同一步拿到的是同一份全局 batch. 返回 (tokens, labels), labels 是
    tokens 左移一位的下一 token.
    """
    g = torch.Generator(device="cpu").manual_seed(cfg.seed + 1 + step)
    starts = torch.randint(cfg.vocab_size, (cfg.global_batch, 1), generator=g)
    steps = torch.arange(cfg.seq_len).expand(cfg.global_batch, cfg.seq_len)
    tokens = ((starts + steps) % cfg.vocab_size).to(device)
    labels = torch.roll(tokens, -1, dims=1).contiguous()
    return tokens.contiguous(), labels
