# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""朴素参考模型: 不用任何并行 / spmd_types, 在全局 batch 上训练, 用作数值基准.

与 TP 模型共用同一份初始权重(data.build_full_state), 逐步对比 loss.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from config import Config


class RefLM(nn.Module):
    def __init__(self, cfg: Config, state: dict[str, torch.Tensor]):
        super().__init__()
        self.vocab_size = cfg.vocab_size
        self.cfg = cfg
        self.embed = nn.Parameter(state["embed"].clone())
        for i in range(cfg.n_layers):
            for key in ("norm1", "qw", "qb", "kw", "kb", "vw", "vb", "ow", "ob",
                        "norm2", "up_w", "up_b", "down_w", "down_b"):
                setattr(self, f"l{i}_{key}", nn.Parameter(state[f"l{i}_{key}"].clone()))
        self.final_norm = nn.Parameter(state["final_norm"].clone())
        self.head_w = nn.Parameter(state["head_w"].clone())

    def forward(self, tokens: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        B, T = tokens.shape
        h = F.embedding(tokens, self.embed)
        for i in range(cfg.n_layers):
            p = lambda k: getattr(self, f"l{i}_{k}")
            x = F.rms_norm(h.float(), h.shape[-1:], p("norm1").float()).to(h.dtype)
            q = F.linear(x, p("qw"), p("qb")).view(B, T, cfg.n_heads, -1).transpose(1, 2)
            k = F.linear(x, p("kw"), p("kb")).view(B, T, cfg.n_heads, -1).transpose(1, 2)
            v = F.linear(x, p("vw"), p("vb")).view(B, T, cfg.n_heads, -1).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).reshape(B, T, -1)
            h = h + F.linear(a, p("ow"), p("ob"))
            x = F.rms_norm(h.float(), h.shape[-1:], p("norm2").float()).to(h.dtype)
            h = h + F.linear(F.gelu(F.linear(x, p("up_w"), p("up_b"))), p("down_w"), p("down_b"))
        h = F.rms_norm(h.float(), h.shape[-1:], self.final_norm.float()).to(h.dtype)
        logits = F.linear(h, self.head_w)
        logp = F.log_softmax(logits.view(-1, self.vocab_size), dim=-1)
        return -logp.gather(1, labels.view(-1, 1)).squeeze(1).mean()


def ref_step(model: RefLM, tokens, labels, lr: float) -> float:
    """参考模型的一步 SGD, 返回本步 loss."""
    loss = model(tokens, labels)
    model.zero_grad(set_to_none=True)
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            p.data -= lr * p.grad
    return loss.item()
