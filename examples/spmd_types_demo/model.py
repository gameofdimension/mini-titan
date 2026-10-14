# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""TP 版 mini dense LLM: 所有分布语义都用 spmd_types 的类型表达.

类型总览 (tp 轴, 无序列并行):
    激活进入 TP 区   I  --convert--> R --col线性--> S(-1) --row线性--> P --all_reduce--> I
    (每个 block 结束回到 I, 循环往复; dp 轴上激活始终是 S(0) 批维分片)
    embedding/lm_head 词表维切在 tp (S(0)): masked 查表/选择产生部分和 P,
    与 loss 统计量一起经 P -> I 归约 (词表并行 + loss 并行)
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

import spmd_types as spmd

from config import Config
from loss import cross_entropy_loss


def gather_tp_input(x: torch.Tensor) -> torch.Tensor:
    """TP 区入口: I -> R, forward 是 no-op, backward 做一次 all-reduce.

    列并行的各 rank 只算出激活梯度的一部分(经过自己的权重分片),
    类型系统在此处插入 backward 的 all-reduce 把部分和补全.
    (torchtitan 的 maybe_gather_tp_input 就是这个转换)
    """
    return spmd.convert(x, "tp", src=spmd.I, dst=spmd.R, expert_mode=True)


class ColwiseTPLinear(nn.Module):
    """列并行线性层: 权重 [d_out, d_in] 沿第 0 维切在 tp 轴.

    输入 {tp: R} -> 输出 {tp: S(-1)} (特征维被切成 tp 份), 无通信.
    输入需要先是 {tp: I} 再经 gather_tp_input 转成 R (见 TPAttention/TPMLP).
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias) if bias is not None else None
        spmd.assert_type(self.weight, {"dp": spmd.R, "tp": spmd.S(0)})
        if self.bias is not None:
            spmd.assert_type(self.bias, {"dp": spmd.R, "tp": spmd.S(0)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = spmd.assert_type(x, {"tp": spmd.R})
        y = F.linear(x, self.weight, self.bias)
        return spmd.assert_type(y, {"tp": spmd.S(-1)})


class RowwiseTPLinear(nn.Module):
    """行并行线性层: 权重 [d_out, d_in] 沿第 1 维切在 tp 轴.

    输入 {tp: S(-1)} -> 局部矩阵乘得到部分和 {tp: P} -> all_reduce -> {tp: I}.
    注意目的地是 I 而不是 R: TP 内各 rank 的损失相同, 梯度天然不变(I),
    因此 all_reduce 的 backward 是 no-op; 若写成 R, backward 会再 all_reduce
    一次, 把梯度放大 tp_size 倍. I/R 的区别正是为这种场景设计的.
    bias 用 convert(I, P) 变成一个"部分和", 在 reduce 之前加入, 恰好加一次.
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None):
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias) if bias is not None else None
        spmd.assert_type(self.weight, {"dp": spmd.R, "tp": spmd.S(1)})
        if self.bias is not None:
            spmd.assert_type(self.bias, {"dp": spmd.R, "tp": spmd.I})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = spmd.assert_type(x, {"dp": spmd.S(0), "tp": spmd.S(-1)})
        if self.bias is not None:
            # bias(I) -> P: 变成一个"部分和", 在 all_reduce 之前加入, 恰好加一次.
            bias = spmd.convert(
                self.bias, "tp", src=spmd.I, dst=spmd.P, expert_mode=True
            )
            # 局部计算部分和 (V x V + P). spmd_types 尚未内建 [V, V, P] -> P 的
            # 推理规则 (torchtitan 同样如此), 因此关掉检查, 在边界手动断言.
            with spmd.no_typecheck():
                y = F.linear(x, self.weight) + bias
            if spmd.is_type_checking():
                spmd.assert_type(y, {"dp": spmd.S(0), "tp": spmd.P})
        else:
            y = spmd.assert_type(
                F.linear(x, self.weight), {"dp": spmd.S(0), "tp": spmd.P}
            )
        y = spmd.redistribute(y, "tp", src=spmd.P, dst=spmd.I)  # all_reduce
        return spmd.assert_type(y, {"dp": spmd.S(0), "tp": spmd.I})


class TPAttention(nn.Module):
    """多头注意力的 TP 版: 每个 tp rank 持有 n_heads/tp 个完整的头.

    q/k/v 用列并行投影(按头切分), 输出投影用行并行求和.
    SDPA 核按头独立计算, 无法用全局类型表达, 因此包进 spmd.local():
    在其中类型检查降级为 local 模式, 出边界后再用 assert_type 恢复 S(-1).
    """

    def __init__(self, qw, qb, kw, kb, vw, vb, ow, ob, n_heads_tp, head_dim):
        super().__init__()
        self.q_proj = ColwiseTPLinear(qw, qb)
        self.k_proj = ColwiseTPLinear(kw, kb)
        self.v_proj = ColwiseTPLinear(vw, vb)
        self.out_proj = RowwiseTPLinear(ow, ob)
        self.n_heads_tp = n_heads_tp
        self.head_dim = head_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        # TP 区入口只转换一次: q/k/v 三个投影共享同一个转换
        x = gather_tp_input(x)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        with spmd.local():
            q = q.view(B, T, self.n_heads_tp, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_heads_tp, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_heads_tp, self.head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).reshape(B, T, -1)
        attn = spmd.assert_type(attn, {"dp": spmd.S(0), "tp": spmd.S(-1)})
        return self.out_proj(attn)


class TPMLP(nn.Module):
    """朴素 MLP: up 列并行 -> gelu -> down 行并行."""

    def __init__(self, up_w, up_b, down_w, down_b):
        super().__init__()
        self.up = ColwiseTPLinear(up_w, up_b)
        self.down = RowwiseTPLinear(down_w, down_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = gather_tp_input(x)
        return self.down(F.gelu(self.up(x)))


class RMSNorm(nn.Module):
    """复制权重上的 RMSNorm (norm 不参与 TP 切分); 激活保持 {tp: I}.

    复制权重标 I 而非 R: 它的梯度在 tp 各 rank 上天然相同(I 的语义).
    """

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight)
        spmd.assert_type(self.weight, {"dp": spmd.R, "tp": spmd.I})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.rms_norm(x, x.shape[-1:], self.weight)
        return spmd.assert_type(out, {"dp": spmd.S(0), "tp": spmd.I})


class Block(nn.Module):
    def __init__(self, attn: TPAttention, mlp: TPMLP, n1: torch.Tensor, n2: torch.Tensor):
        super().__init__()
        self.norm1 = RMSNorm(n1)
        self.attn = attn
        self.norm2 = RMSNorm(n2)
        self.mlp = mlp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))  # I + I -> I
        x = x + self.mlp(self.norm2(x))
        return spmd.assert_type(x, {"dp": spmd.S(0), "tp": spmd.I})


class VocabParallelEmbedding(nn.Module):
    """词表并行 embedding, 对齐 torchtitan models/common/embedding.py.

    权重 [vocab, dim] 沿第 0 维(词表维)切在 tp 轴; forward 内从 tp group
    现算本 rank 的词表段(支持不均匀切分, 上界取本地权重行数)。输入 token
    id 在各 rank 完整 {tp: I}; masked 查表后输出是全局 embedding 的部分和
    {tp: P} -> all_reduce -> {tp: I}. 权重显存 /tp.
    (torchtitan 把 P->I 表达为 ShardingConfig 的 out_src=P / out_dst=I,
    由其 Module 框架在模块边界插入; demo 无该框架, 写成显式 redistribute.)
    """

    def __init__(self, weight: torch.Tensor, vocab_size: int, tp_group):
        super().__init__()
        self.weight = nn.Parameter(weight)
        spmd.assert_type(self.weight, {"dp": spmd.R, "tp": spmd.S(0)})
        self.vocab_size = vocab_size
        self.tp_group = tp_group

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tp_group = self.tp_group
        if tp_group is None or dist.get_world_size(tp_group) == 1:
            h = F.embedding(tokens, self.weight)
            return spmd.assert_type(h, {"dp": spmd.S(0), "tp": spmd.I})
        # masked 查表是 rank 本地计算 (索引/掩码由 token 派生, 参与类型传播
        # 会被 I/V 混合检查拒绝), 作为黑盒区域处理, 边界断言部分和类型
        with spmd.no_typecheck():
            tp_size = dist.get_world_size(tp_group)
            offset = dist.get_rank(tp_group) * (
                (self.vocab_size + tp_size - 1) // tp_size
            )
            in_range = (tokens >= offset) & (
                tokens < offset + self.weight.shape[0]
            )
            local_input = (tokens - offset).clamp(0, self.weight.shape[0] - 1)
            emb = F.embedding(local_input, self.weight)
            emb = emb * in_range.unsqueeze(-1).to(emb.dtype)
        emb = spmd.assert_type(emb, {"dp": spmd.S(0), "tp": spmd.P})
        out = spmd.redistribute(emb, "tp", src=spmd.P, dst=spmd.I)  # all_reduce
        return spmd.assert_type(out, {"dp": spmd.S(0), "tp": spmd.I})


class MiniLM(nn.Module):
    """词表并行 lm_head + loss parallelism 的交叉熵.

    lm_head 权重 [vocab, dim] 沿词表维切在 tp 轴, 每 rank 只算自己段的
    logits {tp: S(-1)}; 入口与 torchtitan lm_head 的 ShardingConfig
    (in_dst: tp=R) 一致走 gather_tp_input。交叉熵调用 loss.py 的
    词表并行实现 (对齐 torchtitan components/loss.py): 不物化完整
    [B*T, vocab] 张量, 通信量 O(token 数) 而非 O(token 数 x vocab).
    """

    def __init__(self, cfg: Config, embed, blocks, final_norm, head_w, tp_group):
        super().__init__()
        self.embed = embed
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = RMSNorm(final_norm)
        self.head_w = nn.Parameter(head_w)
        spmd.assert_type(self.head_w, {"dp": spmd.R, "tp": spmd.S(0)})
        self.global_vocab_size = cfg.vocab_size
        self.tp_group = tp_group

    def forward(self, tokens: torch.Tensor, labels: torch.Tensor):
        h = self.embed(tokens)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        # lm_head 是列并行(词表维切分): 入口同样需要 I -> R 转换, 其 backward
        # 的 all_reduce 把各 rank 经自己词表段算出的部分 grad_h 求和
        h = gather_tp_input(h)
        logits = F.linear(h, self.head_w)
        logits = spmd.assert_type(logits, {"dp": spmd.S(0), "tp": spmd.S(-1)})

        # loss parallelism: sum reduction; token 维在 dp 上分片 -> 除以
        # token 数后每 rank 的 loss 是全局平均的部分和 {dp: P}
        loss_sum = cross_entropy_loss(
            logits.view(-1, logits.shape[-1]),
            labels.view(-1),
            tp_group=self.tp_group,
            global_vocab_size=self.global_vocab_size,
        )
        loss = loss_sum / labels.numel()
        return logits, spmd.assert_type(loss, {"dp": spmd.P, "tp": spmd.I})


def build_tp_model(cfg: Config, state: dict, mesh) -> MiniLM:
    """从全局初始权重构造 TP 模型: shard() 本地切片 + assert_type 标注类型."""
    tp_group = mesh.get_group("tp")
    tp = dist.get_world_size(tp_group)
    D = cfg.dim
    n_heads_tp = cfg.n_heads // tp
    head_dim = D // cfg.n_heads

    def tp_shard_dim0(t: torch.Tensor) -> torch.Tensor:
        # shard(R -> S(0)): 无通信, 每个 tp rank 保留自己那一块
        spmd.assert_type(t, {"dp": spmd.R, "tp": spmd.R})
        return spmd.shard(t, "tp", src=spmd.R, dst=spmd.S(0))

    def tp_shard_dim1(t: torch.Tensor) -> torch.Tensor:
        spmd.assert_type(t, {"dp": spmd.R, "tp": spmd.R})
        return spmd.shard(t, "tp", src=spmd.R, dst=spmd.S(1))

    def tp_replicated(t: torch.Tensor) -> torch.Tensor:
        # 行并行的 bias 不切分, 保持 {tp: I} (见 RowwiseTPLinear)
        return spmd.assert_type(t, {"dp": spmd.R, "tp": spmd.I})

    blocks = []
    for i in range(cfg.n_layers):
        p = f"l{i}_"
        attn = TPAttention(
            tp_shard_dim0(state[p + "qw"]), tp_shard_dim0(state[p + "qb"]),
            tp_shard_dim0(state[p + "kw"]), tp_shard_dim0(state[p + "kb"]),
            tp_shard_dim0(state[p + "vw"]), tp_shard_dim0(state[p + "vb"]),
            tp_shard_dim1(state[p + "ow"]), tp_replicated(state[p + "ob"]),
            n_heads_tp, head_dim,
        )
        mlp = TPMLP(
            tp_shard_dim0(state[p + "up_w"]), tp_shard_dim0(state[p + "up_b"]),
            tp_shard_dim1(state[p + "down_w"]), tp_replicated(state[p + "down_b"]),
        )
        blocks.append(Block(attn, mlp, state[p + "norm1"], state[p + "norm2"]))
    embed = VocabParallelEmbedding(
        tp_shard_dim0(state["embed"]), cfg.vocab_size, tp_group
    )
    return MiniLM(
        cfg, embed, blocks, state["final_norm"], tp_shard_dim0(state["head_w"]),
        tp_group,
    )
