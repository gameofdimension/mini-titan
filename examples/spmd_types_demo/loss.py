# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""词表并行交叉熵 (loss parallelism), 对齐 torchtitan components/loss.py.

torchtitan 的 _LossParallelCrossEntropy 是显式 autograd.Function (替代
DTensor 的 loss_parallel() 上下文管理器), 使 SPMD 代码直接操作本地张量与
进程组:
  - 前向: 三次 TP all-reduce (max 数值稳定 / shifted sumexp / masked
    label-logprob 归约), 支持不均匀词表切分与 IGNORE_INDEX;
  - 反向: 融合的解析梯度 (softmax - one_hot) * 上游梯度, 零通信;
  - spmd_typecheck 静态钩子声明类型契约: logits S(-1)@tp, labels I@tp
    -> 结果 I@tp (非 tp 轴从 logits 透传).

与 torchtitan 的差异: demo 全程 float64 训练, 省略了 bf16->fp32 上转.

用法: cross_entropy_loss(logits.view(-1, V_local), labels.view(-1),
                          global_vocab_size=V); tp=1 时自动退化为普通
F.cross_entropy.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn.functional as F

import spmd_types as spmd

# PyTorch 交叉熵默认的忽略索引
IGNORE_INDEX = -100


def cross_entropy_loss(
    pred: torch.Tensor,
    labels: torch.Tensor,
    *,
    tp_group: dist.ProcessGroup | None,
    global_vocab_size: int | None = None,
    reduction: Literal["sum", "none"] = "sum",
) -> torch.Tensor:
    """交叉熵: tp>1 时走词表并行路径, pred 最后一维是本 rank 的词表段.

    torchtitan 从 ambient ParallelismContext 取 tp group, demo 显式传入.
    """
    if tp_group is not None and dist.get_world_size(tp_group) > 1:
        if global_vocab_size is None:
            raise ValueError(
                "vocab-parallel cross-entropy 需要 global_vocab_size"
            )
        return _LossParallelCrossEntropy.apply(
            pred, labels, tp_group, global_vocab_size, reduction
        )

    return F.cross_entropy(
        pred, labels, reduction=reduction, ignore_index=IGNORE_INDEX
    )


class _LossParallelCrossEntropy(torch.autograd.Function):
    """本地 ``[T, V_local]`` logits 上的词表并行交叉熵.

    前向用三次 TP all-reduce 聚合分布式 softmax 的中间量; 反向是融合的
    (NLL + log-softmax) 梯度, 无任何集合通信. 输入输出都是普通张量.
    """

    @staticmethod
    def spmd_typecheck(
        result: torch.Tensor,
        *,
        logits: torch.Tensor,
        labels: torch.Tensor,
        tp_group: dist.ProcessGroup,
    ) -> None:
        """SPMD 类型契约: logits S(-1)@TP, labels I@TP -> 结果 I@TP."""
        spmd.assert_type(logits, {tp_group: spmd.S(logits.dim() - 1)})
        spmd.assert_type(labels, {tp_group: spmd.I})
        spmd.assert_local_type_like(result, logits, {tp_group: spmd.I})

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        labels: torch.Tensor,
        tp_group: dist.ProcessGroup,
        global_vocab_size: int,
        reduction: str = "sum",
    ) -> torch.Tensor:
        """从词表分片精确计算 CE.

        reduction="sum" 返回求和后的标量损失; "none" 返回逐 token NLL [T].
        """
        # 本 rank 词表段边界 (支持不均匀切分: 最后一个 rank 可能更少)
        tp_world_size = dist.get_world_size(tp_group)
        tp_rank = dist.get_rank(tp_group)
        chunk_size = (global_vocab_size + tp_world_size - 1) // tp_world_size
        vocab_start = min(global_vocab_size, chunk_size * tp_rank)
        vocab_end = min(global_vocab_size, vocab_start + chunk_size)
        local_vocab_size = max(0, vocab_end - vocab_start)
        if logits.shape[-1] != local_vocab_size:
            raise ValueError(
                f"期望本地词表段 {local_vocab_size} (global {global_vocab_size}), "
                f"得到 {logits.shape[-1]}"
            )
        if local_vocab_size == 0:
            raise ValueError("不支持空的词表分片")

        torch._assert_async(
            torch.all(
                (labels == IGNORE_INDEX)
                | ((labels >= 0) & (labels < global_vocab_size))
            ),
            f"labels 必须是 {IGNORE_INDEX} 或 [0, {global_vocab_size}) 内的值",
        )

        # all-reduce max: 数值稳定的分布式 log-softmax
        local_max = torch.amax(logits, dim=-1, keepdim=True)
        local_max = funcol.all_reduce(
            local_max, reduceOp=dist.ReduceOp.MAX.name, group=tp_group
        )

        # all-reduce sum: 平移后的全局 softmax 分母
        shifted = logits - local_max
        shifted_sumexp = torch.sum(torch.exp(shifted), dim=-1, keepdim=True)
        shifted_sumexp = funcol.all_reduce(
            shifted_sumexp, reduceOp=dist.ReduceOp.SUM.name, group=tp_group
        )
        log_probs = shifted - torch.log(shifted_sumexp)

        # mask 掉不在本词表段的 label; 下面的 TP all-reduce 选出持有
        # 目标 token 的那个 rank 的 log 概率
        safe_labels = torch.where(labels != IGNORE_INDEX, labels, 0)
        out_of_range = (safe_labels < vocab_start) | (
            safe_labels >= vocab_start + local_vocab_size
        )
        local_labels = safe_labels - vocab_start
        local_labels[out_of_range] = 0

        local_result = torch.gather(log_probs, -1, local_labels.unsqueeze(-1))
        local_result[out_of_range.unsqueeze(-1)] = 0
        local_result = funcol.all_reduce(
            local_result, reduceOp=dist.ReduceOp.SUM.name, group=tp_group
        )

        # 逐 token NLL, 忽略 label 置零
        result = -local_result.squeeze(-1)
        result = torch.where(labels != IGNORE_INDEX, result, 0)

        # 保存本地分片的 log 概率供融合 backward 使用
        ctx.save_for_backward(log_probs, labels)
        ctx.vocab_start = vocab_start
        ctx.local_vocab_size = local_vocab_size
        ctx.reduction = reduction
        if reduction == "none":
            return result
        return result.sum()

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        """融合 CE 反向: grad_logits = (softmax - one_hot) * 上游梯度."""
        log_probs, labels = ctx.saved_tensors
        safe_labels = torch.where(labels != IGNORE_INDEX, labels, 0)
        out_of_range = (safe_labels < ctx.vocab_start) | (
            safe_labels >= ctx.vocab_start + ctx.local_vocab_size
        )
        local_labels = safe_labels - ctx.vocab_start
        local_labels[out_of_range] = 0

        grad_input = torch.zeros_like(log_probs)
        row_idx = torch.arange(local_labels.shape[0], device=local_labels.device)
        grad_update = out_of_range.to(grad_input.dtype) - 1.0  # 段内 -1, 段外 0
        grad_input[row_idx, local_labels] = grad_update

        # reduction="none" 的上游梯度是逐 token [T], unsqueeze 到 [T, 1]
        # 在本地词表维上广播; "sum" 的标量梯度直接广播
        if ctx.reduction == "none":
            grad_output = grad_output.unsqueeze(-1)
        grad_output = torch.where(
            (labels != IGNORE_INDEX).unsqueeze(-1), grad_output, 0
        )
        grad_logits = (grad_input + torch.exp(log_probs)) * grad_output
        return grad_logits, None, None, None, None
