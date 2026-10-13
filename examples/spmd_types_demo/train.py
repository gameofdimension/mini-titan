# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""训练侧工具: Zero-1 优化器步, typecheck 上下文, 类型打印."""

from __future__ import annotations

import contextlib

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

import spmd_types as spmd
from spmd_types.checker import typecheck


def zero1_step(model: nn.Module, lr: float, mesh: DeviceMesh) -> None:
    """Zero-1 优化器步 (参数 R 为源), 全部由类型转换表达:

      梯度   {dp: P}                      -- 各 rank 对不同 microbatch 的部分和
      P   --reduce_scatter-->  S(0)        -- redistribute(P, S(0)), 梯度分片
      只更新本地参数分片 (优化器状态也只存在于分片上)
      S(0) --all_gather-->  R              -- redistribute(S(0), R), 参数回填副本
    """
    dp_pg = mesh.get_group("dp")
    dp_rank = dist.get_rank(dp_pg)
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad.contiguous()
        # R 参数的梯度在数学上是部分和(P): 各 rank 的 microbatch 不同.
        # 开着 typecheck 时 backward 会自动标好; 关闭时这条 assert 补上.
        spmd.assert_type(g, {"dp": spmd.P})
        g_shard = spmd.redistribute(g, "dp", src=spmd.P, dst=spmd.S(0))
        n = g_shard.shape[0]
        lo = dp_rank * n
        with torch.no_grad():
            p.data[lo : lo + n] -= lr * g_shard
            p_shard = spmd.assert_type(p.data[lo : lo + n], {"dp": spmd.S(0)})
            p_full = spmd.redistribute(p_shard, "dp", src=spmd.S(0), dst=spmd.R)
            p.data.copy_(p_full)
        p.grad = None


@contextlib.contextmanager
def maybe_typecheck(mode: str):
    """按命令行参数启用运行期类型检查.

    local : 只跟踪 per-axis 本地类型 (R/I/V/P), 默认;
    global: 全局模式, 每个 V 轴都要求有 PartitionSpec (S(dim) 语法糖自动带上);
    off   : 完全关闭 (assert_type 等标注仍然生效, 只是不再检查算子).
    """
    if mode == "off":
        yield
    elif mode == "global":
        with typecheck(local=False):
            yield
    else:
        with typecheck(local=True):
            yield


def fmt_type(t: torch.Tensor) -> str:
    """把张量上的 SPMD 类型格式化成可读形式, 用于演示输出."""
    if not spmd.has_local_type(t):
        return "untyped"
    types = spmd.get_local_type(t)
    if not types:
        return "(空: 单例 mesh 轴不携带分布信息, 已被省略)"
    return " ".join(
        f"{getattr(ax, 'name', ax)}:{v.name if hasattr(v, 'name') else v}"
        for ax, v in types.items()
    )
