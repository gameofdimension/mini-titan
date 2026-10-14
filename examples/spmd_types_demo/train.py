# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""训练侧工具: Zero-1 AdamW 优化器, typecheck 上下文, 类型打印."""

from __future__ import annotations

import contextlib

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

import spmd_types as spmd
from spmd_types.checker import typecheck


class Zero1AdamW:
    """Zero-1 (ZeRO stage 1) 优化器: 参数保持复制 {dp: R}, 优化器状态只存在于 dp 分片.

    数据流 (每步, 全部由类型转换表达):
      梯度 {dp: P} --reduce_scatter--> S(0)   每 rank 只拿自己参数切片的已归约梯度
      torch.optim.AdamW 原生更新切片视图      原地写穿参数存储, 状态 shape=切片 (显存 /dp_size)
      参数 {dp: S(0)} --all_gather--> R       回填完整副本, 供下一步 forward

    实现要点: p.data[lo:hi] 切片视图 (requires_grad=False, 是 leaf tensor),
    torch.optim 原生接受; 把 reduce-scatter 后的梯度赋给视图的 .grad 即可.

    另一种等价实现: 梯度先 all-reduce (P -> R) 得到完整归约梯度, 再本地 chunk
    出自己那一份. 数值结果相同, 但 all-reduce 通信量约为 reduce-scatter 的
    两倍, 且每个 rank 都会物化完整梯度; reduce-scatter 是 Zero-1 的惯用形态.

    注: 切片视图共享参数 dtype (本 demo 全 fp32). 生产级混合精度 Zero-1
    (如 DeepSpeed) 会把 fp32 master 权重放进分片状态, 这里为教学从简.

    _dp_bare_note: 参数 all-gather 这一步刻意用裸 ``torch.distributed``
    (同步语义) 而不是 ``spmd.redistribute``: torch 2.14.1/NCCL 2.30.7 的
    异步集合通信路径上, world-1/微小高频形态的 all_gather 会偶发把一段
    512B~1KB 的陈旧内存写进通信结果, 破坏 run-to-run 一致性. 交叉 A/B
    (两臂 rs 均走 spmd, 交替运行共享机器状态, dp1xtp4+负载): spmd ag
    13/13 FAIL, dist 同步 ag 6/6 PASS —— 毒性点唯一在 ag, rs 清白.
    因此 rs 与 loss 汇总的 all_reduce 都走 spmd; 仅 ag 用裸 dist,
    类型语义在边界表达 (``assert_type {dp: R}``). 待上游修复后可换回
    ``spmd.redistribute``.
    """

    def __init__(
        self,
        model: nn.Module,
        mesh: DeviceMesh,
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        backfill: str = "dist",
    ):
        # backfill: 第三步参数回填 all-gather 的发起方式.
        #   "dist" (默认): 裸 dist 同步 —— 规避上游异步 all_gather 的污染;
        #   "spmd": spmd 异步 —— 复现上游 bug / 修复后验证用.
        assert backfill in ("dist", "spmd")
        self.backfill = backfill
        dp_pg = mesh.get_group("dp")
        self.dp_pg = dp_pg
        self.mesh = mesh
        self.dp_rank = dist.get_rank(dp_pg)
        self.dp_size = dist.get_world_size(dp_pg)
        self.shards: list[tuple[nn.Parameter, torch.Tensor]] = []
        views: list[torch.Tensor] = []
        for p in model.parameters():
            assert p.shape[0] % self.dp_size == 0, (
                f"参数 shape {tuple(p.shape)} 的第 0 维需能被 dp={self.dp_size} 整除"
            )
            n = p.shape[0] // self.dp_size
            view = p.data[self.dp_rank * n : (self.dp_rank + 1) * n]
            spmd.assert_type(view, {"dp": spmd.S(0)})
            self.shards.append((p, view))
            views.append(view)
        # 优化器状态 (exp_avg/exp_avg_sq) 按视图 shape 分配 -> 天然分片
        self.opt = torch.optim.AdamW(
            views, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )

    def step(self) -> None:
        # 1) 梯度 reduce-scatter: 每 rank 得到自己切片的全局归约梯度.
        #    R 参数的梯度在数学上是部分和(P): 各 rank 的 microbatch 不同.
        #    开着 typecheck 时 backward 会自动标好; 关闭时这条 assert 补上.
        tp_group = self.mesh.get_group("tp")
        tp_gt1 = dist.get_world_size(tp_group) > 1
        for p, view in self.shards:
            g = p.grad.contiguous()
            spmd.assert_type(g, {"dp": spmd.P})
            # 序列并行: 复制参数(标 {tp: R}, 如 RMSNorm 权重)作用在序列分片
            # 上, 每个 tp rank 只算出自己分片那份的部分和梯度, 必须先跨 tp
            # 归约 (R 的梯度按定义是 P; torchtitan 由 DTensor/FSDP 的梯度
            # 机制完成同一件事). 非 SP 时此类参数标 I, 梯度天然相同, 跳过.
            if tp_gt1 and spmd.maybe_get_axis_local_type(p, "tp") is spmd.R:
                g = spmd.redistribute(g, "tp", src=spmd.P, dst=spmd.I)
            # reduce-scatter 走 spmd (异步). 交叉 A/B 对照证明 rs 清白:
            # 同负载同条件下 spmd rs + dist ag 6/6 PASS, 而 spmd rs +
            # spmd ag 13/13 FAIL —— 毒性点唯一在第三步 all-gather.
            view.grad = spmd.redistribute(g, "dp", src=spmd.P, dst=spmd.S(0))
            p.grad = None  # 避免下一步 backward 累加
        # 2) 原生 AdamW 只更新各 rank 的参数切片 (原地写穿到参数存储)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        # 3) all-gather 更新后的参数切片, 回填成完整复制副本.
        #    交叉 A/B 判定这是唯一毒性点 (spmd/异步 ag: dp1xtp4+负载
        #    13/13 FAIL; dist 同步 ag: 6/6 PASS, 两臂 rs 均为 spmd).
        #    默认 dist 规避; --backfill spmd 供复现/修复验证. 见 _dp_bare_note.
        with torch.no_grad():
            for p, view in self.shards:
                if self.backfill == "spmd":
                    p_full = spmd.redistribute(
                        view, "dp", src=spmd.S(0), dst=spmd.R
                    )
                else:
                    p_full = torch.empty(
                        view.shape[0] * self.dp_size, *view.shape[1:],
                        dtype=view.dtype, device=view.device,
                    )
                    dist.all_gather_into_tensor(
                        p_full, view, group=self.dp_pg
                    )
                    p_full = spmd.assert_type(p_full, {"dp": spmd.R})
                p.data.copy_(p_full)


class DDPAdamW:
    """DDP 形态优化器: 梯度 all_reduce (P -> R) 到完整梯度, 整参数 AdamW.

    与 Zero1AdamW 的唯一差别是通信形态: 只有 all_reduce, 没有
    reduce-scatter / all-gather. 全部通信由 spmd_types 接管且保持异步.

    为什么保留这个形态 (2026-10 排查结论, 详见 README 环境说明):
    torch 2.14.1 / NCCL 2.30.7 的异步集合通信对"微小高频的 rs/ag"
    (Zero-1 逐参数形态) 存在偶发内存污染, 而 all_reduce 的异步路径
    经重火力负载 88/88 验证安全 (含 --sp). 在上游修复前, 需要保持
    spmd 全接管 + 异步时, 用本类替代 Zero1AdamW; 代价是优化器状态
    不分片, 显存回到 DDP 水平.
    """

    def __init__(
        self,
        model: nn.Module,
        mesh: DeviceMesh,
        *,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.mesh = mesh
        self.params = list(model.parameters())
        self.opt = torch.optim.AdamW(
            self.params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )

    def step(self) -> None:
        tp_group = self.mesh.get_group("tp")
        tp_gt1 = dist.get_world_size(tp_group) > 1
        for p in self.params:
            g = p.grad.contiguous()
            spmd.assert_type(g, {"dp": spmd.P})
            # 序列并行: 复制参数({tp: R}, 如 norm 权重)作用在序列分片上,
            # 梯度是 tp 部分和, 先跨 tp 归约 (与 Zero1AdamW 同)
            if tp_gt1 and spmd.maybe_get_axis_local_type(p, "tp") is spmd.R:
                g = spmd.redistribute(g, "tp", src=spmd.P, dst=spmd.I)
            # DDP: 梯度 all_reduce 到 R, 每 rank 拿到完整归约梯度
            p.grad = spmd.redistribute(g, "dp", src=spmd.P, dst=spmd.R)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)


@contextlib.contextmanager
def maybe_typecheck(mode: str):
    """按命令行参数启用运行期类型检查.

    local : 只跟踪 per-axis 本地类型 (R/I/V/P), 默认;
    off   : 完全关闭 (assert_type 等标注仍然生效, 只是不再检查算子).
    """
    if mode == "off":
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
