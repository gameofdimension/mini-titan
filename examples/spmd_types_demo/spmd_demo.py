# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""spmd_types 学习 demo 入口: mini dense LLM 的 Zero-1 数据并行 + 张量并行训练.

并行方案: Zero-1 数据并行 (dp) + Megatron 式张量并行 (tp), 如 4 卡 = dp2 x tp2.
ground truth: demo 自身以 --dp 1 --tp 1 运行即是单机版(全部通信退化为 no-op),
先 --save-losses 保存其 loss 轨迹, 多卡运行时 --expect-losses 逐步对比.
概念讲解见同目录 README.md; 模型实现见 model.py.

用法 (在仓库根目录):
    # 单卡 ground truth (demo 自身退化为单 GPU 训练)
    torchrun --nproc_per_node 1 examples/spmd_types_demo/spmd_demo.py \
        --dp 1 --tp 1 --save-losses /tmp/gt.json
    # 4 卡 dp2 x tp2, 与单卡 ground truth 逐步对比 (默认 local 类型检查)
    torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py \
        --expect-losses /tmp/gt.json
    # 序列并行 / DDP 形态优化器 / Zero-1 回填 ag 开关 (详见 README)
    ... --sp | --opt ddp | --backfill spmd
    # 回归验证: GT 自检 + 拓扑矩阵 soak + run-to-run 一致性
    examples/spmd_types_demo/verify.sh --quick
"""

from __future__ import annotations

import argparse
import json
import os

# 必须在首个 cuBLAS 调用前设置, 否则 cuBLAS 可能选择非确定性算法
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

import spmd_types as spmd

from config import Config
from data import build_full_state, synth_batch
from model import build_tp_model
from train import DDPAdamW, Zero1AdamW, fmt_type, maybe_typecheck


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--typecheck", choices=["local", "off"], default="local")
    parser.add_argument(
        "--backfill", choices=["dist", "spmd"], default="dist",
        help="Zero-1 第三步参数回填 all-gather 的发起方式: dist=裸 dist 同步"
             "(默认, 规避上游异步 all_gather 污染); spmd=spmd 异步 (复现"
             "上游 bug / 修复后验证用, dp1xtp4 高负载下大概率 FAIL)",
    )
    parser.add_argument(
        "--opt", choices=["zero1", "ddp"], default="zero1",
        help="优化器通信形态: zero1 = 梯度 rs + 参数 ag (传输走裸 dist, 见 "
             "train.py); ddp = 梯度 all_reduce, spmd 全接管异步 (对上游 "
             "rs/ag 异步 bug 免疫, 代价是优化器状态不分片)",
    )
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument(
        "--sp", action="store_true",
        help="开启序列并行: 残差流沿 token 维切在 tp (需 tp > 1)",
    )
    parser.add_argument("--save-losses", help="把逐步 loss 轨迹存为 JSON (用作 ground truth)")
    parser.add_argument(
        "--expect-losses",
        help="加载 ground truth JSON 并逐步对比 (单 GPU 版本保存的轨迹)",
    )
    args = parser.parse_args()

    GT_TOL = 1e-8  # float64 下集合通信求和顺序差异 ~1e-16, 留足余量
    gt_losses = None
    if args.expect_losses:
        with open(args.expect_losses) as f:
            gt_losses = json.load(f)["dist_losses"]
        assert len(gt_losses) == args.steps, (
            f"ground truth 有 {len(gt_losses)} 步, 本次运行 {args.steps} 步, 无法对比"
        )

    assert "dev" not in torch.__version__, (
        f"当前 torch {torch.__version__} 是 nightly 版本, 本 demo 只在正式版 "
        "torch 上验证过 (2.14.1/NCCL 2.30.7 的 funcol 存在跨进程组 "
        "all_gather x all_reduce 的偶发内存污染, 优化器传输已改裸 dist 绕开, "
        "见 README 环境说明)."
    )
    dist.init_process_group(backend="nccl")
    # CUDA 上部分内核默认非确定(如 embedding 反向的 atomicAdd 累加顺序).
    # 这些 ~1e-16 的运行间噪声会被 AdamW 的归一化更新放大成 O(lr) 的随机
    # 步长, 偶发性破坏 ground truth 对比 (实测 5 次里 1 次). 开启确定性内核
    # 后逐位稳定; warn_only=True 允许个别无确定性实现的算子回退并告警.
    torch.use_deterministic_algorithms(True, warn_only=True)
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    cfg = Config()

    assert args.dp * args.tp == dist.get_world_size(), "world_size 必须等于 dp*tp"
    assert not args.sp or args.tp > 1, "序列并行(--sp)需要 tp > 1"
    mesh = init_device_mesh("cuda", (args.dp, args.tp), mesh_dim_names=("dp", "tp"))
    dp_size, tp_size = args.dp, args.tp

    if rank == 0:
        print(f"[demo] mesh: dp={dp_size} x tp={tp_size}, typecheck={args.typecheck}, "
              f"sp={args.sp}, opt={args.opt}"
              + (f", backfill={args.backfill}" if args.opt == "zero1" else ""))
        print(f"[demo] 模型: dim={cfg.dim} layers={cfg.n_layers} heads={cfg.n_heads} "
              f"vocab={cfg.vocab_size} | 全局 batch={cfg.global_batch} seq={cfg.seq_len}")

    # set_current_mesh: 此后 "dp"/"tp" 字符串可以在任何 API 中解析为对应轴
    with spmd.set_current_mesh(mesh):
        # 相同种子 -> 每个 rank 都有完全一致的初始权重
        state = build_full_state(cfg, device)
        model = build_tp_model(cfg, state, mesh, args.sp)
        if args.opt == "ddp":
            optimizer = DDPAdamW(model, mesh, lr=cfg.lr)
        else:
            optimizer = Zero1AdamW(
                model, mesh, lr=cfg.lr, backfill=args.backfill
            )

        b_local = cfg.global_batch // dp_size
        dp_rank = mesh["dp"].get_local_rank()
        sl = slice(dp_rank * b_local, (dp_rank + 1) * b_local)

        if rank == 0:
            for name, p in list(model.named_parameters())[:4]:
                print(f"[types] 参数 {name:24s}: {fmt_type(p)}  shape={tuple(p.shape)}")

        dist_losses: list[float] = []
        for step in range(args.steps):
            # 每步生成新数据; 种子含 step, 所有 rank (以及 ground truth 运行)
            # 在同一步拿到的都是同一份全局 batch
            tokens, labels = synth_batch(cfg, device, step)
            # 每个 dp rank 取自己的 microbatch: 批维沿 dp 切分 -> {dp: S(0)};
            # tp 轴上各 rank 输入相同 -> {tp: I}
            tokens_in = spmd.assert_type(tokens[sl].clone(), {"dp": spmd.S(0), "tp": spmd.I})
            labels_in = spmd.assert_type(labels[sl].clone(), {"dp": spmd.S(0), "tp": spmd.I})
            with maybe_typecheck(args.typecheck):
                logits, loss = model(tokens_in, labels_in)
            if rank == 0 and step == 0:
                print(f"[types] 输入 tokens : {fmt_type(tokens_in)}  shape={tuple(tokens_in.shape)}")
                print(f"[types] logits     : {fmt_type(logits)}  shape={tuple(logits.shape)}")
                print(f"[types] loss       : {fmt_type(loss)}  (dp 上的部分和)")
            with spmd.no_typecheck():  # 与 torchtitan 一致: backward 区间关闭检查
                (loss / dp_size).backward()  # 除以 dp: 梯度等于全局平均损失的梯度
            optimizer.step()  # Zero-1: 梯度 reduce-scatter + 分片 AdamW + 参数 all-gather

            # 分布式 loss = 各 rank 部分和 all_reduce (P -> R) 再除以 dp.
            # all_reduce 的异步路径经重火力负载验证安全(见 README 环境说明
            # 的 --opt ddp 88/88), 因此这里保持 spmd 发起.
            avg_loss = spmd.redistribute(
                loss.detach() / dp_size, "dp", src=spmd.P, dst=spmd.R
            ).item()
            dist_losses.append(avg_loss)
            if rank == 0:
                gt_str = (
                    f"  gt loss={gt_losses[step]:.6f}"
                    if gt_losses is not None
                    else ""
                )
                diff_str = (
                    f"  |diff|={abs(avg_loss - gt_losses[step]):.2e}"
                    if gt_losses is not None
                    else ""
                )
                print(f"[step {step}] dist loss={avg_loss:.6f}{gt_str}{diff_str}")

        # ---- ground truth 对比/保存 (只在 rank0 写文件; 对比各 rank 一致) ----
        if gt_losses is not None:
            max_diff = max(abs(a - b) for a, b in zip(dist_losses, gt_losses))
            status = "PASS" if max_diff <= GT_TOL else "FAIL"
            if rank == 0:
                print(
                    f"[verify] vs 单GPU ground truth: max|diff|={max_diff:.2e} "
                    f"(tol={GT_TOL:.0e}) {status}"
                )
            assert max_diff <= GT_TOL, f"与单 GPU ground truth 偏差过大: {max_diff}"
        if args.save_losses and rank == 0:
            with open(args.save_losses, "w") as f:
                json.dump({"dist_losses": dist_losses}, f, indent=2)
            print(f"[verify] loss 轨迹已保存到 {args.save_losses}")

    if rank == 0:
        print("[demo] done")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
