# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: BSD-3-Clause

"""spmd_types 学习 demo 入口: mini dense LLM 的 Zero-1 数据并行 + 张量并行训练.

并行方案: Zero-1 数据并行 (dp) + Megatron 式张量并行 (tp), 如 4 卡 = dp2 x tp2.
概念讲解见同目录 README.md; 模型实现见 model.py, 参考模型见 reference.py.

用法 (在仓库根目录):
    # 单卡 ground truth (demo 自身退化为单 GPU 训练)
    torchrun --nproc_per_node 1 examples/spmd_types_demo/spmd_demo.py \
        --dp 1 --tp 1 --save-losses /tmp/gt.json
    # 4 卡 dp2 x tp2, 与单卡 ground truth 逐步对比 (默认 local 类型检查)
    torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py \
        --expect-losses /tmp/gt.json
"""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

import spmd_types as spmd

from config import Config
from data import build_full_state, synth_batch
from model import build_tp_model
from reference import RefLM, ref_step
from train import fmt_type, maybe_typecheck, zero1_step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--typecheck", choices=["local", "global", "off"], default="local")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--tp", type=int, default=2)
    parser.add_argument("--save-losses", help="把逐步 loss 轨迹存为 JSON (用作 ground truth)")
    parser.add_argument(
        "--expect-losses",
        help="加载 ground truth JSON 并逐步对比 (单 GPU 版本保存的轨迹)",
    )
    args = parser.parse_args()

    GT_TOL = 1e-4  # fp32 下集合通信求和顺序差异的余量
    gt_losses = None
    if args.expect_losses:
        with open(args.expect_losses) as f:
            gt_losses = json.load(f)["dist_losses"]
        assert len(gt_losses) == args.steps, (
            f"ground truth 有 {len(gt_losses)} 步, 本次运行 {args.steps} 步, 无法对比"
        )

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    cfg = Config()

    assert args.dp * args.tp == dist.get_world_size(), "world_size 必须等于 dp*tp"
    mesh = init_device_mesh("cuda", (args.dp, args.tp), mesh_dim_names=("dp", "tp"))
    dp_size, tp_size = args.dp, args.tp

    if rank == 0:
        print(f"[demo] mesh: dp={dp_size} x tp={tp_size}, typecheck={args.typecheck}")
        print(f"[demo] 模型: dim={cfg.dim} layers={cfg.n_layers} heads={cfg.n_heads} "
              f"vocab={cfg.vocab_size} | 全局 batch={cfg.global_batch} seq={cfg.seq_len}")

    # set_current_mesh: 此后 "dp"/"tp" 字符串可以在任何 API 中解析为对应轴
    with spmd.set_current_mesh(mesh):
        # 相同种子 -> 每个 rank 都有完全一致的初始权重; 参考 model 各自 clone 一份
        state = build_full_state(cfg, device)
        model = build_tp_model(cfg, state, tp_size)
        ref = RefLM(cfg, state)

        b_local = cfg.global_batch // dp_size
        dp_rank = mesh["dp"].get_local_rank()
        sl = slice(dp_rank * b_local, (dp_rank + 1) * b_local)

        if rank == 0:
            for name, p in list(model.named_parameters())[:4]:
                print(f"[types] 参数 {name:24s}: {fmt_type(p)}  shape={tuple(p.shape)}")

        dist_losses: list[float] = []
        ref_losses: list[float] = []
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
            zero1_step(model, cfg.lr, mesh)

            # 分布式 loss = 各 rank 部分和 all_reduce (P -> R) 再除以 dp
            avg_loss = spmd.redistribute(
                loss.detach() / dp_size, "dp", src=spmd.P, dst=spmd.R
            )
            ref_loss = ref_step(ref, tokens, labels, cfg.lr)
            dist_losses.append(avg_loss.item())
            ref_losses.append(ref_loss)
            if rank == 0:
                gt_str = (
                    f"  gt loss={gt_losses[step]:.6f}"
                    if gt_losses is not None
                    else ""
                )
                print(
                    f"[step {step}] dist loss={avg_loss.item():.6f}  "
                    f"ref loss={ref_loss:.6f}{gt_str}  "
                    f"|diff|={abs(avg_loss.item() - ref_loss):.2e}"
                )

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
                json.dump(
                    {"dist_losses": dist_losses, "ref_losses": ref_losses}, f, indent=2
                )
            print(f"[verify] loss 轨迹已保存到 {args.save_losses}")

    if rank == 0:
        print("[demo] done")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
