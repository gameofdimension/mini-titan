#!/usr/bin/env bash
# examples/spmd_types_demo/verify.sh — demo 的系统化验证入口.
#
# 不要靠肉眼偶尔跑一两次: 偶发失败(上游异步 all_gather 污染, 见 README
# 环境说明)的检出需要统计功效. 本脚本固定三件事:
#   1. GT 自检: 重新生成单卡 ground truth, 并重放一次对比(抓单卡不确定性);
#   2. 拓扑矩阵 soak: 历史出过偶发失败的配置(hot)多轮重跑, 其余(stable)抽查;
#      次数按零失败 soak 的漏检率定: --quick hot=8/stable=3 (对 25% 失败率
#      漏检 ~10%), --full hot=20/stable=8 (对 10% 失败率漏检 ~12%);
#   3. run-to-run 一致性: 同配置所有 PASS 运行的逐步 loss 必须逐位相同.
#
# 用法 (需 4 张可见的空闲 GPU; 共享机器上建议 GPUS=... 指定空闲卡):
#   ./verify.sh --quick   # ~25 分钟 (hot=8/stable=3, 共 ~40 次)
#   ./verify.sh --full    # ~70 分钟 (hot=20/stable=8, 共 ~120 次)
#   ./verify.sh --repro   # 只跑上游 bug 复现臂 (~10 分钟, 信息性, 不计入门禁;
#                         #   N_REPRO=4 verify.sh --repro 可调轮数)
#   ./verify.sh --quick --repro   # 矩阵 + 复现臂
#   TORCHRUN=/path/to/torchrun ./verify.sh --quick   # 指定解释器
set -xeuo pipefail

MODE=""
REPRO=0
for _a in "$@"; do
  case "$_a" in
    --quick) MODE=quick ;;
    --full) MODE=full ;;
    --repro) REPRO=1 ;;
    *) echo "用法: $0 --quick|--full [--repro]" >&2; exit 2 ;;
  esac
done
if [ -z "$MODE" ] && [ "$REPRO" -eq 0 ]; then
  echo "用法: $0 --quick|--full [--repro]" >&2; exit 2
fi
# --repro 单独运行时只跑复现臂, 不跑矩阵; 与 --quick/--full 组合则两者都跑
RUN_MATRIX=1
if [ -z "$MODE" ]; then RUN_MATRIX=0; MODE=quick; fi
TORCHRUN="${TORCHRUN:-torchrun}"
DEMO="$(cd "$(dirname "$0")" && pwd)/spmd_demo.py"
STEPS=6
GT="$(mktemp -t gt_XXXXXX.json)"
WORK="$(mktemp -d -t verify_XXXXXX)"; mkdir -p "$WORK/logs"
PORT=$((20000 + RANDOM % 30000))  # 每次调用重新随机, 避免与前次 TIME_WAIT 撞车
if [ "$MODE" = quick ]; then N_HOT=8; N_STA=3; else N_HOT=20; N_STA=8; fi

# GPUS 未设置时不改动 CUDA_VISIBLE_DEVICES (尊重调用者可见的卡);
# 否则限定到指定卡, 如 GPUS=2,3,4,5
if [ -n "${GPUS:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

# run <tag> <nprocs> <args...>: 跑一次, 记 verify 结果与逐步 loss.
# SAVE=1 时是 --save-losses 运行(无 PASS/FAIL), 以"已保存"为成功标志.
run() {
  local tag="$1" nproc="$2"; shift 2
  local out attempt
  for attempt in 1 2 3; do
    PORT=$((20000 + RANDOM % 30000))
    out="$("$TORCHRUN" --nproc_per_node "$nproc" --master-port "$PORT" \
      "$DEMO" --steps "$STEPS" "$@" 2>&1)"
    # 共享机器上偶发端口占用属基础设施抖动, 与被测对象无关: 换端口重试
    if echo "$out" | grep -q EADDRINUSE; then
      printf '  %-28s RETRY(port busy)\n' "$tag"
      continue
    fi
    break
  done
  local verdict diff
  if [ "${SAVE:-0}" = 1 ]; then
    echo "$out" | grep -q "已保存" && verdict=PASS || verdict=FAIL
  else
    verdict="$(echo "$out" | grep -oE 'PASS|FAIL' | tail -1)"
  fi
  diff="$(echo "$out" | grep -oE 'max\|diff\|=[0-9.e+-]+' | tail -1 | cut -d= -f2)"
  local n_runs
  n_runs=$(cat "$WORK/${tag}.verdicts" 2>/dev/null | wc -l)
  echo "$out" > "$WORK/logs/${tag}_$((n_runs + 1)).log"
  # 逐步 loss 拼成单行轨迹再整体去重(按行去重会把一次运行误判成 6 份)
  echo "$out" | grep -oE 'dist loss=[0-9.]+' | tr '\n' ' ' \
    >> "$WORK/${tag}.steps"
  echo >> "$WORK/${tag}.steps"
  echo "$verdict ${diff:-no-diff}" >> "$WORK/${tag}.verdicts"
  printf '  %-28s %s %s\n' "$tag" "${verdict:-CRASH}" "${diff:+diff=$diff}"
  [ "${verdict:-}" = PASS ]
}

echo "[verify] mode=$MODE hot=$N_HOT stable=$N_STA repro=$REPRO GPUs=${GPUS:-inherit} GT=$GT"
echo "[verify] 生成单卡 ground truth (dp1xtp1)"
SAVE=1
run gt_gen 1 --dp 1 --tp 1 --save-losses "$GT" || exit 1
unset SAVE

FAILED=0
if [ "$REPRO" -eq 1 ]; then
  # 上游异步 all_gather 污染的复现臂: 信息性统计, 不影响退出码.
  # dp1xtp4 + --backfill spmd + 每卡并发矩阵乘负载 —— 修复前期望观察到
  # FAIL(命中率随机器忙闲波动); 上游修复后应恒为 0, 即为切换 --backfill
  # 默认值的验收判据.
  PY="${TORCHRUN%/*}/python"
  N_REPRO="${N_REPRO:-6}"
  echo "[repro] dp1xtp4 --backfill spmd + 负载 x$N_REPRO (信息性, 不计入门禁)"
  for i in $(seq "$N_REPRO"); do
    lpids=""
    for k in 0 1 2 3; do
      "$PY" -c "
import time
import torch
torch.cuda.set_device($k)
a = torch.randn(2048, 2048, device='cuda', dtype=torch.float64)
t0 = time.time()
while time.time() - t0 < 120:
    a = a @ a * 1e-10 + 1.0
    torch.cuda.synchronize()
" & lpids="$lpids $!"
    done
    sleep 1
    # 期望 FAIL: 必须 || true, 否则 set -e 会在 demo 的 assert 处打死脚本
    run "repro_backfill_spmd" 4 --dp 1 --tp 4 --backfill spmd --expect-losses "$GT" || true
    for p_ in $lpids; do kill "$p_" 2>/dev/null || true; done
  done
fi
if [ "$RUN_MATRIX" = 1 ]; then
echo "[verify] GT 重放自检 (单卡 run-to-run)"
run gt_replay 1 --dp 1 --tp 1 --expect-losses "$GT" || exit 1

echo "[verify] 拓扑矩阵"
# hot: 历史上出过偶发失败的组合
for i in $(seq "$N_HOT"); do
  run "dp2xtp2"          4 --dp 2 --tp 2 --expect-losses "$GT" || FAILED=1
  run "dp1xtp4"          4 --dp 1 --tp 4 --expect-losses "$GT" || FAILED=1
  run "dp2xtp2_sp"       4 --dp 2 --tp 2 --sp --expect-losses "$GT" || FAILED=1
  run "dp2xtp2_ddp"      4 --dp 2 --tp 2 --opt ddp --expect-losses "$GT" || FAILED=1
done
# stable: 未观察到失败, 但覆盖不同代码路径的组合
for i in $(seq "$N_STA"); do
  run "dp4xtp1"          4 --dp 4 --tp 1 --expect-losses "$GT" || FAILED=1
  run "dp1xtp2_sp"       2 --dp 1 --tp 2 --sp --expect-losses "$GT" || FAILED=1
  run "dp1xtp4_sp"       4 --dp 1 --tp 4 --sp --expect-losses "$GT" || FAILED=1
  run "dp2xtp2_nock"     4 --dp 2 --tp 2 --typecheck off --expect-losses "$GT" || FAILED=1
  run "dp2xtp2_ddp_sp"   4 --dp 2 --tp 2 --opt ddp --sp --expect-losses "$GT" || FAILED=1
done
fi  # MODE 矩阵结束

echo
echo "[summary]"
for v in "$WORK"/*.verdicts; do
  tag="$(basename "$v" .verdicts)"
  total=$(wc -l < "$v"); pass=$(grep -c '^PASS' "$v" || true)
  if [ "$tag" = repro_backfill_spmd ]; then
    printf '  %-20s %s/%s corrupted (复现臂, 信息性)\n' "$tag" "$((total - pass))" "$total"
    continue
  fi
  # run-to-run 一致性: 同配置所有运行的逐步 loss 必须完全相同
  uniq_steps="$(sort -u "$WORK/${tag}.steps" | grep -c . || true)"
  consistent=OK; [ "$uniq_steps" -gt 1 ] && consistent="INCONSISTENT($uniq_steps)"
  [ "$consistent" = OK ] || FAILED=1
  printf '  %-14s %s/%s PASS  loss-traces=%s\n' "$tag" "$pass" "$total" "$consistent"
  [ "$pass" -eq "$total" ] || FAILED=1
done
echo "[verify] 日志与轨迹: $WORK (失败时保留)" && [ "$FAILED" -eq 0 ] && rm -rf "$WORK" "$GT"
if [ "$FAILED" -eq 1 ]; then echo "[verify] RESULT: FAIL"; exit 1; fi
echo "[verify] RESULT: PASS"
