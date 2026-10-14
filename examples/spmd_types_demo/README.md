# spmd_types 学习 demo

用 [spmd_types](https://github.com/meta-pytorch/spmd_types) 的 SPMD 类型系统驱动一个
mini dense LLM 的分布式训练: **Zero-1 数据并行 (dp) + Megatron 式张量并行 (tp),
含词表并行 embedding 与 loss 并行交叉熵**,
输入是合成的随机 token 序列(随机起点 + 逐步 +1 的可学习规律, 每步重新生成), 训练若干步,
并与单 GPU ground truth 逐步对比 loss 验证数值正确性。

## 用法

```bash
# 1. 单卡 ground truth: demo 自身退化为单 GPU 训练 (所有通信变成 no-op)
torchrun --nproc_per_node 1 examples/spmd_types_demo/spmd_demo.py \
    --dp 1 --tp 1 --save-losses /tmp/gt.json

# 2. 4 卡 dp2 x tp2, 与单卡 ground truth 逐步对比 (默认 local 类型检查)
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py \
    --expect-losses /tmp/gt.json

# 序列并行 (需 tp > 1): 残差流沿 token 维切在 tp
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py --sp

# DDP 形态优化器 (梯度 all_reduce, spmd 全接管异步; 对上游 rs/ag bug 免疫)
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py --opt ddp

# 第三步参数回填走 spmd 异步 (复现上游 all_gather bug; 修复后可作验证开关)
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py --backfill spmd

# 3. 系统化验证 (见下"回归验证"): GT 自检 + 拓扑矩阵 soak + run-to-run 一致性
examples/spmd_types_demo/verify.sh --quick   # ~25 分钟
examples/spmd_types_demo/verify.sh --full    # ~70 分钟
# 共享机器上指定空闲卡: GPUS=2,3,4,5 verify.sh --quick (不设则继承当前可见卡)
# 上游 bug 复现臂(信息性, 不计入门禁; 上游修复后应翻转为 0/N):
verify.sh --repro            # 或 N_REPRO=4 verify.sh --repro 调轮数

# 4. 其他: 关闭类型检查 / 其他 mesh 形状 (world_size = dp * tp)
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py --typecheck off
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py --dp 4 --tp 1  # 纯 Zero-1
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py --dp 1 --tp 4  # 纯 TP
```

## 文件结构

| 文件 | 内容 |
|---|---|
| `spmd_demo.py` | 入口: mesh 初始化、训练循环、ground truth 保存/对比 |
| `config.py` | 超参 |
| `data.py` | 确定性初始化(全 rank 一致的全局权重) + 每步合成的 token 数据(种子含 step) |
| `model.py` | TP 版模型: 列/行并行线性层、按头切分的注意力、词表并行 embedding、Zero-1 友好的类型标注 |
| `loss.py` | 词表并行交叉熵 (loss parallelism), 镜像 torchtitan 的 `_LossParallelCrossEntropy` |
| `train.py` | Zero-1 AdamW(`--opt zero1`: rs 与 loss 汇总走 spmd, 参数回填 ag 默认裸 dist、`--backfill spmd` 可切)与 DDPAdamW(`--opt ddp`, spmd 全接管异步)、typecheck 上下文、类型打印 |
| `verify.sh` | 回归验证入口: GT 自检 + 拓扑矩阵 soak + run-to-run 一致性, 任一失败退出码非零 |

## 覆盖的 spmd_types 概念

### 1. 五种 per-axis 类型 (`spmd_types.types`)

| 类型 | 含义 |
|---|---|
| `R` Replicate | 每 rank 持有相同副本; 其梯度按 Partial 处理 |
| `I` Invariant | 同 `R` 的前向值, 但梯度语义是"各 rank 已相同, 无需通信" |
| `V` Varying | 每 rank 数据不同(不指定如何拼接) |
| `P` Partial | 每 rank 持有部分和, 全局值 = 各 rank 求和 |
| `S(dim)` | `V` 的细化: 各 rank 分片沿 dim 拼接可得全局张量 |

### 2. 类型驱动的通信

通信不再手写 `dist.all_reduce`, 而是声明类型转换, 由 `redistribute`/`convert`
自动路由到具体集合通信:

| 类型转换 | 实际通信 | 在本 demo 里的位置 |
|---|---|---|
| `redistribute(P, I)` | all_reduce | 行并行部分和、词表并行 embedding、loss 统计量归约 |
| `convert(I, R)` | forward no-op, backward all_reduce | TP 区入口 (Megatron 梯度 all-reduce) |
| `convert(I, P)` | 无通信重解释 | 行并行 bias 在 reduce 前恰好加一次 |
| `redistribute(P, S(0))` | reduce_scatter | Zero-1 梯度分片 |
| `redistribute(S(0), R)` | all_gather | Zero-1 参数回填(`--backfill spmd` 时; 默认走裸 dist, 见环境说明) |
| `shard(R, S(dim))` | 无通信本地切片 | TP 权重/词表切分 |

### 词表并行 + loss 并行 (embedding / lm_head / 交叉熵)

两者均对齐 torchtitan 的实现(`torchtitan/models/common/embedding.py` 与
`torchtitan/components/loss.py`):

- **embedding**: 权重 `[vocab, dim]` 沿词表维切在 tp 轴 (`{tp: S(0)}`),
  forward 内从 tp group 现算词表段(支持不均匀切分)。masked 查表输出是全局
  embedding 的**部分和 `{tp: P}`** -> `redistribute(P, I)` 归约
  (torchtitan 表达为 ShardingConfig 的 `out_src=P / out_dst=I`, 由其
  Module 框架插入; demo 写成显式 redistribute)。
- **lm_head + 交叉熵 (loss parallelism)**: 权重同样按词表维切, 每 rank
  只算自己段的 logits `{tp: S(-1)}`; 入口走 `gather_tp_input`
  (对应 torchtitan lm_head ShardingConfig 的 `in_dst: tp=R`)。交叉熵是
  显式 autograd.Function(镜像 torchtitan 的 `_LossParallelCrossEntropy`):
  前向三次 TP all-reduce(max 数值稳定 / shifted sumexp / masked
  label-logprob 归约), **反向为融合解析梯度 `(softmax - one_hot) *
  上游梯度`, 零通信**; `spmd_typecheck` 静态钩子声明类型契约
  (`logits S(-1)@tp, labels I@tp -> 结果 I@tp`)。通信量 O(token 数),
  而非先拼完整 logits 的 O(token 数 x vocab)。

### 序列并行 (`--sp`, 需 tp > 1)

Megatron 式序列并行: TP 区(attn/mlp)之间, 残差流沿 token 维(dim 0)切在
tp 轴 (`{tp: S(0)}`), TP 区内部才归拢成完整序列。边界通信(对齐 torchtitan):

| 边界 | 无 SP | 开 SP (`--sp`) |
|---|---|---|
| TP 区入口 | `I -> R`(forward no-op, backward all-reduce) | `S(0) -> R` all-gather(backward reduce-scatter) |
| TP 区出口 | `P -> I` all-reduce(backward no-op) | `P -> S(0)` reduce-scatter(backward all-gather) |
| RMSNorm 权重类型 | `{tp: I}` | `{tp: R}`(torchtitan `pre_lm_head_norm_config`: I 只能与 I 混合, SP 下激活是 V/S(0), 权重须换成可混合的 R) |

两个 SP 特有的坑(demo 实测踩过):

1. **复制参数作用在序列分片上时, 梯度在 tp 上是部分和**: RMSNorm 权重开 SP
   后每个 tp rank 只对自己持有的序列分片算梯度, 必须 cross-tp all-reduce
   (R 类型"梯度按 P 处理"的定义场景; torchtitan 由 DTensor/FSDP 的梯度
   机制完成)。demo 在 `Zero1AdamW.step` 里对标 `{tp: R}` 的参数先做
   `redistribute(P, I)` 再走 dp 路径。症状: step 0 逐位正确、之后从 1e-7
   级种子逐步放大。
2. **形状解析须在入口 all-gather 之后**: 开 SP 时注意力输入是 token 维
   分片, `B, T = x.shape` 要在 gather 成完整 batch 之后取。

### 3. Zero-1 优化器 (ZeRO stage 1 + AdamW)

参数保持复制 `{dp: R}`, 切的只有优化器状态。每步三段:

```
梯度 {dp: P} --reduce_scatter--> S(0)   每 rank 只拿自己参数切片的已归约梯度
torch.optim.AdamW 原生更新切片视图      原地写穿参数存储, m/v 状态 shape=切片 (显存 /dp)
参数 {dp: S(0)} --all_gather--> R       回填完整副本供下一步 forward
```

实现上把 `p.data[lo:hi]` 切片视图(requires_grad=False 的 leaf tensor)直接交给
原生 `torch.optim.AdamW`, 再把 reduce-scatter 后的梯度赋给视图的 `.grad`——
不需要分片参数(FSDP 式重构), 也不需要自写优化器数学。

三段中 rs 与 loss 汇总 ar 由 spmd 发起(异步); 第三步 ag 默认走裸 dist
同步、可用 `--backfill spmd` 切回——这是上游异步 all_gather 污染 bug 的
唯一残留点, 详见"环境说明"。

另一种等价做法是梯度先 all-reduce (`P -> R`) 再本地 chunk 出自己那份: 数值
相同, 但 all-reduce 通信量约为 reduce-scatter 的两倍, 且每 rank 物化完整梯度。
注: 切片视图共享参数 dtype(本 demo 全 fp64, 见"坑"第 3 条); 生产级混合精度
Zero-1(DeepSpeed) 会把 fp32 master 权重放进分片状态。

### 4. 其他 API

- `set_current_mesh(mesh)`: 把带命名轴的 DeviceMesh 设为 ambient mesh,
  之后所有 API 都可以用 `"dp"`/`"tp"` 字符串引用轴。
- `assert_type`: 在张量上标注/校验类型 (`V -> P` 允许隐式细化)。
- `spmd.local()`: 把无法全局表达的区域(如按头切分的 SDPA 黑盒)降级为 local 检查。
- `typecheck()`: 运行期类型检查, 包住 forward; backward 与 torchtitan 一致用
  `no_typecheck()` 关闭。

## 类型总览 (tp 轴, 无序列并行)

```
激活进入 TP 区  I --convert--> R --col线性--> S(-1) --row线性--> P --all_reduce--> I
                └── 每个 block 结束回到 I, 循环往复 ──┘
dp 轴: 激活始终是 S(0) (批维分片), loss 是 P (部分和), 参数 R, 梯度 P
```

## 三个最容易踩的坑 (调试中实际踩过)

1. **行并行求和应写 `redistribute(P, I)` 而不是 `P -> R`**。
   TP 内各 rank 的损失相同, 梯度天然不变(`I` 的语义), all_reduce 的 backward
   是 no-op; 写成 `R` 的话 backward 会再 all-reduce 一次, 把梯度放大
   `tp_size` 倍——本 demo 第一版就是这么错的, 单 GPU ground truth 对比立刻暴露。
   配套地, 复制参数(embedding/lm_head/norm)和输入 token 在 tp 轴上都应标 `I`。

2. **`[V, V, P] -> P` 的行并行局部计算还没有内建推理规则** (torchtitan 源码里
   有同样的 TODO), 需要 `no_typecheck()` 包住局部计算、边界手动 `assert_type`。

3. **AdamW + 浮点噪声的放大效应, 搞垮 ground truth 对比的两条路径**。
   Adam 的 `m̂/(√v̂+eps)` 在梯度量级 ~eps 的分量上近似 `sign(g)`, 会把微小的
   梯度噪声放大成 O(lr) 的随机步长。两种噪声来源, 两个对策(本 demo 都开了):
   - **跨拓扑重结合噪声**(fp32 下 ~1e-7): 单卡与多卡的集合通信求和顺序不同,
     SGD 时代无感, 换 AdamW 后 dp4/tp4 偶发 loss 偏差 1e-2 级 → 用 float64
     训练验证, 噪声压到 ~1e-16;
   - **CUDA 内核运行间噪声**(~1e-16): embedding 反向 atomicAdd 累加顺序等,
     同配置重跑结果不同(实测 5 次里 1 次 dist/ref 偏差 1e-4) → 入口处开
     `torch.use_deterministic_algorithms(True, warn_only=True)` +
     `CUBLAS_WORKSPACE_CONFIG=:4096:8`。

## 环境说明

需要正式版 torch(入口处有版本断言, nightly 会直接报错)。

**已定位的上游 bug(正式版 torch 2.14.1 + NCCL 2.30.7)**: 集合通信的
**异步执行路径**(独立 NCCL 流 + 事件依赖)对 **微小高频的
reduce_scatter/all_gather**(Zero-1 逐参数优化器通信的形态)存在偶发内存
污染——通信结果里被写入一段 512B~1KB 的连续陈旧内存, 表现为 run-to-run
不一致(同种子同代码, 多次运行 loss 轨迹分叉; 机器越忙命中率越高, 实测
单卡加重负载可达 ~100%/次, 重负载 4 卡 Zero-1 约 2/12)。判定性证据:

- 同步裸 dist(`async_op=False`, 内核排当前流): 干净;
- 异步裸 dist(`async_op=True` + `work.wait()`): 同样污染 → 锅在 PGNCCL
  异步执行路径, 不在 funcol 的封装层(WorkRegistry/AsyncCollectiveTensor);
- 把 demo 里 spmd_types 的通信代码全部移除后依旧污染 → 与 spmd_types
  无关;
- **all_reduce 的异步路径安全**: `--opt ddp`(梯度 all_reduce, spmd 全接管
  异步)在重火力负载下 88/88 全过, 含 `--sp`(tp 组大张量 ag/rs 亦安全);
  同条件 Zero-1(spmd 的 rs/ag)2/12 失败;
- `CUDA_LAUNCH_BLOCKING=1` 必过; 有毒签名收窄为"微小高频 rs/ag", 不是
  rs/ag 算子族全体(大张量低频的 SP ag/rs 未观察到问题)。

**毒性点的双向夹逼**(交叉 A/B, 两臂 rs 均走 spmd、交替运行共享机器状态,
dp1xtp4 + 负载): 仅把第三步 all-gather 换成同步裸 dist, 结果从 **13/13
FAIL 翻转为 6/6 PASS**; 反向(短路 rs、保留 ag)仍失败 —— **毒性点必要且
充分地落在 all-gather 上**, rs 清白.

**本 demo 的对策**:
- 默认 `--opt zero1`: 梯度 reduce-scatter 与 loss 汇总 all_reduce 均由
  spmd 发起(异步, 清白/安全); **仅参数回填的 all-gather** 走裸
  `torch.distributed` 同步语义(类型标注保留在边界 `{dp: R}`), 数学等价、
  逐位一致;
- `--opt ddp`: 通信只剩 all_reduce 的全 spmd 异步形态, 重火力 88/88;
- `--backfill spmd|dist`(默认 dist): 第三步 all-gather 的发起方式开关,
  也是上游 bug 的一键复现器 —— `--backfill spmd` 在 dp1xtp4 + GPU 争用
  下大概率 FAIL; 上游修复后它应当翻转为全 PASS, 可作为修复验证;
- 值得向 pytorch 报 issue(指向 `c10d/ProcessGroupNCCL` 异步 all_gather
  路径; 复现材料: 单进程单卡 + size-1 组 ag + GPU 争用, 判据为
  run-to-run 分叉)。


## 验证结论

### 回归验证 (verify.sh)

偶发失败靠"跑一次没挂"是不够的: 对 ~25% 的失败率, 连跑 2 次全过的概率
有 56%. `verify.sh` 把验证固化成三件事:

1. **GT 自检**: 每次重新生成单卡 ground truth, 并重放一次对比(抓单卡
   自身的不确定性);
2. **拓扑矩阵 soak**: 历史出过偶发失败的配置(hot: dp2xtp2 / dp1xtp4 /
   dp2xtp2+sp / dp2xtp2+ddp)多轮重跑, 稳定配置(stable: dp4xtp1 / 各
   --sp / typecheck off / dp2xtp2+ddp+sp)抽查; 次数按零失败 soak 的漏检率定 —— `--quick` hot=8/stable=3
   (对 25% 失败率漏检 ~10%), `--full` hot=20/stable=8 (对 10% 失败率
   漏检 ~12%);
3. **run-to-run 一致性**: 同配置所有 PASS 运行的逐步 loss 必须逐位相同,
   否则视为 FAIL(单卡确定性内核被破坏也会在这里暴露).

任一失败即退出码非零, 可直接挂 CI.

### 结果

`verify.sh --full` 一轮(94 次运行): 全配置 PASS, 逐步 loss 与单卡
ground truth 偏差均为 1.78e-15(float64 重结合噪声), 且同配置所有运行
的 loss 轨迹逐位相同:

| 配置 | 结果 | 修复前偶发失败率 |
|---|---|---|
| dp2xtp2 / dp2xtp2+sp (hot, x20) | 20/20 + 20/20 | ~25%/次 (size-1 短路后仍 ~12%) |
| dp1xtp4 (hot, x20) | 20/20 | ~50%/次 (优化器 world-1 ag 时代) |
| dp4xtp1 / dp1xtp2+sp / dp1xtp4+sp / dp2xtp2 typecheck off (x8) | 8/8 x4 | 未观察到 |
| `--opt ddp`(spmd 全接管异步, 重火力负载) | 88/88 | 0(对照组: 同条件 Zero-1 2/12) |

其中 ddp 88/88 的构成: dp1xtp4 8 + dp2xtp2 24 + dp4xtp1 16 + 含 `--sp`
的三个拓扑 40。数学与 zero1 逐位一致(GT 共用一份)。
后续两轮变更的增量验证: rs/汇总 ar 改回 spmd 后(仅 ag 走 dist),
dp1xtp4+重火力 6/6、其余拓扑回归 8/8; `--backfill spmd` 开关下
dp1xtp4+负载 3/3 FAIL(复现器生效)、默认 backfill 2/2 PASS。
(verify.sh 对共享机器的偶发端口占用自动换端口重试, 不计入结果。)

另外: 故意标错类型(如把 loss 标成 `{dp: R}`)时, checker 立刻抛
`SpmdTypeError`, 说明类型检查确实在工作。
