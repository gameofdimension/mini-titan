# spmd_types 学习 demo

用 [spmd_types](https://github.com/meta-pytorch/spmd_types) 的 SPMD 类型系统驱动一个
mini dense LLM 的分布式训练: **Zero-1 数据并行 (dp) + Megatron 式张量并行 (tp)**,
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

# 其他: 关闭/切换类型检查
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py --typecheck off
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py --typecheck global

# 其他 mesh 形状 (world_size = dp * tp)
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py --dp 4 --tp 1  # 纯 Zero-1
torchrun --nproc_per_node 4 examples/spmd_types_demo/spmd_demo.py --dp 1 --tp 4  # 纯 TP
```

## 文件结构

| 文件 | 内容 |
|---|---|
| `spmd_demo.py` | 入口: mesh 初始化、训练循环、ground truth 保存/对比 |
| `config.py` | 超参 |
| `data.py` | 确定性初始化(全 rank 一致的全局权重) + 每步合成的 token 数据(种子含 step) |
| `model.py` | TP 版模型: 列/行并行线性层、按头切分的注意力、Zero-1 友好的类型标注 |
| `reference.py` | 不用任何并行/spmd_types 的朴素参考模型(进程内数值基准) |
| `train.py` | Zero-1 优化器步、typecheck 上下文、类型打印工具 |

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
| `redistribute(P, I)` | all_reduce | 行并行部分和求和 |
| `convert(I, R)` | forward no-op, backward all_reduce | TP 区入口 (Megatron 梯度 all-reduce) |
| `convert(I, P)` | 无通信重解释 | 行并行 bias 在 reduce 前恰好加一次 |
| `redistribute(P, S(0))` | reduce_scatter | Zero-1 梯度分片 |
| `redistribute(S(0), R)` | all_gather | Zero-1 参数回填 |
| `shard(R, S(dim))` | 无通信本地切片 | TP 权重切分 |

### 3. 其他 API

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

## 两个最容易踩的坑 (调试中实际踩过)

1. **行并行求和应写 `redistribute(P, I)` 而不是 `P -> R`**。
   TP 内各 rank 的损失相同, 梯度天然不变(`I` 的语义), all_reduce 的 backward
   是 no-op; 写成 `R` 的话 backward 会再 all-reduce 一次, 把梯度放大
   `tp_size` 倍——本 demo 第一版就是这么错的, 单 GPU ground truth 对比立刻暴露。
   配套地, 复制参数(embedding/lm_head/norm)和输入 token 在 tp 轴上都应标 `I`。

2. **`[V, V, P] -> P` 的行并行局部计算还没有内建推理规则** (torchtitan 源码里
   有同样的 TODO), 需要 `no_typecheck()` 包住局部计算、边界手动 `assert_type`。

## 验证结论

单卡 ground truth (`--dp 1 --tp 1`) 与下述所有配置的逐步 loss 最大偏差均
< 1e-6 (fp32 集合通信求和顺序差异), 容差 1e-4:

- dp2 x tp2 x {local, off, global} 三种检查模式
- dp4 x tp1 (纯 Zero-1)
- dp1 x tp4 (纯 TP)

另外: 故意标错类型(如把 loss 标成 `{dp: R}`)时, checker 立刻抛
`SpmdTypeError`, 说明类型检查确实在工作。
