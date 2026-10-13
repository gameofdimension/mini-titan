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
| `train.py` | Zero-1 AdamW 优化器(参数复制 + 分片优化器状态)、typecheck 上下文、类型打印 |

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

另一种等价做法是梯度先 all-reduce (`P -> R`) 再本地 chunk 出自己那份: 数值
相同, 但 all-reduce 通信量约为 reduce-scatter 的两倍, 且每 rank 物化完整梯度。
注: 切片视图共享参数 dtype(本 demo 全 fp32); 生产级混合精度 Zero-1(DeepSpeed)
会把 fp32 master 权重放进分片状态。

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

需要正式版 torch(入口处有版本断言, nightly 会直接报错): torch 的
`AsyncCollectiveTensor.wait()` 存在间歇性竞态——连续同尺寸集合通信时消费侧
可能读到分配器复用的上一个结果的缓冲区。同一份 demo(float64 + 确定性内核)
实测: **tp>=2 路径(模型前向/反向的行并行 all_reduce)在正式版 2.14.1 上也会
偶发**(dp1xtp4 3/6 次失败, 失败与成功交替、幅度 1e-4 级, 是竞态特征而非
demo 逻辑错误; 同代码换同步集合通信后 6/6 逐位一致); Zero-1 路径在 nightly
上必现(6/6)、正式版上未见失败(9/9)。两版捆绑 CUDA/NCCL 相同(13.0/2.30.7),
Python 层等价, 问题在 pytorch 自身 C++ 层。**因此 dp1xtp4 的 ground truth
对比在 torch 修复前可能出现偶发 FAIL, 属上游问题**; 已知相关 issue:
[pytorch#133421](https://github.com/pytorch/pytorch/issues/133421)。

## 验证结论

正式版 torch 2.14.1 + float64 + 确定性内核下, 与单卡 ground truth
(`--dp 1 --tp 1`)的逐步 loss 对比(容差 1e-8):

- dp2 x tp2 x {local, off, global}: 1.78e-15 (TP 部分和的 fp64 重结合噪声)
- dp4 x tp1 (纯 Zero-1): 0.00e+00, 逐位一致 (9/9 次稳定)
- dp1 x tp4 (纯 TP): 通过时 1.78e-15, 但存在上游 funcol 竞态导致的偶发
  FAIL (3/6), 见"环境说明"

另外: 故意标错类型(如把 loss 标成 `{dp: R}`)时, checker 立刻抛
`SpmdTypeError`, 说明类型检查确实在工作。
