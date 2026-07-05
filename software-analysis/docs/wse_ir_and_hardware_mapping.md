# WSE DDF IR 与 Hardware Mapping

## 定位

本文合并 DDF 层 IR 规范与 HW 层 IR 映射，承接主文档中的 placement、partial、movement、collective、event-driven pipeline、elastic prefetch、verifier 和 lowering requirements。

本文不承担 WSE 架构总论、DeepSeek 映射、长篇示例证明或架构长对照；这些内容分别放在主文档、示例文档和附录文档中。

## 1. 设计目标

ddf 是 DDF 层 Distributed Dataflow IR。它由编译器从 Alg 层 DSL 生成，面向专家诊断和后端 lowering，不是算子作者手写的命令式通信语言。

ddf 的职责是把 WSE 上不能隐式处理的事实显式化：

- 数据住在哪个 memory space；
- tensor 如何跨核分布；
- 哪些结果是 `partial`，必须被解析；
- 哪些轴需要容量 streaming；
- 哪些通信是 collective；
- 哪些同步依赖由 event / counter / slot / epoch 表达；
- 哪些归约能被重排、树化或乱序到达。

ddf 的性能背景是三条流水：

| 流水 | 代表 op | 目标 |
|---|---|---|
| S0 | `move.dram_to_l1` / `prefetch` | local DRAM -> L1，通常是 decode 的常见瓶颈来源 |
| S1 | `k.*` / `reduce.update` / `reduce.merge` | 本核 tile compute |
| S2 | `cc.*` / `write_notify` / `on_arrive` | NoC movement / collective |

ddf 不把跨核通信退化成普通 load/store。`cc.allgather`、`cc.reduce`、`cc.broadcast`、`cc.multicast` 等 op 是 DDF 层语义一等公民，并通过 lowering requirements 映射到 HW 层硬件 collective、collective DMA、runtime ABI hook 或 fallback `write_notify`。

### 1.1 分层总览：Spec / Alg / DDF / HW

本文将 WSE 算子表达区分为四个概念层次：

| 层次 | 角色 | 允许表达 | 不允许混入 |
|---|---|---|---|
| Spec 数学规格层 | reference semantics，只说明目标结果 | `O = softmax(QK^T)V`、`LayerNorm(x)` 这类数学目标 | 可执行 IR、placement、NoC、slot、DMA |
| Alg 算子算法语义层 | 算子作者表达算法结构和分布式张量意图 | tensor shape、placement intent、stream axis、tile map、`reduction_state` 的 `fields/init/update/merge/finalize/semantic_tier` | NoC collective、core id、remote L1、slot、counter、epoch、`on_arrive`、DMA、prefetch、硬件 intrinsic |
| DDF distributed dataflow IR | 根据 Alg placement 与 `reduction_state` 语义定义生成核内 / 核间 dataflow | local stream、local update、cross-core merge、`cc.reduce/allgather/broadcast/multicast/alltoall/permute`、`ddf.redistribute`、event / slot / counter / epoch | 从 opaque high-level op 自动发明 reduction algorithm |
| HW 层 IR | 将 DDF dataflow lowering 到硬件动作 | local tile compute、local transpose / broadcast、local DRAM load、prefetch、DMA、`hw.noc.*`、`write_notify`、`wait_counter`、programmable merge、runtime hook | 重新决定 `partial` 如何解析或把 movement 隐式改写为普通 load/store |

`softmax`、`attention`、`flash_attention`、`layernorm`、`rmsnorm` 可以作为 Spec 数学规格、库模板名称或注释出现，但不作为 Alg 层 DSL primitive，也不作为 DDF IR opaque op。进入 DDF 层前，它们必须展开为 map、stream、`reduction_state`、placement 和 movement 可见结构。

一句话口径：`reduction_state` 的数学语义定义属于 Alg 算子算法语义层；DDF distributed dataflow IR 根据 placement、semantic tier 和 consumer demand，将该语义定义实例化为 local stream update、cross-core merge、collective movement 和 event-driven pipeline；HW 层 IR 再用具体硬件指令实现 DDF 层的 compute、communication 和 synchronization。

### 1.2 Alg 层动词准入判据

Alg 层是否允许某个操作作为“动词”，不按“高阶 / 低阶”划分，而按语义类别划分。高阶 map 可以作为动词；真正不能作为 opaque 动词的是 full-axis reduction、movement topology 和组合算子。

| 想进入 Alg 层的东西 | 类别 | 判据 | Alg 层处理方式 |
|---|---|---|---|
| `matmul` / `silu` / `scale` / `score` / `mask` / RoPE | map | 出第一个结果不需要看完整归约轴，不跨核 | 可以作为 local / tile map 动词 |
| `sum` / `@attn_online_state` / layernorm / RMSNorm | reduction | 必须看完整归约轴或维护可合并 state | 注册为 `reduction_state`，按名引用，不作为 opaque op |
| `stream` / `ring` / `reduce_tree` / `allgather` | movement / topology | 跨核供数、合并 state 或改变 owner | 由 DDF 表达为 movement / collective / event dataflow |
| attention / FFN / MoE expert block | combination | map + `reduction_state` + movement 的组合 | 用户组合或模板展开，不作为 DDF opaque op |
| top-k / indexer / sparse selection | data-dependent dispatch | 决定动态地址集合，非单纯 reduction | 属于后续控制流 / dispatch 扩展，不伪装成 `reduction_state` |

这条准入规则的重点是：`softmax` / `attention` 不能作为 DDF opaque op，不是因为它们“太高级”，而是因为它们会隐藏 `reduction_state`、`finalize` 边界和 movement topology。反过来，`matmul` 虽然也是高阶操作，但只要它在当前 tile 内是 local map，就可以作为 Alg 层动词。

## 2. Memory Space

ddf 类型必须区分 memory space，因为 WSE 没有算子内部可随意使用的 global workspace。

| Space | 含义 | 计算能否直接使用 | 跨核访问 |
|---|---|---|---|
| `l1` | 每核 SRAM，计算和跨核写入的落点 | 是，本核计算指令直接读写 | 所有核的 L1 通过 NoC movement 可达 |
| `local_dram` / `ldram` | 每核私有容量层，权重 / KV 常驻 | 否，必须先进入 L1 | 不跨核直接访问 |
| `batch_memory` / `batch` | 对外 I/O 边界 | 否 | 经 NoC 对外，不作为内部 workspace |

规范约束：

- `k.*` compute op 的输入必须在本核 `l1`，输出也落本核 `l1`。
- `local_dram` 数据进入计算路径必须通过 `move.dram_to_l1` 或 `prefetch`。
- 远端数据进入本核必须通过 `cc.*`、`ddf.ring` 或 `move.write_notify` 等 movement。
- 标注为 `l1` 的激活、中间值和 `reduction_state` 默认全程驻留，不能隐式 spill 到 `local_dram`。

## 3. Placement Type

Placement 描述逻辑 tensor 如何跨核分布。它与 memory space 正交。

| Placement | 含义 | 重建逻辑值 |
|---|---|---|
| `repl` | 每核一整份逻辑值 | 任一副本 |
| `shard<axis[:mesh_dim]>` | 沿逻辑轴切存储，每核持有最终片段 | concat / gather |
| `partial<axis, op>` | 沿归约轴切计算，每核持有欠一次 `op` 的部分结果 | reduce(op) |
| `gathered<owner>` | 某个 owner 上已有完整副本 | owner 持有完整值 |
| `stream<axis>` | 不 materialize，沿轴流式消费 | 顺序消费，不形成完整驻留 tensor |

`shard` 和 `partial` 不能混用：

- `shard` 是切存储。权重、KV cache、输出列段通常是 shard；它们本身不是待归约负债。
- `partial` 是切计算。split-k matmul 输出、跨核 attention 局部 state 是 partial；当 dense 使用前必须解析。

Placement propagation 负责从 op 语义推出输出 placement，并在需要时插入 collective：

| op 形态 | 输入 placement | 输出 placement |
|---|---|---|
| matmul 切输出轴 n | `repl x shard<n>` | `shard<n>` |
| matmul 切收缩轴 k | `shard<k> x shard<k>` | `partial<k,sum>` |
| elementwise | 同形输入 | 保持输入 placement |
| 沿 sharded 轴归约 | `shard<axis>` | `partial<axis,op>` |
| 沿 replicated 轴归约 | `repl` | `repl` |

Placement 还必须能携带或推导硬化 collective 需要的物理属性：

- logical shard axis；
- physical core group；
- local tile layout；
- remote receive layout；
- alignment / stride / packing；
- collective compatibility。

形状不整除时，切分单元按 tile 静态分配；余数通过 ragged 静态布局和 offset / length 表处理，不靠运行时迁移来补救。

DDF 层还需要细化 `shard` / `partial` 的 scheme。Alg 层可以只表达 `shard / repl / partial` 的语义意图；DDF 层必须在 lowering 前将其细化为具体 shard_scheme、tile_shape 和 owner mapping，因为同样是 `shard(axis=0)`，对 HW collective 可映射性的影响可能完全不同。

| placement scheme | 含义 | HW collective 可映射性 |
|---|---|---|
| `shard(axis, scheme=block)` | 每个 core 持有连续 block | 最适合硬化 collective |
| `shard(axis, scheme=cyclic)` | 轮转分配 | 可能需要 gather / pack，或依赖硬件 stride 支持 |
| `shard(axis, scheme=blocked_cyclic)` | block + cyclic | 取决于 tile / block 规律 |
| `shard(axis, scheme=irregular)` | 不规则 owner mapping | 通常需要 pack/unpack、regular body + irregular tail split 或 fallback |
| `partial(axis, op, scheme=block)` | 规则 partial | 适合固定 tree / reduce |
| `partial(axis, op, scheme=irregular)` | 不规则 partial | 需要显式 merge plan 和 fallback_policy |

### 3.1 Shape/Layout Transform 与 Redistribution 的边界

`transpose`、tensor broadcast、`reshape`、`expand`、`layout_cast` 这类 shape/layout op，在 WSE 上默认只允许 owner-preserving lowering。它们可以改变本核 tile 的逻辑 shape、stride、轴顺序或局部 layout，但不能隐式改变元素归属 core。

定义：

```text
owner_in(x[i]) == owner_out(y[j])  => owner-preserving
owner_in(x[i]) != owner_out(y[j])  => owner-changing
```

对于 `X[i,j] -> Y[j,i]` 的 transpose，如果 `owner_in(X[i,j]) == owner_out(Y[j,i])`，则它是 local transform；否则它是跨核 redistribution。对于 `x[i] -> y[i,k]` 的 tensor broadcast，如果生成 `y[i,k]` 的 core 已经拥有 `x[i]`，则它是 local broadcast；否则必须显式 movement。

Owner-preserving transform 允许 lowering 为 local view、local stride change、local tile transpose、local tensor broadcast 或 local compute。Owner-changing transform 不允许静默 lowering，必须显式插入 `ddf.redistribute`、`cc.allgather`、`cc.broadcast`、`cc.multicast`、`cc.alltoall`、`cc.permute` 或 fallback `write_notify` 数据流，并由 verifier 检查地址规律、core group、slot、buffer、alignment 和硬件 collective 支持。

`repl` tensor 的 transpose / tensor broadcast 在输出仍为 `repl` 时通常可在每个 replica 上 local lowering；但如果输出 placement 要求某个元素改由不同 core 拥有，仍按 owner-changing 处理。

local transpose：

```mlir
%y = ddf.local_transpose %x
     { perm = [1, 0] }
```

约束：该 op 必须 owner-preserving。

transpose + redistribution：

```mlir
%t = ddf.local_transpose %x
     { perm = [1, 0] }

%y = ddf.redistribute %t
     { from = shard(axis=1), to = shard(axis=0) }
```

local tensor broadcast：

```mlir
%y = ddf.local_broadcast %x
     { from_shape = [M, 1], to_shape = [M, N] }
```

约束：生成本核输出 shard 所需输入必须已在本核 L1 可见。

shard to replica 后再 local broadcast：

```mlir
%x_repl = ddf.cc.allgather %x_shard
          { axis = M, group = %mesh }

%y = ddf.local_broadcast %x_repl
     { from_shape = [M, 1], to_shape = [M, N] }
```

root value 分发：

```mlir
%x_repl = ddf.cc.broadcast %x_local
          { root = %core0, group = %row_group }
```

Tensor broadcast 与 NoC broadcast 是两个不同概念：

| 概念 | 含义 | ddf 表达 |
|---|---|---|
| tensor broadcast | 张量 shape 语义，例如 `[M,1] -> [M,N]` | `ddf.local_broadcast`，必须 owner-preserving |
| NoC broadcast | 跨核通信原语，例如某 core 将 L1 数据广播给一组 cores | `cc.broadcast` / `hw.noc.broadcast` |

二者可能在 lowering 中组合，但不能用一个 `broadcast` op 同时表达。DDF 层 IR 必须区分 `ddf.local_broadcast` 与 `cc.broadcast`。

在 CUDA / Ascend C 中，owner-changing 的 transpose / broadcast 可以通过 GM / global memory 作为中转：先写出新 layout 到 GM，再由后续 kernel 读取。WSE 没有这种核间共享 workspace，因此 owner-changing transform 必须显式表达为 NoC movement，而不是普通 shape/layout op。

## 4. Tensor / State / Partial Type

核心 tensor 类型：

```mlir
!ddf.dtensor<SHAPE, DTYPE, PLACEMENT, STORAGE [, QUANT]>
```

字段：

- `SHAPE`：全局逻辑形状；每核 local shape 由 `SHAPE x PLACEMENT` 推导。
- `DTYPE`：`f16 | bf16 | f8e4m3 | f8e5m2 | i8 | i32 | f32`。
- `PLACEMENT`：见第 3 章。
- `STORAGE`：`l1 | ldram | batch`。
- `QUANT`：可选，保留 `mx<block=32>`、`int<scale,zp,group>` 等 packed / dequant 元数据。

辅助类型：

| 类型 | 含义 |
|---|---|
| `!ddf.counter` | N-to-1 完成计数器 |
| `!ddf.token` | 1-to-1 SSA 异步依赖令牌 |
| `!ddf.l1buf` | L1 buffer / slot |
| `!ddf.wref` | local DRAM 权重句柄 |
| `!ddf.event` | 带 source tag / epoch 的完成事件 |

`token`、`counter`、source tag 不合并：

- `token` 表示单个异步值就绪。
- `counter` 只数“到了几个 producer”。
- source tag 表示“谁来了、哪段来了、属于哪个 epoch”，流式 allgather 按源配权重时必须显式存在。

## 5. reduction_state Declaration

`reduction_state` 是 Alg 算子算法语义层的数学语义定义。任何必须看完整轴才能出结果、但不能 materialize 完整轴的算子，都必须在 Alg 层把在线归约语义显式定义出来；DDF 层只能实例化该语义定义，不能从 opaque `softmax` / `attention` 公式中自动发明它。

### 5.1 Alg schema

声明形态：

```mlir
ddf.reduction_state @name {
  fields = (...)

  init() -> state {
    ...
  }

  update(%state, %tile_inputs...) -> %state_next {
    ...
  }

  merge(%state_a, %state_b) -> %state_out {
    ...
  }

  finalize(%state) -> %out {
    ...
  }

  semantic_tier = ...
  state_memory = l1
  finalize_timing = after_full_reduction
}
```

这个 schema 表达 Alg 数学语义定义，不包含 core id、remote L1、slot、counter、epoch、NoC、DMA 或 prefetch。

四个 operation 的职责：

| Operation | 语义 | DDF 典型实例化 |
|---|---|---|
| `init` | 生成单位元 state | 本核 state 初始化 |
| `update` | 吃原始 tile，推进 state | `ddf.stream` 内的 local update |
| `merge` | 合并两个已成形 state | `cc.reduce`、tree / ring merge、`on_arrive` handler |
| `finalize` | 产生最终结果 | 归约完成后本地 finalize |

合法性要求：

- state 大小必须恒定，不得随归约轴长度增长。
- `merge` 必须声明语义档位：`strict_ordered`、`pairwise_tree`、`associative_reorderable` 或 `commutative_unordered`。
- 允许编译器换 reduce tree 至少需要结合律；允许运行时乱序到达并合并还需要交换律或明确 unordered 语义。
- `finalize` 与 `merge` 正交。对于 attention 的在线 state，`merge` 中做 running-max rescale，最终 `acc / l` 只在 `finalize` 里做。
- 四个 operation 的 body 是本地 tile compute，不包含命令式跨核 send / wait。

Alg 层允许用户注册自定义 `reduction_state`，但它不是命令式通信接口。用户只定义 `state / init / update / merge / finalize / semantic tier`，不直接写 send / recv / wait / NoC 指令。

Verifier 对自定义 `reduction_state` 至少守住以下边界：

- state 大小恒定，不依赖归约轴长度；
- `update / merge / finalize` 是本地 tile 计算，不引用远端 core，不发起 I/O，不分配无界 state；
- `merge` 的 semantic tier 与 DDF 选择的 topology / 到达顺序匹配；
- `finalize` 只在完整 state 完成后执行，不提前进入 partial merge；
- 若声明 associative / commutative，必须由用户或库规则承担数值语义责任。

因此，`reduction_state` 是开放的声明式归约接口，而不是让用户手写跨核通信脚本。跨核 movement、slot / counter / epoch、collective lowering 和 fallback 仍由 DDF / HW 层生成。

典型实例：

- `sum`：退化态，`merge = a + b`，`finalize` 为空或 identity。
- `@attn_online_state`：多字段 state，包含 `m,l,acc`，`merge` 需要 max 对齐和 rescale，`finalize = acc / l`。

### 5.2 FlashAttention 的 `@attn_online_state`

以 FlashAttention 为例，Spec 数学规格可以写作：

```text
O = softmax(QK^T)V
```

这只是 reference semantics，不是 Alg 层 DSL primitive，也不是 DDF IR opaque op。Alg 层需要显式定义 `@attn_online_state`：

```text
fields = (m, l, acc)

init:
  m = -inf
  l = 0
  acc = 0

update(state, Q, K_tile, V_tile):
  score = Q · K_tile^T
  m_new = max(m, rowmax(score))
  old_scale = exp(m - m_new)
  p = exp(score - m_new)
  l_new = l * old_scale + rowsum(p)
  acc_new = acc * old_scale + p @ V_tile
  return (m_new, l_new, acc_new)

merge(state_a, state_b):
  m = max(m_a, m_b)
  l = l_a * exp(m_a - m) + l_b * exp(m_b - m)
  acc = acc_a * exp(m_a - m) + acc_b * exp(m_b - m)
  return (m, l, acc)

finalize(state):
  out = acc / l
```

`@attn_online_state` 是 Alg 层显式定义的 `reduction_state` symbol，不是 Alg 层的 high-level softmax primitive，也不是 DDF 的 opaque online-softmax builtin。

### 5.3 DDF 层实例化方式

单核容量 streaming 只实例化 Alg state 的 `init/update/finalize`：

```mlir
%state0 = ddf.reduce.init @attn_online_state

%state1 = ddf.stream axis=Sk, carry=%state0 {
^tile(%j, %state):
  %K_tile, %V_tile = ddf.move.dram_to_l1 %K[%j], %V[%j]
  %state_next = ddf.reduce.update @attn_online_state
                  %state, %Q, %K_tile, %V_tile
  ddf.yield %state_next
}

%out = ddf.reduce.finalize @attn_online_state %state1
```

跨核 KV shard 先产生每核局部 state，再用 Alg 层的 `merge` 语义定义做 cross-core state merge：

```mlir
%merged = ddf.cc.reduce %state_partial
          { state = @attn_online_state,
            topology = tree_or_ring,
            semantic_tier = pairwise_tree }
```

这里的 `ddf.reduce.update @attn_online_state` 和 `ddf.cc.reduce {state=@attn_online_state}` 都是对 Alg 层已定义语义的实例化调用，不是高层 attention / softmax op。

## 6. Movement Ops

Movement ops 表达数据供给、分发、重组和 partial 消解。它们是 DDF 层语义，不等同于 HW 层某个固定实现。

### 6.1 `ddf.stream`

`ddf.stream` 表达容量 streaming：沿某个轴顺序消费 tile，并可携带 state。

```mlir
%st = ddf.stream axis=%axis, tiles=%n, carry=%st0 {
^stage(%i, %state):
  ...
  ddf.yield %state_next
}
```

规范：

- `stream` 的根因是容量，不是跨核分布。
- carried state 必须驻留 L1，不能被普通双缓冲槽覆盖。
- `stream<axis>` 只能顺序消费，不代表形成了完整 materialized tensor。
- `stream` body 可包含 `move.dram_to_l1`、`k.*`、`reduce.update`。

### 6.2 `cc.allgather`

`cc.allgather` 是移动 collective，不做算术 combine。

语义：

```mlir
%y = ddf.cc.allgather %x { async?, axis=..., group=..., consumer=... }
    : shard<axis>@l1 -> repl@l1
```

规范：

- `cc.allgather` 通常由 placement propagation 和 consumer demand 推导，不由用户手写。
- DDF 只有一个 `cc.allgather` 语义 op；materialize 还是 stream 是 lowering 决策，不拆成两个 authored op。
- 如果 consumer 可写成 `fold.init -> on_arrive update -> wait done -> finalize`，允许 lowering 为 source-tagged peer-segment stream。
- 如果 consumer 需要 random access、global reorder、top-k 或同时看多段，则必须 materialize 或改算法。
- allgather 的 source-tagged 事件至少包含 `(src_id, segment_id, epoch)`，counter 不能替代 source tag。

lowering 倾向：

- decode 小 payload：bulk hardware allgather / broadcast / multicast，藏到 S0 下。
- prefill 大 payload：ring / tiled multicast / peer-segment stream。
- fallback：`write_notify` + `on_arrive` 点对点数据流。

`cc.allgather` 不应默认 lowering 成普通 load/store loop。

### 6.3 `cc.broadcast` / `cc.multicast`

`cc.broadcast` 和 `cc.multicast` 表达分发：

```mlir
%r = ddf.cc.broadcast %x { group=%mesh_group }
%m = ddf.cc.multicast %x { group=%rect_group }
```

区别：

- `broadcast` 面向整个 group 的复制。
- `multicast` 面向 row / column / rectangle / subgroup 等可压缩 group。

规范：

- 它们是语义 movement，具体可 lowering 到 NoC broadcast / multicast、collective DMA、runtime ABI hook 或 fallback p2p。
- 如果硬化通路要求规则地址，placement / layout 必须提供对齐、stride、packing 和 receive slot 信息。

### 6.4 `cc.reduce`

`cc.reduce` 是算术 collective，用某个 `reduction_state.merge` 消解 `partial`。

```mlir
%y = ddf.cc.reduce %partial, @sum, out=repl
%s = ddf.cc.reduce %state
     { state = @attn_online_state, out = repl }
```

规范：

- `cc.reduce` 不是 `merge` 本身。`merge` 是 Alg 层 `reduction_state` 的本地算术 operation；`cc.reduce` 是把该 `merge` 铺到拓扑上的通信框架。
- `state=@attn_online_state` 表示使用 Alg 层已定义的 multi-field state merge，不表示普通硬件 sum reduce。
- `out=repl` 表示 all-reduce：reduce 到根，再广播回 group。
- `out=shard<n>` 表示 reduce-scatter：合并后按输出轴散开。
- decode 默认小 residual / hidden 结果常解析为 `repl`，避免层间再 gather。
- reduce tree 的 `wait` 只盯直接孩子 counter，不是全局 barrier。

语义档位约束：

- `strict_ordered`：固定顺序，不能换树。
- `pairwise_tree`：固定树，可复现。
- `associative_reorderable`：可选不同 tree / k-ary tree。
- `commutative_unordered`：可用 on-arrive / unordered collective。

### 6.5 `ddf.ring`

`ddf.ring` 表达有限轮的 systolic ring movement。它是 movement 拓扑，不是 `reduction_state`。

```mlir
%st = ddf.ring axis=core, rounds=%P, slots=2,
               carry=%st0, init_payload=%payload {
^round(%r, %payload_cur, %state):
  ...
  ddf.yield (%payload_next, %state_next)
}
```

规范：

- ring body 通常由 `write_notify`、`wait_counter`、`slot_read`、`reduce.update` 组合。
- ring 是供数拓扑；每核可以产生不同输出，不一定发生跨核 `merge`。
- verifier 不能直接用折叠图判环，需要按轮展开后验证。
- 合法 ring 至少要求有限轮、最近邻或静态可验证拓扑、`slots >= 2` 双缓冲和 slot 生命周期配平。

### 6.6 `write_notify`

`write_notify` 是 fallback 点对点 movement 和 event 底座：

```mlir
ddf.move.write_notify %src -> core(%dst).slot[%slot],
    incr core(%dst).counter[%ctr],
    tag=(%src_id, %segment_id, %epoch)?
```

规范：

- 源在本核 L1，目标是远端 L1 slot。
- 写入完成时递增远端 counter，可附带 source tag / epoch。
- 用户 Alg 层不手写 `write_notify`；它由 `cc.*`、`ddf.ring` 或 fallback lowering 生成。
- 点对点 fallback 必须遵守 slot depth、counter threshold 和 epoch 规则。

## 7. Event and Sync Ops

ddf 的同步模型是 event-driven，而不是默认 barrier。

### 7.1 `on_arrive`

`on_arrive` 表示数据到达后触发局部消费：

```mlir
ddf.on_arrive %stream as (%src, %segment, %payload) {
  ...
}
```

规范：

- 可用于 source-tagged allgather、ring 和 consume-as-arrived fold。
- consumer 必须声明可流式 fold 的语义与到达顺序要求。
- 如果需要 bitwise 复现，可要求固定 drain order 或固定 tree。

### 7.2 `wait_counter`

```mlir
ddf.wait %counter, %N
```

规范：

- `wait` 只等待指定 counter 达到阈值 N。
- counter 必须由恰好 N 个 producer 递增，verifier 静态配平。
- `wait` 不是全局 barrier，不等待无关核。

### 7.3 `epoch`

Persistent kernel 跨 token 复用 slot / counter 时必须使用 epoch：

```text
slot[src][epoch % depth]
ready_bitmap[epoch]
counter[epoch]
```

规范：

- 旧 epoch 的 notify 不能污染新 epoch。
- verifier 检查 `depth >= 最大跨 epoch outstanding`。
- epoch 规则适用于 reduce tree、ring、allgather 和 fallback p2p。

### 7.4 slot lifecycle

Slot 生命周期包括 reserve、remote write、ready、consume、release。

规范：

- producer 写入前，slot 必须已经由 receiver 预留。
- producer 不能覆盖未消费 slot。
- receiver 不能消费未 ready slot。
- slot 等待图必须无资源死锁；ring 需要按轮展开后检查。

## 8. Prefetch and Buffering

ddf 需要表达 local DRAM 波动下的弹性流水。

### 8.1 `prefetch` / `move.dram_to_l1`

```mlir
%tok = ddf.prefetch %src -> %l1buf { distance=..., group=... }
%buf = ddf.move.dram_to_l1 %src -> %l1buf { async }
```

规范：

- prefetch 用于提前暴露 local DRAM 请求，不承诺精确 cycle 到达。
- `move.dram_to_l1` 可多 outstanding，并与 S1 compute overlap。
- prefetch 粒度必须满足 L1 buffer、安全容量和 DRAM burst / alignment 约束。

### 8.2 multibuffer

```mlir
%buf = ddf.buffer.alloc { depth=2, space=l1, role="prefetch" }
```

规范：

- depth=2 表示 double buffer，depth=3 表示 triple buffer。
- 普通 tile buffer 可轮换；carried `reduction_state` 不能被轮换覆盖。
- buffer depth 是 verifier 的容量检查对象，也是 cost model 的 slack knob。

### 8.3 slack window

Cost model 使用 slack window 判断 overlap，而不是固定 cycle 表：

```text
arrival(tile i) in [early, late]
compute(tile i) waits for event completion
buffer depth absorbs jitter
```

prefetch 的目标是平滑 DRAM 波动、增加 overlap slack，而不是把整层编成 cycle-exact 脚本。

## 9. 集合通信可映射性约束

DDF 不是一组通信 API 名称，而是把 Alg 层的分布式语义转化为可验证、可映射、可选择 fallback 的数据流描述。DDF 层的 `cc.allgather / cc.broadcast / cc.multicast / cc.reduce / cc.alltoall / cc.permute / ddf.redistribute` 不能只表达抽象通信语义，还必须携带或可推导出足够的 layout、tiling、core group、src/dst slice pattern、payload、alignment、semantic tier、topology、lowering_policy 和 fallback_policy，使 HW lowering 能判断该通信是否可映射到硬化 NoC collective。

HW 层不是被动接受 DDF op。硬化 collective 对规则地址、规则 payload、规则 core group 和固定 topology 的要求，会反向约束 DDF 层的 placement、tiling、layout 和 movement plan。DDF verifier 必须在进入 HW lowering 前检查这些可映射性条件；若不满足，应选择 pack/unpack、regular body + irregular tail split、`write_notify` fallback，或要求上层改变 placement / layout。

一句话口径：HW collective 的地址规律要求，会把 DDF 从“抽象通信 IR”提升为“带 layout / tiling / address-pattern 描述的 distributed dataflow IR”。这不会把 DDF 降成硬件寄存器级 IR；DDF 不暴露 NoC 指令 encoding、DMA channel 或寄存器细节，只提供 HW collective lowering 所需的结构化通信描述。

### 9.1 `CollectiveDescriptor`

`CollectiveDescriptor` 是集合通信描述符，用于描述 DDF collective 到 HW lowering 所需的结构化信息。

```text
CollectiveDescriptor {
  // A. 语义必需字段：所有 cc.* 都必须形成
  op: allgather | broadcast | multicast | reduce | alltoall | permute
  group: CoreGroup
  src_owner: OwnerMapping
  dst_owner: OwnerMapping
  src_slice_pattern: PerCoreSlicePattern
  dst_slice_pattern: PerCoreSlicePattern
  shard_scheme: block | cyclic | blocked_cyclic | irregular
  tile_shape: Shape
  payload_bytes: integer or symbolic
  semantic_tier: strict_ordered | pairwise_tree | associative_reorderable | commutative_unordered
  lowering_policy: require_hw_collective | prefer_hw_collective | allow_fallback | force_notify
  fallback_policy: pack_unpack | regular_body_tail | write_notify | scalar_tiles | reject

  // B. HW 可映射性字段：尝试硬化 collective lowering 前必须 resolve
  core_order: CoreOrder | derived_from_group
  src_layout: Layout
  dst_layout: Layout
  src_stride: Stride
  dst_stride: Stride
  alignment: bytes
  topology: tree | ring | row | column | mesh | two_level | implementation_chosen

  // C. 后端或 cost model 可补全的选择，但最终 HW lowering 前必须确定
  padding: none | padded | tail_split
}
```

字段含义：

| 字段组 | 字段 | 作用 |
|---|---|---|
| 语义必需字段 | `op / group` | 描述 collective 类型和参与 core group |
| 语义必需字段 | `src_owner / dst_owner` | 描述 movement 前后的 owner mapping |
| 语义必需字段 | `src_slice_pattern / dst_slice_pattern` | 描述每个 core 的发送 / 接收 slice 规律 |
| 语义必需字段 | `shard_scheme / tile_shape` | 描述 DDF tiling 和 shard 粒度 |
| 语义必需字段 | `payload_bytes / semantic_tier` | 描述 payload 规模和 reduce / merge 的数值语义档位 |
| 语义必需字段 | `lowering_policy / fallback_policy` | 描述必须硬化、优先硬化、允许 fallback 或强制 notify，以及 fallback 形态 |
| HW 可映射性字段 | `core_order / src_layout / dst_layout` | 描述 HW collective 判断参与顺序和 layout 所需的信息 |
| HW 可映射性字段 | `src_stride / dst_stride / alignment / topology` | 描述规则地址、对齐和候选 topology |
| 后端或 cost model 可补全字段 | `core_order=derived_from_group`、`topology=implementation_chosen`、`padding=padded/tail_split` | 可先保持 symbolic 或 implementation-chosen，但最终 HW lowering 前必须确定 |

语义必需字段用于判断 collective 的基本语义和可验证性；HW 可映射性字段用于判断能否进入硬化 NoC collective；可补全字段允许 DDF 保留少量后端选择空间。DDF 中的 `cc.*` op 可以直接携带 descriptor，也可以由 placement、layout、tiling、consumer demand 和 `reduction_state` 语义定义推导 descriptor。无论来源如何，每个 `cc.*` op 必须先形成语义必需字段；只有进入硬化 collective lowering 时，才要求 HW 可映射性字段全部 resolve。

### 9.2 `MovementPlan`

`MovementPlan` 是 owner-changing shape/layout transform 或 redistribute 的跨核数据移动计划，描述 owner mapping、per-core tile、pack/unpack、regular body、irregular tail 与 fallback 选择：

```text
MovementPlan {
  logical_transform: transpose | broadcast | reshape | redistribute | custom
  src_placement
  dst_placement
  owner_mapping_before
  owner_mapping_after
  per_src_core_tiles
  per_dst_core_tiles
  required_collective_class
  pack_required: true | false
  unpack_required: true | false
  regular_region
  tail_region
  fallback_policy
}
```

owner-changing `transpose / broadcast / reshape / layout_cast / redistribute` 不能只保留为一个抽象 `ddf.redistribute`。DDF 必须形成可验证的 `MovementPlan`，使 HW lowering 能判断它能否映射到 `alltoall / permute / multicast / broadcast`，或者必须 pack/unpack、regular body + irregular tail split、`write_notify` fallback，或者拒绝当前 layout / placement。

### 9.3 `lowering_policy` 与 `fallback_policy`

`lowering_policy` 表达 DDF 的 lowering intent，但不表达具体硬件指令 encoding：

| policy | 含义 |
|---|---|
| `require_hw_collective` | 必须 lowering 到硬化 collective，不满足可映射性则 verifier error |
| `prefer_hw_collective` | 优先硬化 collective，不满足可映射性则按 fallback_policy 退化 |
| `allow_fallback` | 可直接选择 fallback，不要求先尝试硬化 collective |
| `force_notify` | 强制使用 `write_notify` / event-driven fallback |

`fallback_policy` 描述硬化 collective 不可用时的合法替代：

| policy | 含义 |
|---|---|
| `pack_unpack` | pack 成规则 buffer，执行 collective，再 unpack |
| `regular_body_tail` | regular body 走硬化 collective，irregular tail 走 fallback |
| `write_notify` | 使用点对点 remote write + notify |
| `scalar_tiles` | 用更细粒度 tile / scalar 发送不规则区域 |
| `reject` | 不允许 fallback，要求改变 placement / layout 或报错 |

### 9.4 合法性与收益

集合通信可映射性要区分合法性约束和收益判断。

Legality constraints 不满足时，某个硬化 collective 不能使用：

- 硬件要求 group 是规则 row / column / mesh group；
- payload 必须 uniform 或属于硬件支持的 symbolic uniform；
- src / dst alignment 必须满足；
- src / dst layout 和 stride 必须在硬件支持范围内；
- topology 必须兼容 semantic tier；
- user-defined multi-field merge 不能使用 `hw.noc.reduce(op=sum)` 伪装。

Profitability constraints 不满足时，不一定非法，但可能不值得使用硬化 collective：

- payload 太小；
- pack/unpack 成本超过收益；
- irregular tail 太大；
- ring latency 大于 tree；
- buffer pressure 太高；
- fallback 更简单或更容易与 S0 / S1 overlap。

DDF verifier 负责合法性；cost model 负责收益判断。二者都依赖 `CollectiveDescriptor`，但二者不能混淆：`require_hw_collective` 的合法性失败是 verifier error；`prefer_hw_collective` 的收益判断失败只是 lowering 选择 fallback。

### 9.5 HW 约束对 DDF tiling 的反向影响

HW collective 可映射性可能要求 DDF 调整 tiling，而不是被动接受 Alg 层给出的抽象 shard。DDF 可以做：

- tile normalization；
- padding；
- peeling；
- split regular body + irregular tail；
- change tile_shape；
- change shard granularity；
- choose row-wise / column-wise / two-level topology；
- insert pack/unpack buffer；
- change consumer to shard-aware。

例如 Alg 层只表达 `X shard(axis=0)` 时，DDF 可以选择 `shard(axis=0, scheme=block, tile=128 rows)`，将不整除尾部拆成 irregular tail fallback，以满足 HW collective 对 uniform payload 和 alignment 的要求。HW 约束只反向约束 DDF 的 layout / tiling / movement plan，不改变 Alg 层的数学语义。

## 10. Verifier Rules

Verifier 只判断合法性和安全性，不做性能选择。

1. **memory space 合法**：计算只读写本核 L1；`local_dram` 必须先进入 L1；`batch` 不作为内部 workspace。
2. **placement closure**：`partial<axis, op>` 被 dense / repl consumer 消费前，必须经匹配的 `cc.reduce`、reduce-scatter 或合法 `reduction_state.merge` 路径解析；`shard<axis>` 若被需要 `repl` 的 consumer 消费，必须经 `cc.allgather`、broadcast / multicast 派生路径，或将 consumer 改写为 shard-aware。不得把 `partial` 仅通过 `cc.allgather` 当作最终 dense value 使用；`cc.allgather` 可以收集多个 partial 作为后续 reduce 的输入，但它本身不是 partial 的最终解析语义。
3. **no full-axis materialization**：沿归约轴必须看完整轴的算子，必须经 online `reduction_state`，不得先 materialize 完整轴。
4. **reduction_state 合法性**：Alg state 语义定义必须包含 `fields/init/update/merge/finalize/semantic_tier`；state 恒定大小；`merge` 的语义档位与 lowering 策略匹配；`finalize` 不破坏 `merge` 可结合性。
5. **L1 residency**：标为 `l1` 的激活、中间值、reduction state 不能隐式 spill 到 `local_dram`。
6. **counter 配平**：每个 `wait(counter,N)` 的 counter 恰由 N 个 producer 递增。
7. **slot 生命周期**：slot depth 覆盖最大 outstanding；producer 不覆盖未消费 slot；consumer 不读未 ready slot。
8. **epoch 闭合**：跨 token 复用的 slot / counter / event 必须带 epoch，并检查跨 epoch outstanding。
9. **dataflow 无非法环**：reduce tree 等普通 dataflow 必须无环；`ddf.ring` 按轮展开后检查有限轮、双缓冲和拓扑条件。
10. **资源死锁自由**：slot 等待图无环；有界 buffer 不形成循环占用。
11. **CollectiveDescriptor completeness**：每个 `cc.*` op 必须能形成语义必需字段，包括 `op`、`group`、src/dst owner mapping、src/dst slice pattern、shard scheme、tile shape、payload、semantic tier、lowering_policy 和 fallback_policy。若该 op 进入 HW collective lowering，则必须进一步 resolve HW 可映射性字段，例如 core_order、src/dst layout、stride、alignment、padding 和 topology。若无法 resolve，则不能使用硬化 collective，必须按 lowering_policy 选择 fallback 或报错。
12. **regular address requirement / policy 行为**：`require_hw_collective` 要求 HW 可映射性字段可 resolve 且满足规则 core group、硬件支持的 payload、aligned src/dst address、regular stride、supported layout、supported topology 和 compatible semantic tier，不满足即 verifier error。`prefer_hw_collective` 不满足时进入 fallback_policy。`allow_fallback` 可以不尝试硬化 collective，但仍需有足够信息生成 fallback dataflow。
13. **fallback 显式化**：当 policy 允许 fallback 且硬化 collective 可映射性不满足时，DDF 必须显式选择 `pack_unpack`、`regular_body_tail`、`write_notify`、`scalar_tiles` 或 `reject`，不能继续伪装成无约束硬化 collective。
14. **regular body + irregular tail split**：当大部分区域满足规则 payload / alignment / stride，但尾部不规则时，DDF 可以拆成 regular body 和 irregular tail；regular body 可走硬化 collective，tail 必须有独立 fallback plan。
15. **semantic tier 与 topology 匹配**：`strict_ordered` 不允许 unordered on-arrive merge；`pairwise_tree` 必须使用固定 deterministic tree；`associative_reorderable` 可换 tree / k-ary tree 但仍需满足声明的确定性要求；只有 `commutative_unordered` 可使用 unordered arrival / unordered merge。
16. **owner-changing transform 必须产生 MovementPlan**：对于 owner-changing `transpose`、tensor broadcast、`reshape`、`expand`、`layout_cast`、`ddf.redistribute`，verifier 必须看到合法 `MovementPlan`。若 plan 无法形成，则必须插入 pack/unpack、改变 tiling、选择 fallback，或拒绝当前 placement / layout。
17. **collective compatibility**：选择硬化 collective 时，layout、alignment、stride、packing、payload size、core group、receive layout、topology 和 semantic_tier 必须满足硬件约束。
18. **owner-preserving shape/layout transform**：对于 `transpose`、tensor broadcast、`reshape`、`expand`、`layout_cast` 等 op，verifier 必须计算或保守判断 transform 前后的 owner mapping。若 transform 被标记为 local / layout-only 但 owner mapping 改变，则 verifier 报错；若 transform 需要 owner-changing，则 IR 必须显式包含 movement / redistribution op。
19. **prefetch buffer safety**：prefetch distance、buffer depth、L1 容量和 outstanding request 数必须静态安全。
20. **hint 不改语义**：schedule hint 可影响 tiling、fusion、collective 倾向、lowering_policy 和 fallback_policy，但不得改变通信结构、数值语义档位或 residency 规则。

## 11. Hardware Tile IR

HW 层仍然以每个 core 的本地程序为视角，但该程序可以发起 DMA、prefetch、event wait 和 NoC collective 指令。HW 层不重新推导 collective 的语义，但必须保留承接硬件 collective 的表达面。

### 11.1 tile compute

HW 层 tile compute 承接 DDF 层 `ddf.k.*` 和 `reduce.update/merge/finalize` 的本地 body：

- `k.matmul` -> tile GEMM / Stream-K 变体；
- vector ops -> vector tile kernel；
- `reduce.update @attn_online_state` -> local attention-state tile update；
- `reduce.merge @sum` -> 本地 add / reduce add；
- `reduce.merge @attn_online_state` -> max 对齐、rescale、accumulate。

### 11.2 `load_dram` / `prefetch`

`move.dram_to_l1` 和 `prefetch` lowering 到 HW 层 DMA / load pipeline：

- local DRAM -> L1；
- async prefetch；
- multi-outstanding request；
- double / triple buffer；
- event completion。

prefetch 不承诺全局 cycle-exact 到达，只提供 slack window 和 buffer depth 来吸收 local DRAM 波动。

### 11.3 NoC collective instructions

HW 层必须能表达硬件 NoC collective：

```mlir
hw.noc.broadcast %src, %dst, group=%row_group
hw.noc.multicast %src, %dst, group=%rect_group
hw.noc.allgather %src, %dst, group=%mesh_group
hw.noc.reduce %partial, %out, op=sum, group=%tree_group
hw.noc.wait %event
```

这些不是 Alg 层用户指令，也不是 DDF 层语义本身，而是 DDF 层 `cc.*` lowering 后选择的硬件实现。

### 11.4 fallback `write_notify`

当硬化 collective 的地址、layout、alignment、stride、packing 或 core group 约束无法满足时，lowering 必须回退到 `write_notify` / `on_arrive` 的点对点数据流，而不是伪装成硬件 collective。

## 12. Lowering Requirements to Hardware IR

ddf lowering 到 HW 层时遵守以下边界：

- DDF 层决定通信语义：`cc.allgather`、`cc.reduce`、`cc.broadcast`、`cc.multicast`、`ddf.ring`。
- HW 层承接硬件实现：tile compute、DMA、prefetch、NoC collective、event wait、runtime ABI hook。
- HW 层不重新决定 `partial` 如何解析，也不把 `allgather` 默认拆成普通 load/store loop。

### 12.1 Collective lowering 优先级

`cc.*` lowering 的优先级：

1. 硬件 NoC collective：`hw.noc.broadcast`、`hw.noc.multicast`、`hw.noc.allgather`、`hw.noc.reduce`。
2. collective DMA 或 runtime ABI hook。
3. topology-specific lowering：ring、tiled multicast、mesh-aware tree。
4. fallback `write_notify` 点对点数据流。

示意：

```mlir
hw.noc.broadcast %src, %dst, group=%row_group
hw.noc.multicast %src, %dst, group=%rect_group
hw.noc.allgather %src, %dst, group=%mesh_group
hw.noc.reduce %partial, %out, op=sum, group=%tree_group
hw.noc.wait %event
```

### 12.2 `cc.allgather` lowering requirements

```text
cc.allgather
  -> bulk hardware allgather / broadcast / multicast       // decode 小 payload
  -> ring / tiled multicast / peer-segment stream          // prefill 大 payload
  -> write_notify + on_arrive fallback                     // 硬化约束不满足
```

硬化 allgather 需要规则地址；不满足时不能伪装成硬件 collective，必须 fallback。

### 12.3 `cc.reduce` lowering requirements

```text
cc.reduce @sum
  -> hw.noc.reduce(op=sum) 或 fixed tree / k-ary tree

cc.reduce @attn_online_state
  -> programmable merge tree / runtime hook
  -> write_notify + local merge fallback
  -> 每个节点执行 Alg-registered merge
```

`hw.noc.reduce(op=sum)` 这类硬化 reduce 更适合 `sum`、`max`、`min` 等硬件原生归约。对于 `@attn_online_state.merge` 这类带 running max、rescale 和多字段 state 的 user-defined merge，HW 层通常需要 programmable merge node、runtime hook，或 lowering 成 `write_notify + local merge` 的 reduce tree。除非硬件显式支持该 state merge，不应假设它可以直接 lowering 到普通 `hw.noc.reduce(op=sum)`。

| DDF op | Alg semantics | HW possible lowering |
|---|---|---|
| `cc.reduce @sum` | scalar / vector sum | `hw.noc.reduce(op=sum)` / fixed tree / notify fallback |
| `cc.reduce @max` | scalar / vector max | `hw.noc.reduce(op=max)` / fixed tree / notify fallback |
| `cc.reduce @attn_online_state` | multi-field state merge with rescale | programmable merge node / runtime hook / `write_notify + local merge` |
| `cc.allgather shard` | shard -> repl movement | `hw.noc.allgather` / multicast / ring / notify fallback |
| `cc.broadcast` | cross-core L1 payload movement | `hw.noc.broadcast` / multicast / notify fallback |
| arbitrary user-defined merge | Alg-defined merge body and semantic tier | verifier 判断可 lowering；否则 fallback |

Fallback 路径是合法设计的一部分，不表示语义失败。它只说明当前硬件 collective 不能直接承接该 merge body 或地址形态。

### 12.4 tile compute lowering

`ddf.k.*` 和 `reduce.update/merge/finalize` 的本地 body lowering 到 HW 层 tile IR / PTO-like kernel：

- `k.matmul` -> tile GEMM / Stream-K 变体；
- vector ops -> vector tile kernel；
- `reduce.update @attn_online_state` -> local attention-state tile update；
- `move.dram_to_l1` / `prefetch` -> DMA / load pipeline；
- buffer depth -> double / triple buffer allocation。

HW 层可以在同一个 persistent kernel 中同时包含 tile compute 和 NoC hook，但跨核通信的语义仍来自 ddf。

## 13. Cost Model Hooks

Cost model 不改变语义，只在 verifier 允许的策略空间内选择 lowering：

Cost model 的输入是 verifier 已确认合法的 placement、`CollectiveDescriptor`、`MovementPlan`、buffer / prefetch 约束；输出是 lowering 选择，例如硬化 collective、pack/unpack + collective、regular body + tail、`write_notify` fallback 或改变 consumer 为 shard-aware。Cost model 不改变 Alg 语义，也不绕过 verifier。

- `cc.allgather` 选择 bulk hardware collective、ring、tiled multicast、peer-segment stream 或 fallback p2p；
- `cc.reduce` 选择固定树、k-ary tree、mesh-aware tree、硬化 reduce 或 programmable reduce tree；
- prefetch 选择 tile 粒度、buffer depth、prefetch distance 和 outstanding 数；
- S0 / S1 / S2 overlap 判断使用 slack window，而不是全局固定 cycle 表。
