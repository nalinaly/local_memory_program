# WSE 算子示例：FFN / FlashAttention / Ring / DeepSeek

## 1. 示例文档定位

本文用 FFN、FlashAttention、Ring / KV shard 三个代表场景验证主文档中的语言要求，并用 DeepSeek decode 一层做真实模型映射。它不重复硬件背景、主文档总论或完整 ddf IR 规范；IR 细节见 [wse_ir_and_hardware_mapping.md](./wse_ir_and_hardware_mapping.md)，`reduction_state` 形式化见 [wse_appendix_and_open_issues.md](./wse_appendix_and_open_issues.md)。

三个场景的共同问题是：L1 放不下某类操作数时，沿哪根轴切，产生什么 placement / partial，用什么 `reduction_state` 和 movement 消解。

## 2. 统一分析模板

每个场景按以下问题组织：

1. 放不下什么？
2. 切哪根轴？
3. placement 如何表达？
4. 是否产生 partial？
5. 使用什么 `reduction_state`？
6. 使用什么 movement？
7. 第二层 ddf IR 如何表达？
8. 第三层如何 lowering？
9. verifier 检查什么？
10. cost model 关注什么？
11. 该场景证明了哪条语言要求？

## 3. FFN：权重过大

### 3.1 场景结论

decode 纯权重路径中，激活很小，主要压力是权重。FFN 的典型权重如 expert `w1/w3[3072,7168]`、`w2[7168,3072]` 需要 weight-stationary 摊到多核；切完后权重本身是 `shard`，不是 `partial`。只有沿收缩轴切计算时，输出才成为 `partial`。

| 问题 | 答案 |
|---|---|
| 放不下什么 | 权重 |
| 切哪根轴 | split-k 切收缩轴，或 split-n 切输出轴 |
| placement | 权重 `shard<k>` 或 `shard<n>`；激活默认 `repl@l1` 或 derived shard |
| 是否产生 partial | split-k 产生 `partial<k,sum>`；split-n 本身不产生 sum partial |
| `reduction_state` | `sum` 退化态 |
| movement | split-k 用 `cc.reduce`；split-n 可能把通信压力前移为输入激活 `cc.allgather`，或要求 consumer shard-aware |

### 3.2 split-k 与 split-n

`out = h · w2^T`，`w2[hidden, inter]` 有两种主要切法：

- **split-k**：切收缩轴 inter。每核算出 hidden 的部分和，输出是 `partial<inter,sum>`，末端一次 `cc.reduce @sum`。
- **split-n**：切输出轴 hidden。每核算最终 hidden 片段，输出是 `shard<hidden>`，本身不产生 sum partial。
  如果 `w2` 的输入 `h` 来自上游 inter shard，而当前 down projection 需要完整 inter 参与本地收缩，则编译器需要在 `h` 上推导 `cc.allgather`，或选择改写成 shard-aware 的 down projection。

用户第一层只表达权重 placement 意图，不手写 `allgather`、`reduce`、`send` 或 `wait`。collective 是第二层 ddf 的 derived op。

### 3.3 ddf IR 摘要

策略 A，split-k：

```mlir
%yp = ddf.stream axis=inter, carry=%partial0 {
^stage(%i, %acc):
  %w1t, %w3t, %w2t = ddf.move.dram_to_l1 ...
  %g = ddf.k.matmul %x, %w1t
  %u = ddf.k.matmul %x, %w3t
  %h = ddf.k.swiglu %g, %u
  %acc1 = ddf.k.matmul %h, %w2t { acc=%acc }
  ddf.yield %acc1
}
%out = ddf.cc.reduce %yp, @sum, out=repl
```

策略 B，split-n：

```mlir
%h = ddf.stream axis=inter { ... } : shard<inter>@l1
%hf = ddf.cc.allgather %h { async } : repl@l1
%y = ddf.stream axis=inter, carry=ddf.zero {
^tile(%j, %acc):
  %w2t = ddf.move.dram_to_l1 %w2[hidden, inter[%j]]
  ddf.yield ddf.k.matmul %hf[inter[%j]], %w2t { acc=%acc }
}
```

这里的 `cc.allgather` 是 placement propagation 与 consumer demand 推导的第二层语义 op，用来解析 `shard<inter>` 输入供本地收缩使用；它不是 `partial<axis,op>` 的最终解析语义。第三层可 lower 到硬件 bulk allgather / broadcast / multicast，prefill 大 payload 时也可 lower 到 tiled / ring，fallback 才是 `write_notify` 点对点数据流。

### 3.4 第三层 lowering

| 第二层 op | 第三层实现倾向 |
|---|---|
| `ddf.k.matmul` | tile GEMM / Stream-K 变体 |
| `move.dram_to_l1` | local DRAM -> L1 DMA / prefetch + double buffer |
| `cc.reduce @sum` | `hw.noc.reduce(op=sum)`、fixed tree / k-ary tree，或 fallback notify tree |
| `cc.allgather` | `hw.noc.allgather` / broadcast / multicast / runtime ABI hook，fallback `write_notify` |

### 3.5 verifier 与 cost model

Verifier 检查：

- `partial<k,sum>` 当 dense 用前必须经 `cc.reduce`。
- `h` 若由 `cc.allgather` 流式消费，source tag / epoch / slot 必须配平。
- 中间激活和 partial state 驻留 L1，不隐式 spill 到 local DRAM。

Cost model 比较：

- split-k 的末端 reduce 搬小结果；
- split-n 的前端 allgather 搬中间激活；
- collective 是否能藏在下一段权重 S0 加载下。

### 3.6 证明的语言要求

FFN 证明了 placement 会推出 collective。`sum` 退化态、`partial` 类型、`cc.reduce`、shard movement 和硬件 collective lowering 都是必要表达面。

## 4. FlashAttention：中间值过大

### 4.1 场景结论

FlashAttention 的问题不是权重，而是中间分数矩阵 `S=QK^T` 放不下 L1。解决方式是沿 softmax reduction axis streaming，不 materialize 完整 score matrix。

| 问题 | 答案 |
|---|---|
| 放不下什么 | 中间值 `QK^T` |
| 切哪根轴 | softmax reduction axis，通常是 KV / Sk 轴 |
| placement | Q 通常 `repl@l1`；K/V 可在本核 local DRAM 中 stream |
| 是否产生 partial | 单核容量 streaming 不产生跨核 partial |
| `reduction_state` | `online_softmax` 满配态 |
| movement | `ddf.stream` |

### 4.2 online_softmax state

`online_softmax` 的 state 通常是：

```text
state = (m, l, acc)
```

其中：

- `m` 是 running max；
- `l` 是 running sum；
- `acc` 是未归一化的 weighted output accumulator。

`update` 吃一块 logits 和 values，做 running-max rescale；`finalize` 最后做 `acc / l`。`merge` 用于跨核或跨段 state 合并，但单核 Flash 内核可以只使用 `update` 和 `finalize`。

### 4.3 ddf IR 摘要

```mlir
%st0 = ddf.reduce.init @online_softmax
%st = ddf.stream axis=Skv, carry=%st0 {
^blk(%j, %s):
  %Kb, %Vb = ddf.move.dram_to_l1 %K[%j], %V[%j]
  %s1 = ddf.reduce.update @online_softmax, %s, (%Q, %Kb, %Vb), %scale
  ddf.yield %s1
}
%O = ddf.reduce.finalize @online_softmax, %st
```

这个片段没有 `cc.*`。这是容量 streaming 轴的纯态。真实 decode 如果 KV cache 本身跨核 shard，则每核先运行这段 per-core Flash，再用第三个场景中的 `cc.reduce @online_softmax` 合并各核 state。

### 4.4 第三层 lowering

第三层是单核在线 softmax tile kernel：

- `move.dram_to_l1` 预取 K/V tile；
- `k.matmul` 计算局部 logits；
- vector ops 做 row max、exp、row sum；
- accumulator 按 running max rescale；
- buffer depth 用 double / triple buffer 吸收 DRAM 波动。

### 4.5 verifier 与 cost model

Verifier 检查：

- 不允许 materialize 完整 `QK^T`；
- `online_softmax` state 大小恒定；
- carried state 驻留 L1；
- `finalize` 与 `merge` 不混淆。

Cost model 关注：

- KV tile 大小；
- prefetch distance；
- L1 buffer depth；
- `update` 是否能与 K/V S0 流重叠。

### 4.6 证明的语言要求

FlashAttention 证明了 `reduction_state` 是 full-axis op 在线化的核心。它也证明了 streaming 的根因可以只是容量，而不一定是跨核通信。

## 5. Ring / KV shard：输入或 KV cache 过大

### 5.1 场景结论

当 KV cache 或 Q/K/V 输入本身放不下单核时，需要沿 seqlen 轴切到多核。每核内部仍运行 FlashAttention 的在线 update；外层 movement 决定 KV 段如何跨核参与计算，或各核 state 如何合并。

| 问题 | 答案 |
|---|---|
| 放不下什么 | 输入 Q/K/V 或 KV cache |
| 切哪根轴 | seqlen / S 轴 |
| placement | `shard<S>` |
| 是否产生 partial | decode KV shard 产生 per-core state，需 merge；prefill ring 每核输出不同段，通常不做全局 merge |
| `reduction_state` | `online_softmax` 满配态 |
| movement | decode 用 merge tree / `cc.reduce`；prefill 用 `ddf.ring` |

### 5.2 decode merge tree 与 prefill ring

两种 topology：

- **decode merge tree**：query 复制，KV cache `shard<S>`。每核对本地 KV 段运行 Flash，得到局部 `(m,l,acc)` state，再用 `cc.reduce @online_softmax` 合并。
- **prefill ring**：Q 和 KV 都 `shard<S>`。KV 段沿 ring 流动，每轮到达后对本核 Q 段做 `online_softmax.update`，最终每核得到自己的输出段。

Ring 是 movement 拓扑，不是 `reduction_state` 本身。`reduction_state` 只定义 state 怎么 update / merge / finalize。

### 5.3 ddf IR 摘要

prefill ring 的核心形态：

```mlir
%st0 = ddf.reduce.init @online_softmax
%st = ddf.ring axis=core, rounds=%P, slots=2,
               carry=%st0, init_payload=%kv_local {
^round(%r, %kv_cur, %s):
  ddf.move.write_notify %kv_cur -> next_neighbor,
      %slot[(%r+1) mod 2], incr %nbr_ctr
  %s1 = ddf.reduce.update @online_softmax, %s, (%Q_local, %kv_cur), %scale
  ddf.wait %my_ctr, 1
  %kv_next = ddf.slot_read %slot[(%r+1) mod 2]
  ddf.yield (%kv_next, %s1)
}
%O = ddf.reduce.finalize @online_softmax, %st
```

decode merge tree 则是：

```mlir
%st_local = ddf.stream axis=Skv_local { ... reduce.update @online_softmax ... }
%st_global = ddf.cc.reduce %st_local, @online_softmax, out=repl
%O = ddf.reduce.finalize @online_softmax, %st_global
```

### 5.4 第三层 lowering

| 第三层角色 | Flash stream | Ring |
|---|---|---|
| per-core 在线核 | online-softmax tile kernel | 同一份 kernel |
| 外层循环 | KV tile stream | ring rounds |
| 双缓冲源 | local DRAM -> L1 K/V tile | ring slot，写槽和算槽分离 |
| 数据移动 | S0 | S2 `write_notify` / NoC ring / runtime hook |

### 5.5 verifier 与 cost model

Verifier 检查：

- `ddf.ring` 不能按折叠图直接判死锁，需按轮展开；
- `rounds` 有限；
- `slots >= 2`；
- slot / counter / epoch 配平；
- source tag 足够支持 consumer。

Cost model 关注：

- decode 用树还是硬化 reduce；
- prefill ring 是否比 all-to-all / broadcast 更贴合 mesh；
- payload 粒度是否足够大，值得 peer-segment 流式；
- S2 是否能被 per-round compute 掩盖。

### 5.6 证明的语言要求

Ring / KV shard 证明了 movement 必须是一等语义，且 `on_arrive` / notify / slot / epoch 是跨核流水的一部分，不是低层实现细节。

## 6. Shape/Layout Transform 示例：transpose 与 broadcast

### 6.1 transpose：owner-preserving

```text
X: [M, N], placement = shard(axis=0)
Y = transpose(X): [N, M], placement = shard(axis=1)
```

输入按 M 轴切分。transpose 后，原 M 轴变成输出的 axis=1。如果输出 placement 也随轴变换为 `shard(axis=1)`，则每个元素的 owner core 不变。该操作可 lowering 为 `ddf.local_transpose` + placement metadata update，不需要跨核 movement。

### 6.2 transpose：owner-changing

```text
X: [M, N], placement = shard(axis=0)
Y = transpose(X): [N, M], placement = shard(axis=0)
```

输入按 M 切分，输出要求按 N 切分，元素 owner 发生变化。该操作不能作为普通 transpose lowering，必须显式表达为 `ddf.local_transpose` + `ddf.redistribute` / `cc.alltoall` / `cc.permute`。

### 6.3 tensor broadcast：owner-preserving

```text
x: [M, 1], placement = shard(axis=0)
y = broadcast(x): [M, N], placement = shard(axis=0)
```

每个 core 持有一段 M，对应输出也仍按 M 切分。每个 core 已经拥有生成本地输出 shard 所需的 `x`，因此可以 lowering 为 `ddf.local_broadcast`。

### 6.4 tensor broadcast：owner-changing

```text
x: [M, 1], placement = shard(axis=0)
y = broadcast(x): [M, N], placement = replica
```

输出要求每个 core 拥有完整 `[M,N]`，但每个 core 原来只拥有一段 M。该操作需要 `cc.allgather` / `cc.broadcast` / `cc.multicast` 后再 `ddf.local_broadcast`，不能作为普通 tensor broadcast。

### 6.5 bias broadcast

合法 local broadcast：

```text
x: [M, N], placement = shard(axis=0)
bias: [N], placement = replica
y = x + bias
```

`bias` 是 replica，每个 core 都拥有完整 bias。bias broadcast 到 `[M_local,N]` 是 `ddf.local_broadcast`，不需要通信。

需要 movement 或 shard-aware 改写：

```text
x: [M, N], placement = shard(axis=0 over M)
bias: [N], placement = shard(axis=0 over N)
y = x + bias
```

每个 core 的 `x` shard 需要完整 N 维 bias，但 bias 被按 N 切分。此时需要 `cc.allgather(bias)` + `ddf.local_broadcast`，或将 add 改写为与 bias shard 兼容的 shard-aware consumer。

## 7. DeepSeek decode 一层映射

### 7.1 Scope

本节只做映射表，说明 DeepSeek V4 decode 一层的算子如何落入三类场景或“不切”。它不是第二篇主文档，也不展开完整三层 capstone。

### 7.2 Tensor / Weight Residency Assumption

| 类别 | 默认 residency / placement |
|---|---|
| 权重大张量 | `shard@local_dram`，weight-stationary |
| KV cache / compressed KV | 沿 S 或压缩块 `shard<S>@local_dram` |
| 单 token 激活 / residual / HC 流 | `repl@l1` |
| 小权重 / norm / RoPE / gate | 可 `repl`，用空闲 S1 换掉 S2 |

### 7.3 Which Scenario Each Operator Belongs To

| 算子 / 模块 | 放不下什么 | 归属场景 | 典型切法 | `reduction_state` | collective |
|---|---|---|---|---|---|
| `wq_a` q 低秩下投影 | 权重 | 场景一 | split-k | `sum` | 小 all-reduce，可藏 S0 |
| `wq_b` q 上投影 | 权重 | 场景一 | split-n | 无 | q allgather，KB 级 |
| `wkv` 当前 token KV 投影 | 小权重 | 不切 / 场景一变体 | repl 或 split-k | `sum` 若 split-k | replica 免通信或 tiny reduce |
| RoPE | 小激活 | 不切 | repl | 无 | 无 |
| indexer 压缩+打分 | 中间分数 | 场景二 | 压缩块轴 streaming | `online_softmax` / LSE | indexer reduce |
| 稀疏注意力 over top-1152 | 中间分数 / KV cache | 场景二 + 场景三 | Sk streaming / S shard | `online_softmax` | 段合并 reduce |
| `wo_a` / `wo_b` 输出投影 | 权重 | 场景一 | split-k | `sum` | all-reduce |
| MoE gate | 小权重 | 不切 / repl router | repl | 无 | 无 |
| MoE expert FFN | 权重 | 场景一 | up/gate split-n，down split-k | `sum` | expert partial 合并一次 reduce |
| RMSNorm / residual / HC | 小激活 | 不切 | repl | 局部 sum 或 map | 无 |

### 7.4 Collective Count

按现有材料，decode 一层关键结构性 collective：

- ratio=128 层：三处，注意力段合并、`wo_b` 输出、MoE down / expert 合并。
- ratio=4 层：四处，在 ratio=128 的基础上增加 indexer reduce。

这些 collective 都由 placement 和 partial 推导，不是用户手写。解析为 `repl` 后，HC residual 流可以保持 `repl@l1`，层间不再额外 gather。

### 7.5 Open Issues

DeepSeek 中 top-k block selection、MoE expert routing 属于数据依赖 dispatch。它们决定地址集合，不是 online reduction monoid 本身；本文把它们列为正交扩展，不把它们算作第四类“L1 放不下什么”的容量场景。

## 8. 三个场景覆盖了哪些语言要求

| 语言要求 | FFN | FlashAttention | Ring / KV shard | DeepSeek 映射 |
|---|---|---|---|---|
| placement | split-k / split-n | Q repl, K/V stream | `shard<S>` | 全层 placement 推导 collective |
| partial | split-k 输出 | 单核无 partial | decode KV shard 产生 per-core state | 注意力段合并、输出投影、MoE down |
| `reduction_state` | `sum` | `online_softmax` | `online_softmax` | 两者都出现 |
| movement | `cc.reduce` / `cc.allgather` | `ddf.stream` | `cc.reduce` / `ddf.ring` | 所有关键 collective derived |
| event pipeline | reduce tree / gather async | prefetch completion | `write_notify` / `on_arrive` / slot | 跨算子保持 repl residual |
| hardware collective | reduce / allgather | 主要 DMA + tile kernel | reduce / ring / fallback | NoC collective 由 ddf lowering |

三场景覆盖的是三类容量压力：权重、中间值、输入 / KV。数据依赖 dispatch 是另一根轴，放到开放问题中处理。
