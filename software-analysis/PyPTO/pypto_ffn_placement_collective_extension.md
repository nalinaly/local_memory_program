# 基于 PyPTO Tensor Graph 的 FFN Placement 增强与 PTO-ISA Collective 支持方案

## 摘要

本文面向当前 PyPTO 的 Tensor Graph 表达能力，讨论如何以 FFN 为例，引入最小必要的 **tensor placement** 表达，并由此自然推导出核间通信需求，最终形成 PTO-ISA 对 `allgather` 与 `allreduce` 两类 collective 指令的支持诉求。

本文的核心观点是：

```text
PyPTO 已经具备 Tensor Graph 级表达基础；
在 FFN 分布式执行中，真正缺失的不是新的 FFN 算子 API，
而是 Tensor 层对 placement 的表达，以及由 placement 内生出的 collective 通信语义。
```

建议的增量路径是：

```text
PyPTO Tensor 增加 placement
  -> FFN matmul / elementwise 传播 placement
  -> shard / partial 触发通信需求
  -> PTO-ISA 支持 allgather / allreduce
  -> WSE NoC 尽量用硬件 broadcast / reduce 加速，必要时用 load-store / point-to-point 兜底
```

本文以 FFN 为例展开，不扩展到其他算子场景。

---

## 1. 问题背景：为什么从 PyPTO Tensor Graph 出发

PyPTO 当前已经具备 Tensor Graph 级的算子表达能力。对于 FFN 这类结构化算子来说，Tensor Graph 是最合适的增强位置，因为 FFN 的分布式执行首先不是 tile 形状问题，而是 tensor 的分布语义问题：

```text
某个 tensor 是复制的，还是切分的？
某个 matmul 的输出是完整结果，还是部分和？
下游是否需要完整 tensor？
何时应该插入 allgather 或 allreduce？
```

因此，本文不从 tile / block 层展开，而只关注 PyPTO Tensor Graph 层的一个关键增强：

```text
Tensor placement metadata
```

也就是让 Tensor 不仅知道：

```text
shape
dtype
op
```

还知道：

```text
这个 tensor 在多个 WSE core / rank 上是复制的、切分的，还是部分和。
```

一旦 PyPTO 能表达 placement，FFN 中的核间通信就不是用户手写出来的，而是由 placement propagation 自然推导出来。

---

## 2. FFN 为什么需要 tensor placement

典型 FFN / MoE expert FFN 可写成：

```text
u = x @ W_up
g = x @ W_gate
h = swiglu(u, g)
y = h @ W_down
```

其中：

```text
x       : [B, H]
W_up    : [H, I]
W_gate  : [H, I]
h       : [B, I]
W_down  : [I, H]
y       : [B, H]
```

在 decode 或小 batch 场景中，`x` 通常较小，而 FFN 权重很大。为了让多个 WSE core 并行执行 FFN，必须把大权重切分到不同 core 上。

一旦切分权重，就会产生一组必须回答的问题：

```text
W_up / W_gate 沿哪个轴切？
h 是每个 core 的局部 shard，还是完整 repl？
W_down 沿哪个轴切？
y 是 shard，还是 partial sum？
下游需要完整 y，还是可以继续消费 shard？
```

如果 PyPTO 只知道 Tensor 的 shape / dtype，而不知道 placement，就无法判断：

```text
某个 matmul 结果是最终 shard，还是 partial；
某个下游 op 是否需要完整输入；
应该插入 allgather，还是 allreduce；
通信应该发生在 FFN 的哪个位置。
```

因此，FFN 分布式执行的必要增量是：

```text
Tensor placement 必须成为 PyPTO Tensor Graph 的一等 metadata。
```

---

## 3. FFN 所需的最小 placement 概念

本文只为 FFN 定义最小 placement 集合。

### 3.1 `repl`

```text
repl
```

表示每个参与 core / rank 都拥有完整 tensor。

FFN decode 中，输入激活 `x` 通常较小，可以复制到所有 core：

```text
x: [B, H], repl
```

### 3.2 `shard(axis)`

```text
shard(axis)
```

表示 tensor 沿某个逻辑轴切分，每个 core / rank 拥有该轴上的一个 slice。

例如：

```text
W_up   : [H, I], shard(axis=I)
W_gate : [H, I], shard(axis=I)
h      : [B, I], shard(axis=I)
```

如果 `W_up / W_gate` 沿 intermediate 轴 `I` 切分，则每个 core 只计算一段 intermediate hidden：

```text
h_local: [B, I/P]
```

### 3.3 `partial(axis, op=sum)`

```text
partial(axis, op=sum)
```

表示当前 tensor 是沿某个被切分收缩轴产生的部分和，还不是最终 dense value。

这里的 `partial` 不是复杂规约机制，只是 FFN matmul 在切分 contraction axis 后产生的最小局部和语义。

例如：

```text
partial_y: [B, H], partial(axis=I, op=sum)
```

当 `h` 沿 `I` 切分，`W_down` 也按同一 `I` 轴切分时，每个 core 只能计算：

```text
partial_y_local = h_local @ W_down_local
```

这些局部结果必须求和才能得到最终 FFN 输出：

```text
y = allreduce_sum(partial_y_local)
```

如果不定义 `partial(axis, op=sum)`，`partial_y_local` 就会看起来像一个普通 `[B,H]` tensor，编译器无法知道它还不是最终结果，也无法从语义上推导出 `allreduce_sum`。

---

## 4. Placement 如何在 FFN 中传播

FFN 中只需要几条基本 propagation 规则。

### 4.1 replicated input × output-sharded weight -> output shard

```text
x:      [B, H], repl
W_up:   [H, I], shard(axis=I)

u = x @ W_up
u:      [B, I], shard(axis=I)
```

同理：

```text
g = x @ W_gate
g: [B, I], shard(axis=I)
```

### 4.2 same-shard elementwise -> same-shard output

```text
u: [B, I], shard(axis=I)
g: [B, I], shard(axis=I)

h = swiglu(u, g)
h: [B, I], shard(axis=I)
```

### 4.3 sharded input × matching input-sharded down weight -> partial output

```text
h:      [B, I], shard(axis=I)
W_down: [I, H], shard(axis=I)

partial_y = h @ W_down
partial_y: [B, H], partial(axis=I, op=sum)
```

### 4.4 shard 被 replicated consumer 使用前需要 allgather

```text
h: [B, I], shard(axis=I)

h_full = allgather(h, axis=I)
h_full: [B, I], repl
```

### 4.5 partial 被 replicated consumer 使用前需要 allreduce

```text
partial_y: [B, H], partial(axis=I, op=sum)

y = allreduce_sum(partial_y)
y: [B, H], repl
```

因此，PyPTO 不需要用户显式写通信。通信来自 placement：

```text
shard -> repl demand         => allgather
partial(sum) -> repl demand  => allreduce_sum
```

---

## 5. FFN 展开方式一：AllReduce 路径

这是更接近经典 tensor parallel FFN 的路径。

### 5.1 Placement 选择

```text
x       : [B, H], repl

W_up    : [H, I], shard(axis=I)
W_gate  : [H, I], shard(axis=I)

u       : [B, I], shard(axis=I)
g       : [B, I], shard(axis=I)
h       : [B, I], shard(axis=I)

W_down  : [I, H], shard(axis=I)

partial_y : [B, H], partial(axis=I, op=sum)
y         : [B, H], repl
```

### 5.2 本地计算

每个 core 只持有 intermediate 轴的一段：

```text
I_local = I / P
```

本地计算：

```text
u_local = x @ W_up_local
g_local = x @ W_gate_local
h_local = swiglu(u_local, g_local)

partial_y_local = h_local @ W_down_local
```

由于 `W_down_local` 只覆盖 `I` 的一段，所以：

```text
partial_y_local
```

只是最终 `y` 的部分和。

最终需要：

```text
y = allreduce_sum(partial_y_local)
```

### 5.3 Tensor Graph 视角

```text
x(repl)
  -> matmul W_up(shard I)    -> u(shard I)
  -> matmul W_gate(shard I)  -> g(shard I)
u,g -> swiglu                -> h(shard I)
h(shard I), W_down(shard I)
  -> matmul                  -> partial_y(partial sum over I)
partial_y
  -> allreduce_sum           -> y(repl)
```

### 5.4 为什么这里需要 allreduce

每个 core 产生相同输出 shape `[B, H]` 的部分和：

```text
core 0: partial_y_0 = sum over I_0
core 1: partial_y_1 = sum over I_1
...
core P-1: partial_y_P-1 = sum over I_P-1
```

最终：

```text
y = partial_y_0 + partial_y_1 + ... + partial_y_P-1
```

因此需要：

```text
allreduce_sum
```

而不是 gather。

---

## 6. FFN 展开方式二：AllGather 路径

AllGather 路径适用于另一种 placement 选择：在 down projection 前先把 `h` 收集成完整 intermediate，再让每个 core 计算输出 hidden 的一段。

### 6.1 Placement 选择

```text
x       : [B, H], repl

W_up    : [H, I], shard(axis=I)
W_gate  : [H, I], shard(axis=I)

u       : [B, I], shard(axis=I)
g       : [B, I], shard(axis=I)
h       : [B, I], shard(axis=I)

h_full  : [B, I], repl      # allgather 后得到

W_down  : [I, H], shard(axis=H)

y_shard : [B, H], shard(axis=H)
```

如果下游需要完整 `y`，还可以继续：

```text
y = allgather(y_shard, axis=H)
```

但本路径的核心通信诉求是：

```text
h_shard -> h_full
```

### 6.2 本地计算

每个 core 本地先计算 intermediate shard：

```text
u_local = x @ W_up_local
g_local = x @ W_gate_local
h_local = swiglu(u_local, g_local)
```

此时：

```text
h_local: [B, I/P]
```

如果 `W_down` 沿输出 hidden 轴 `H` 切分，每个 core 持有：

```text
W_down_local: [I, H/P]
```

它需要完整 `h` 才能计算自己的输出 shard：

```text
y_local = h_full @ W_down_local
```

因此必须先做：

```text
h_full = allgather(h_local, axis=I)
```

### 6.3 Tensor Graph 视角

```text
x(repl)
  -> matmul W_up(shard I)    -> u(shard I)
  -> matmul W_gate(shard I)  -> g(shard I)
u,g -> swiglu                -> h(shard I)

h(shard I)
  -> allgather(axis=I)       -> h_full(repl)

h_full(repl), W_down(shard H)
  -> matmul                  -> y_shard(shard H)
```

可选：

```text
y_shard(shard H)
  -> allgather(axis=H)       -> y(repl)
```

### 6.4 为什么这里需要 allgather

因为 `h` 是沿 intermediate 轴切分的：

```text
core 0: h[:, I_0]
core 1: h[:, I_1]
...
core P-1: h[:, I_P-1]
```

而 down projection 的每个输出 shard：

```text
y[:, H_p]
```

依赖完整 intermediate：

```text
h[:, 0:I]
```

所以必须把各 core 的 `h_local` 拼成：

```text
h_full: [B, I]
```

这就是：

```text
allgather over I
```

---

## 7. AllReduce 与 AllGather 两种路径对比

| 维度 | AllReduce 路径 | AllGather 路径 |
|---|---|---|
| W_up / W_gate | shard(axis=I) | shard(axis=I) |
| h placement | shard(axis=I) | shard(axis=I) |
| W_down placement | shard(axis=I) | shard(axis=H) |
| down projection 输入 | h shard | allgather 后 h repl |
| down projection 输出 | partial_y [B,H] | y_shard [B,H/P] |
| 核间通信 | allreduce_sum(partial_y) | allgather(h_shard)，可选 allgather(y_shard) |
| 输出 placement | repl | shard(axis=H) 或 repl |
| 优点 | 避免 materialize full h；输出直接 repl | 避免 partial sum；输出可保持 hidden shard |
| 代价 | allreduce payload 是 [B,H] | allgather payload 是 [B,I]，通常 I > H |
| 适用 | FFN 输出需要 repl；经典 row-parallel down | 下游可接受 H shard；或某些特殊 layout / pipeline 场景 |

通常大模型 FFN 中：

```text
I >> H
```

因此 `allgather(h)` 的通信量可能大于 `allreduce(y)`。但本文不做固定策略判断，PyPTO 可以根据目标硬件、batch、rank 数、buffer 容量和下游 placement 选择路径。

本文重点是：

```text
只要 PyPTO 支持 tensor placement，
FFN 分布式执行就会自然内生出 allgather / allreduce 两类 collective 需求。
```

---

## 8. PTO-ISA 对 AllGather / AllReduce 的支持诉求

PTO-ISA 不需要一开始暴露复杂 collective 语义全集。对于本文的 FFN 场景，核心只需要两类能力：

```text
allgather
allreduce_sum
```

并且它们在 WSE 硬件上应当遵循同一个原则：

```text
优先利用 WSE NoC 提供的硬件 broadcast / reduce 加速指令；
在硬件 collective 不满足条件时，提供 load-store / point-to-point 兜底 lowering。
```

### 8.1 AllGather 支持诉求

AllGather 的语义是：

```text
每个 core 持有全局 tensor 沿某个 axis 的一个 shard；
allgather 后，每个 core 得到完整 tensor。
```

FFN 中典型用途：

```text
h:      [B,I], shard(axis=I)
h_full: [B,I], repl

h_full = allgather(h, axis=I)
```

PTO-ISA 层可以有两种实现路径：

```text
路径 A：硬件加速路径
  使用 WSE NoC broadcast / multicast 能力；
  各 core 的 shard 按 rank / slice 顺序分发给其他 core；
  最终每个 core materialize 完整 h_full。

路径 B：load-store 兜底路径
  使用已有 point-to-point load/store 或 send/recv；
  按 shard 顺序逐段搬运；
  编译器负责生成 segment offset 和目标 buffer 写入。
```

因此，PTO-ISA 对 allgather 的最低要求是：

```text
能表达 shard -> repl 的 collective 语义；
能在硬件 broadcast 可用时映射到 NoC broadcast / multicast；
能在硬件 broadcast 不可用时退化到 load-store / p2p 搬运。
```

### 8.2 AllReduce 支持诉求

AllReduce 的语义是：

```text
每个 core 持有同 shape 的 partial tensor；
allreduce_sum 后，每个 core 得到所有 partial 的 sum。
```

FFN 中典型用途：

```text
partial_y: [B,H], partial(axis=I, op=sum)
y:         [B,H], repl

y = allreduce_sum(partial_y)
```

PTO-ISA 层同样可以有两种实现路径：

```text
路径 A：硬件加速路径
  使用 WSE NoC 提供的硬件 reduce / allreduce 加速能力；
  对 partial_y 做 sum；
  将最终 y 分发或写回到所有参与 core。

路径 B：load-store 兜底路径
  使用 point-to-point load/store 或 send/recv；
  由编译器生成 tree reduce、ring reduce 或 reduce-to-one + broadcast；
  reduce 本身可由本地 tile compute 完成。
```

因此，PTO-ISA 对 allreduce 的最低要求是：

```text
能表达 partial(sum) -> repl 的 collective 语义；
能在硬件 reduce 可用时映射到 NoC reduce / allreduce；
能在硬件 reduce 不可用时退化到 load-store / p2p + 本地累加。
```

### 8.3 对 WSE NoC 的要求

从 PyPTO FFN placement 增强出发，对 WSE NoC 的直接要求是：

```text
1. 支持 broadcast / multicast 类硬件加速，用于 allgather；
2. 支持 reduce / allreduce 类硬件加速，用于 allreduce_sum；
3. 在硬件 collective 受 layout、payload、alignment、core group 限制时，允许编译器回退到 load-store / point-to-point 通信；
4. collective 与 fallback 都应能被 PyPTO lowering 到统一的 PTO-ISA 通信语义下。
```

也就是说，PyPTO 层不应该关心最终到底是：

```text
native NoC collective
or
load-store fallback
```

PyPTO 只需要表达：

```text
allgather
allreduce_sum
```

具体由 PTO-ISA lowering / WSE backend 决定。

---

## 9. 最终结论

基于当前 PyPTO 能力，只面向 FFN 场景，最小增量扩展路径可以概括为：

```text
给 PyPTO Tensor 增加 placement；
让 FFN matmul / elementwise 传播 placement；
让 communication 从 placement 和 consumer demand 中自动内生；
最终把 allgather / allreduce_sum 作为 PTO-ISA 层的第一类 collective 语义。
```

两条典型路径分别是：

```text
AllReduce 路径：
  W_up / W_gate split I
  h shard I
  W_down split I
  y partial sum
  allreduce_sum -> y repl
```

```text
AllGather 路径：
  W_up / W_gate split I
  h shard I
  allgather h -> h repl
  W_down split H
  y shard H
  optional allgather y -> y repl
```

由此得到的关键设计诉求是：

```text
PyPTO 层：
  需要 placement metadata；
  需要基于 placement 推导 shard / partial；
  需要由 shard -> repl 推导 allgather；
  需要由 partial(sum) -> repl 推导 allreduce_sum。

PTO-ISA / WSE backend 层：
  allgather 优先映射到 NoC broadcast / multicast；
  allreduce_sum 优先映射到 NoC reduce / allreduce；
  不满足硬件 collective 条件时，使用 load-store / point-to-point 兜底。
```

这就是基于当前 PyPTO 能力、只面向 FFN 场景的 placement 增强与 PTO-ISA collective 支持方案。
