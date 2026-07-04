# wse_operator_examples.md 重构执行计划

## 0. 本计划目的

本计划用于指导 Codex 专门重构：

```text
docs/wse_operator_examples.md
```

本轮不重构主文档，不重构 IR/硬件映射文档，也不改变当前“四文档 + README”的总体结构。

当前判断：

- `wse_operator_language_requirements.md` 基本可用；
- `wse_ir_and_hardware_mapping.md` 基本可用；
- `wse_operator_examples.md` 方向对，但还没有真正成为 `wse_ir_and_hardware_mapping.md` 的配套示例手册；
- 当前示例文档更像“FFN / Flash / Ring / Shape / DeepSeek 的场景摘要”，而不是“第一层语义 → 第二层 ddf IR → 第三层 hardware lowering → verifier / cost model”的 casebook。

本轮目标：

> 将 `wse_operator_examples.md` 重构为 `wse_ir_and_hardware_mapping.md` 的案例手册。
> 每个示例必须从第一层 tensor 语义出发，展示 placement propagation、partial / owner mapping、第二层 ddf IR、verifier 命中规则、第三层 hardware lowering、cost model 关注点，并显式标注“对应 IR 规则”。

---

## 1. 采用的重构方向

本轮采用“方向 B”：

```text
基础 IR 规则示例
+ 综合算子示例
+ DeepSeek 轻量组合映射
+ 每个示例强制带“对应 IR 规则”
```

也就是说，文档不再单纯按：

```text
FFN / Flash / Ring / Shape / DeepSeek
```

组织，而是改成：

```text
1. 示例文档定位与统一模板
2. 基础 IR 规则示例
3. 综合算子示例
4. DeepSeek decode 组合映射
5. 示例覆盖的 IR 规则总表
```

这样既保留 FFN / Flash / Ring / DeepSeek 的算法直觉，又能让文档真正贴合 `wse_ir_and_hardware_mapping.md`。

---

## 2. 重构后的建议目录

请将 `docs/wse_operator_examples.md` 重构为以下目录。

```text
# WSE 算子示例：从第一层语义到 ddf IR / Hardware Lowering

1. 示例文档定位与阅读方式
   1.1 本文是 wse_ir_and_hardware_mapping.md 的 casebook
   1.2 统一示例模板
   1.3 示例中的三层记号

2. 基础 IR 规则示例
   2.1 Matmul split-k：shard<k> → partial<k,sum> → cc.reduce
   2.2 Matmul split-n：shard<n> → shard output；必要时 cc.allgather 输入
   2.3 partial 不能用 allgather 解析的反例
   2.4 owner-preserving transpose
   2.5 owner-changing transpose → redistribute / all-to-all
   2.6 owner-preserving tensor broadcast
   2.7 owner-changing tensor broadcast → allgather / broadcast / multicast
   2.8 tensor broadcast vs NoC broadcast
   2.9 sum 硬化 reduce vs online_softmax programmable merge
   2.10 on_arrive / notify：前同步与后并发的最小例子

3. 综合算子示例
   3.1 FFN：权重过大，split-k / split-n 两种策略
   3.2 FlashAttention：中间值过大，online_softmax streaming
   3.3 KV shard / Ring：输入或 KV cache 过大，movement 拓扑

4. DeepSeek decode 一层轻量组合映射
   4.1 DeepSeek 不是第四类机制，而是前述 case 的组合
   4.2 模块 → 触发 IR 规则 → 复用示例 case
   4.3 一期不覆盖项

5. 示例覆盖的 IR 规则总表
```

---

## 3. 文档定位必须重写

请在文档开头加入明确定位。

建议正文：

```text
本文不是新的设计说明，也不是算法教程，而是 `wse_ir_and_hardware_mapping.md` 的示例手册。每个示例都从第一层 tensor 语义出发，展示 placement propagation 如何产生 `shard / partial / owner-changing`，第二层 ddf IR 如何显式表达 movement / reduction / event，第三层如何 lowering 到 local tile compute、DMA、NoC collective 或 fallback `write_notify`。

阅读本文时，应先理解主文档中的语言新要求，再把本文作为 IR 规则的实例化参考。本文不重复主文档的总体论证，也不重复完整 IR spec。
```

---

## 4. 统一示例模板

每个示例都必须使用统一模板。

模板如下：

```text
### Case X：标题

#### 第一层语义
描述用户或 DSL 层看到的逻辑算子，例如：
`out = h @ w2.T`
`Y = transpose(X)`
`y = x + bias`

#### 输入 dtensor / placement
列出输入 tensor 的 shape、placement、memory space。

#### placement propagation / owner mapping
说明 placement 如何传播，是否产生 partial，是否 owner-preserving。

#### 第二层 ddf IR
给出简化 ddf IR 或伪 IR。不要写过长代码，但必须展示关键 op。

#### verifier 命中规则
列出 verifier 需要检查的规则。

#### 第三层 hardware lowering
说明可能 lowering 到：
- local tile compute
- local transpose / local broadcast
- load_dram / prefetch
- hw.noc.broadcast / multicast / allgather / reduce
- programmable merge node / runtime hook
- write_notify fallback

#### cost model 关注点
说明 S0 / S1 / S2、payload、地址规律、slot、buffer、prefetch 等关注点。

#### 对应 IR 规则
列出对应 `wse_ir_and_hardware_mapping.md` 中的规则名或章节名。
```

注意：

- 不需要每个示例都写很长；
- 但每个示例必须有“对应 IR 规则”；
- 如果某一项不适用，应写“无”或“本例不触发”，不要省略。

---

## 5. 基础 IR 规则示例重构要求

### 5.1 Case：Matmul split-k

目的：

展示 `shard<k>` 如何产生 `partial<k,sum>`，以及为什么必须 `cc.reduce`。

必须包含：

#### 第一层语义

```text
out = h @ w2.T
```

#### 输入 dtensor / placement

示例：

```text
h  : !ddf.dtensor<[I], bf16, shard<inter>, l1>
w2 : !ddf.dtensor<[H, I], bf16, shard<inter>, local_dram>
```

#### propagation

```text
收缩轴 inter 被 shard，因此本核输出不是完整 dense out，而是 partial<inter,sum>。
```

#### 第二层 ddf IR

示例：

```mlir
%partial = ddf.matmul %h_shard, %w2_shard
           : partial<inter, sum>

%out = cc.reduce %partial
       {op = @sum, out = repl}
```

#### verifier

必须说明：

- `partial<inter,sum>` 被 dense / repl consumer 使用前必须 `cc.reduce`；
- `partial` 不能通过 `cc.allgather` 直接解析；
- accumulator / partial state 必须驻留 L1。

#### hardware lowering

说明：

- `cc.reduce @sum` 可 lowering 到 `hw.noc.reduce(op=sum)`；
- 也可 lowering 到固定 reduce tree；
- fallback 是 `write_notify + local add`。

#### 对应 IR 规则

列出：

```text
Placement Type
Partial Type
cc.reduce
Verifier: placement closure
Hardware lowering: hw.noc.reduce / fallback notify tree
```

---

### 5.2 Case：Matmul split-n

目的：

展示 `shard<n>` 不产生 sum partial，但可能把通信压力前移为输入 allgather。

必须包含：

```text
split-n 本身不产生 sum partial，但可能把通信压力前移为对输入激活的 `cc.allgather`，或者要求 consumer 改写为 shard-aware。
```

建议示例：

```text
w2 : shard<hidden>
out : shard<hidden>
```

如果本地 down projection 需要完整 inter 输入：

```text
h_shard -> cc.allgather(h) -> local matmul
```

或者：

```text
改写 down projection 为 shard-aware consumer
```

对应 IR 规则：

```text
shard placement
cc.allgather
consumer demand
collective compatibility
```

---

### 5.3 Case：partial 不能用 allgather 解析

这是必须新增的反例。

建议正文：

```text
错误：
core0: p0 = partial<k,sum>
core1: p1 = partial<k,sum>

cc.allgather([p0, p1]) 只能让每个 core 拿到所有 partial 列表，但结果仍是 [p0, p1]，不是 p0 + p1。

正确：
cc.reduce @sum([p0, p1]) -> p0 + p1
```

必须说明：

- `allgather` 解析的是 `shard` 到 `repl`；
- `reduce` 解析的是 `partial` 到 dense/repl；
- `allgather` 可以收集 partial 作为后续 reduce 输入，但不能作为最终解析语义。

对应 IR 规则：

```text
Placement closure
partial vs shard
cc.allgather
cc.reduce
```

---

### 5.4 Case：owner-preserving transpose

必须展示：

```text
X: [M, N], placement = shard(axis=0)
Y = transpose(X): [N, M], placement = shard(axis=1)
```

说明：

```text
输入按 M 轴切分。transpose 后，原 M 轴变成输出 axis=1。如果输出 placement 随轴变换为 shard(axis=1)，则 owner 不变。
```

第二层：

```mlir
%y = ddf.local_transpose %x
     {perm = [1, 0]}
```

verifier：

```text
owner_in(X[i,j]) == owner_out(Y[j,i])
```

hardware lowering：

```text
local tile transpose / local layout transform
```

对应 IR 规则：

```text
Shape/Layout Transform
Owner-preserving verifier
local_transpose
```

---

### 5.5 Case：owner-changing transpose

必须展示：

```text
X: [M, N], placement = shard(axis=0)
Y = transpose(X): [N, M], placement = shard(axis=0)
```

说明：

```text
输入按 M 切分，输出要求按 N 切分，owner 改变。
```

第二层：

```mlir
%t = ddf.local_transpose %x {perm = [1, 0]}
%y = ddf.redistribute %t
     {from = shard(axis=1), to = shard(axis=0)}
```

或：

```mlir
%y = cc.alltoall_or_permute %t
```

verifier：

```text
普通 transpose 不允许隐式 owner-changing。
必须出现 movement / redistribution。
```

hardware lowering：

```text
hw.noc.alltoall / multicast / permute / write_notify fallback
```

对应 IR 规则：

```text
Owner-changing transform
ddf.redistribute
cc.alltoall / cc.permute
collective compatibility
```

---

### 5.6 Case：owner-preserving tensor broadcast

必须展示：

```text
x: [M, 1], placement = shard(axis=0)
y = broadcast(x): [M, N], placement = shard(axis=0)
```

说明：

```text
每个 core 持有一段 M，对应输出仍按 M 切分。本核已经拥有生成本地输出 shard 所需的 x，因此可以 local_broadcast。
```

第二层：

```mlir
%y = ddf.local_broadcast %x
     {from_shape = [M_local, 1], to_shape = [M_local, N]}
```

对应 IR 规则：

```text
local_broadcast
owner-preserving shape transform
```

---

### 5.7 Case：owner-changing tensor broadcast

必须展示：

```text
x: [M, 1], placement = shard(axis=0)
y = broadcast(x): [M, N], placement = replica
```

说明：

```text
输出要求每个 core 拥有完整 [M,N]，但每个 core 原来只拥有一段 M。该操作不是普通 tensor broadcast，必须先 movement，再 local_broadcast。
```

第二层：

```mlir
%x_repl = cc.allgather %x_shard
          {axis = M, group = %mesh}

%y = ddf.local_broadcast %x_repl
     {from_shape = [M, 1], to_shape = [M, N]}
```

对应 IR 规则：

```text
cc.allgather
local_broadcast
owner-changing transform
```

---

### 5.8 Case：tensor broadcast vs NoC broadcast

必须明确二者区别。

建议表格：

| 概念 | 含义 | 是否跨核 |
|---|---|---|
| tensor broadcast | 张量 shape 语义，例如 `[M,1] -> [M,N]` | 不一定 |
| NoC broadcast | 某个 core 将 L1 数据广播给一组 cores | 是 |
| local_broadcast | 本核内 shape expand | 否 |
| cc.broadcast | 第二层通信原语，可能 lowering 到 hw.noc.broadcast | 是 |

必须加入一句：

```text
不要用一个 `broadcast` op 同时表达 tensor shape 扩展和 NoC 通信。第二层 ddf IR 必须区分 `ddf.local_broadcast` 与 `cc.broadcast`。
```

---

### 5.9 Case：sum 硬化 reduce vs online_softmax programmable merge

目的：

防止读者以为所有 `cc.reduce` 都能直接 lowering 到硬件 reduce。

必须展示：

```text
cc.reduce @sum
  -> hw.noc.reduce(op=sum) / fixed tree / fallback notify tree

cc.reduce @online_softmax
  -> programmable merge node / runtime hook / write_notify + local merge
```

说明：

```text
`hw.noc.reduce(op=sum)` 适合硬件原生 sum/max/min。`online_softmax.merge` 带 running max、rescale 和多字段 state，不应假设硬件 reduce 指令天然支持。
```

对应 IR 规则：

```text
reduction_state
merge semantics
hardware collective lowering boundary
```

---

### 5.10 Case：on_arrive / notify 最小例子

目的：

体现“前同步 + 后并发”。

建议示例：

```mlir
%slot = ddf.alloc_slot ...
%cnt  = ddf.counter expected = P

ddf.on_arrive %slot, source_tag = %src {
  %state = ddf.reduce.update_or_merge @sum %state, %slot.payload
  ddf.counter.inc %cnt
}

cc.allgather %x {mode = async, slot = %slot, notify = %cnt}

ddf.wait_counter %cnt
```

说明：

```text
接收方预先准备 slot/counter/source tag，这是前同步；
payload 到达后 on_arrive 立即 fold，这是后并发；
wait_counter 只等待完成计数，不是全局 barrier。
```

对应 IR 规则：

```text
on_arrive
notify
counter
slot lifecycle
event-driven pipeline
```

---

## 6. 综合算子示例重构要求

综合算子示例保留 FFN / Flash / Ring，但要改写为“由基础 case 组合而来”。

### 6.1 FFN

不要只讲 FFN 算法。必须明确：

```text
FFN 复用以下基础 case：
- Matmul split-k
- Matmul split-n
- partial 不能 allgather 解析
- cc.reduce @sum
- cc.allgather derived from consumer demand
```

FFN 章节建议结构：

```text
#### 第一层语义
gate = x @ w1.T
up   = x @ w3.T
h    = silu(gate) * up
out  = h @ w2.T

#### 策略 A：split-k
...
#### 策略 B：split-n
...
#### verifier
...
#### hardware lowering
...
#### cost model
...
#### 对应 IR 规则
...
```

需要特别写清：

```text
split-n 本身不产生 sum partial，但可能把通信压力前移为对输入激活的 `cc.allgather`，或者要求 down projection 改写为 shard-aware consumer。
```

---

### 6.2 FlashAttention

Flash 章节必须体现：

```text
FlashAttention 复用以下基础 case：
- local DRAM → L1 streaming
- reduction_state @online_softmax
- finalize 与 merge 正交
- DRAM prefetch / multibuffer
```

建议结构：

```text
#### 第一层语义
O = softmax(QK^T) V

#### 输入 dtensor / placement
Q replica or local
K/V local_dram, streamed by tile

#### 第二层 ddf IR
ddf.stream axis=Sk
  update @online_softmax

#### verifier
- 不允许 materialize full score matrix
- state must be constant-size and L1 resident
- finalize only after full reduction axis consumed

#### hardware lowering
- load_dram / prefetch K,V tile
- local matmul / exp / rowsum / acc update
- local finalize

#### cost model
- S0 local DRAM bandwidth
- buffer depth
- tile size
```

---

### 6.3 KV shard / Ring

Ring 章节必须体现：

```text
KV shard / Ring 复用以下基础 case：
- movement 是一等语义
- ring 是 movement，不是 reduction_state
- online_softmax local state
- cross-core merge depends on semantic tier
- on_arrive / notify for event-driven pipeline
```

建议结构：

```text
#### 第一层语义
Attention over sharded KV

#### 输入 placement
Q replica or shard
K/V shard<S>

#### 第二层 movement
- reduce_tree for decode
- ring for prefill / systolic movement

#### reduction_state
online_softmax

#### verifier
- merge associativity / commutativity tier
- slot/counter/epoch
- no implicit GM workspace

#### hardware lowering
- hw.noc.multicast / ring / write_notify
- programmable merge for online_softmax
```

---

## 7. DeepSeek decode 轻量组合映射

DeepSeek 章节不要做成第二篇主文档，也不要展开太多模型细节。

请改成：

```text
DeepSeek decode 一层不是第四类新机制，而是前面 case 的组合映射。
```

建议表格：

| 模块 | 触发的 IR 规则 | 复用示例 case |
|---|---|---|
| QKV projection | matmul split-k / split-n | Case 2.1 / 2.2 |
| Output projection | partial<k,sum> + cc.reduce | Case 2.1 |
| FFN up/gate/down | split-n + split-k + possible allgather | FFN 综合示例 |
| Attention score streaming | local DRAM → L1 streaming + online_softmax.update | FlashAttention |
| KV shard decode | online_softmax.merge + movement | KV shard / Ring |
| Bias / elementwise | replica + local_broadcast / local map | tensor broadcast case |
| RMSNorm | replica / local reduction or reduction_state appendix | local map / reduction_state |
| MoE top-k routing | data-dependent dispatch | open issue |
| Sampling | dynamic output selection | out of scope |

要求：

- 不要把 DeepSeek 写成大段独立分析；
- 只做“模块 → IR 规则 → 示例 case”的映射；
- 明确不引入新机制；
- 对 top-k routing / sampling 标明一期不覆盖。

---

## 8. 示例覆盖总表

文末加入总表：

| IR 规则 | 覆盖示例 |
|---|---|
| `shard<k> -> partial<k,sum>` | Matmul split-k, FFN split-k |
| `shard<n> -> shard output` | Matmul split-n, FFN split-n |
| `partial` must reduce | partial 不能 allgather 解析 |
| `cc.allgather` | split-n 输入 allgather, owner-changing broadcast |
| owner-preserving transform | local transpose, local broadcast |
| owner-changing transform | transpose redistribute, broadcast allgather |
| tensor broadcast vs NoC broadcast | broadcast case |
| `cc.reduce @sum` | split-k, FFN |
| user-defined merge | online_softmax programmable merge |
| `on_arrive / notify` | event-driven allgather / ring |
| `ddf.stream` | FlashAttention |
| `ddf.ring` | KV shard / Ring |
| elastic prefetch | FlashAttention streaming |

---

## 9. 不要做的事

Codex 重构 `wse_operator_examples.md` 时不要：

1. 不要重写主文档；
2. 不要修改 `wse_ir_and_hardware_mapping.md`，除非发现链接或引用名需要小修；
3. 不要删除 FFN / Flash / Ring；
4. 不要把 DeepSeek 扩成大段模型分析；
5. 不要只保留算法解释而不写 IR 规则；
6. 不要省略“对应 IR 规则”；
7. 不要把 tensor broadcast 和 NoC broadcast 混为一谈；
8. 不要把 partial 写成可以用 allgather 解析；
9. 不要默认 online_softmax 可以用 hw.noc.reduce 直接实现；
10. 不要新增未经主文档或 IR 文档支持的新硬件能力。

---

## 10. 验收标准

完成后，`wse_operator_examples.md` 应满足：

1. 开头明确说明自己是 `wse_ir_and_hardware_mapping.md` 的 casebook；
2. 每个示例都遵循统一模板；
3. 每个示例都有“对应 IR 规则”；
4. 文档先讲基础 IR 规则示例，再讲综合算子示例；
5. FFN / Flash / Ring 均被保留，但写成基础 case 的组合；
6. DeepSeek 改成轻量组合映射；
7. 明确展示 `partial` 不能用 `allgather` 解析；
8. 明确展示 owner-preserving / owner-changing transpose；
9. 明确展示 tensor broadcast / NoC broadcast 的区别；
10. 明确展示 `cc.reduce @sum` 与 `cc.reduce @online_softmax` 的 lowering 边界；
11. 明确展示 `on_arrive / notify` 的最小例子；
12. 文末有 IR 规则覆盖总表；
13. 不重复主文档总论；
14. 不重复完整 IR spec；
15. 可以作为 IR/硬件映射文档的配套示例手册阅读。

---

## 11. 给 Codex 的简短启动指令

可以直接对 Codex 说：

```text
请根据 `wse_operator_examples_casebook_refactor_plan.md` 重构 `docs/wse_operator_examples.md`。

采用方向 B：
基础 IR 规则示例
+ 综合算子示例
+ DeepSeek 轻量组合映射
+ 每个示例强制带“对应 IR 规则”。

目标是让 `wse_operator_examples.md` 成为 `wse_ir_and_hardware_mapping.md` 的 casebook，而不是另一篇算法场景说明。每个示例必须从第一层语义出发，展示输入 dtensor/placement、placement propagation/owner mapping、第二层 ddf IR、verifier 命中规则、第三层 hardware lowering、cost model 关注点和对应 IR 规则。

不要改变当前四文档结构，不要重写主文档，不要扩写 DeepSeek。完成后输出修改说明和 diff。
```
