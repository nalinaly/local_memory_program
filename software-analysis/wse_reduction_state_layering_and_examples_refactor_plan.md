# WSE reduction_state 分层修正与 examples casebook 重构执行计划

## 0. 本计划目的

本计划用于指导 Codex 对当前 `software-analysis/docs` 做一轮有顺序的小范围重构，重点修正两个文档：

```text
docs/wse_ir_and_hardware_mapping.md
docs/wse_operator_examples.md
```

本轮核心目标：

1. 在 `wse_ir_and_hardware_mapping.md` 中明确 `reduction_state` 的分层归属；
2. 明确 `softmax / attention` 只属于数学规格层，不应作为第一层算子 DSL 或第二层 ddf IR 的 opaque op；
3. 明确第一层应定义 `reduction_state` 的数学合同；
4. 明确第二层负责把第一层的 `reduction_state` 实例化为单核 stream update 与多核 communication / merge dataflow；
5. 明确第三层负责用硬件指令支撑第二层的 local compute / NoC collective / event / DMA / notify；
6. 按新的分层口径重构 `wse_operator_examples.md`，让它成为 `wse_ir_and_hardware_mapping.md` 的 casebook。

本轮不改变当前“四文档 + README”的总体结构，不新增核心文档。

---

## 1. 为什么要做这轮修正

当前文档已经较好表达了：

- WSE 没有核间共享 GM / global memory workspace；
- local DRAM 是每核私有；
- 跨核通信必须通过 NoC / collective / write_notify；
- `allgather / broadcast / multicast / reduce / redistribute` 应是第二层一等公民；
- 硬件 NoC collective 应是第三层一等能力；
- shape/layout transform 需要 owner-preserving 约束；
- `wse_operator_examples.md` 应该成为 `wse_ir_and_hardware_mapping.md` 的 casebook。

但经过进一步讨论，仍有一个关键分层口径需要定清楚：

> `reduction_state` 的数学合同应属于第一层算子算法语义；第二层不应发明它，而应把它实例化为 local stream、cross-core merge、movement、event-driven pipeline；第三层再把第二层的 dataflow lowering 到具体硬件指令。

如果不先在 `wse_ir_and_hardware_mapping.md` 定清楚这件事，`wse_operator_examples.md` 中的 FlashAttention 示例很容易写成含混形式，例如：

```text
第一层语义：O = softmax(QK^T)V
第二层：update @online_softmax
```

这会造成两个误解：

1. 第一层好像允许 opaque `softmax / attention` 这种高层 op；
2. 第二层好像可以保留 opaque `online_softmax` builtin。

这与“算子编程语言 / WSE IR 需要显式表达 state、movement、merge、event”的主线不一致。

---

## 2. 最终分层口径

请 Codex 在文档中统一采用以下分层。

### 2.1 L0：数学规格层 / reference semantics

L0 只用于说明目标结果，不是可执行算子 IR。

允许写：

```text
O = softmax(QK^T)V
LayerNorm(x)
RMSNorm(x)
```

但必须明确：

```text
softmax / attention / layernorm / rmsnorm 只作为数学规格或注释出现，不作为第一层算子 DSL primitive，也不作为第二层 ddf IR opaque op。
```

### 2.2 L1：算子算法语义层

L1 是算子作者表达算法结构和分布式张量意图的层次。

L1 可以表达：

- tensor logical shape；
- placement intent：`shard / replica / partial`；
- stream axis；
- tile-level map / compute primitive；
- `reduction_state` 的数学合同：
  - `fields`
  - `init`
  - `update`
  - `merge`
  - `finalize`
  - semantic tier；
- reduction 语义档位：
  - `strict_ordered`
  - `pairwise_tree`
  - `associative_reorderable`
  - `commutative_unordered`

L1 不应表达：

- NoC collective；
- remote L1；
- core id；
- slot；
- counter；
- epoch；
- `on_arrive`；
- DMA；
- prefetch buffer；
- hardware intrinsic。

L1 也不应有 opaque high-level op：

```text
softmax
attention
flash_attention
layernorm
rmsnorm
```

这些只能作为数学规格、库模板名称、宏名称或注释出现。进入 L2 前必须展开为 map / stream / reduction_state / movement 可见结构。

### 2.3 L2：distributed dataflow IR

L2 根据 L1 的 placement 和 `reduction_state` 合同，生成核内与核间 dataflow。

L2 负责表达：

- local stream；
- local update invocation；
- cross-core merge；
- `cc.reduce`；
- `cc.allgather`；
- `cc.broadcast`；
- `cc.multicast`；
- `cc.alltoall`；
- `cc.permute`；
- `ddf.redistribute`；
- `on_arrive`；
- slot / counter / epoch；
- source tag；
- event-driven pipeline；
- collective topology selection；
- placement closure；
- owner-changing transform 的显式 movement。

L2 不应负责从 opaque `softmax` 自动发明 online algorithm。
L2 只能实例化 L1 已经定义好的 `reduction_state`。

### 2.4 L3：hardware / tile IR

L3 把 L2 的 dataflow lowering 到硬件动作。

L3 负责：

- local tile compute；
- local tile transpose / local broadcast；
- local DRAM load；
- prefetch；
- DMA；
- `hw.noc.broadcast`；
- `hw.noc.multicast`；
- `hw.noc.allgather`；
- `hw.noc.reduce`；
- `write_notify`；
- `wait_counter`；
- programmable merge node；
- runtime hook；
- fallback notify tree。

### 2.5 一句话口径

请在文档中用类似以下句子定稿：

```text
`reduction_state` 的数学合同属于 L1 算子算法语义层；L2 distributed dataflow IR 根据 placement、semantic tier 和 consumer demand，将该合同实例化为 local stream update、cross-core merge、collective movement 和 event-driven pipeline；L3 hardware / tile IR 再用具体硬件指令实现 L2 的 compute、communication 和 synchronization。
```

---

## 3. 执行顺序

本计划必须按阶段执行。

```text
Phase 1：先修正 wse_ir_and_hardware_mapping.md
Phase 2：再重构 wse_operator_examples.md
Phase 3：做跨文档一致性检查
```

不要先重构 examples。
因为 examples 必须依赖 IR/硬件映射文档中已经定清楚的分层口径。

---

# Phase 1：修正 wse_ir_and_hardware_mapping.md

目标文件：

```text
docs/wse_ir_and_hardware_mapping.md
```

## 4. Phase 1 修改目标

本阶段目标是在 IR/硬件映射文档中补充或修正：

1. L0 / L1 / L2 / L3 的分层定义；
2. `reduction_state` 的 L1 归属；
3. L2 对 `reduction_state` 的实例化职责；
4. L3 对 L2 的硬件支撑职责；
5. softmax / attention 不作为 L1/L2 opaque op；
6. `@attn_online_state` 这类名字只是已定义 reduction_state symbol，不是 softmax builtin；
7. `cc.reduce @sum` 与 `cc.reduce @attn_online_state` 的 lowering 边界。

---

## 5. 建议新增或修订的章节

在 `wse_ir_and_hardware_mapping.md` 中新增或修订以下章节。

### 5.1 新增章节：Layering Contract：L0 / L1 / L2 / L3

建议标题：

```text
## Layering Contract：数学规格、算子算法语义、distributed dataflow 与 hardware lowering
```

建议正文：

```text
本文将 WSE 算子表达区分为四个概念层次：

- L0 数学规格层：只用于说明目标结果，不是可执行算子 IR。可以写 `O = softmax(QK^T)V` 这类 reference semantics。
- L1 算子算法语义层：定义 tensor shape、placement intent、stream axis、`shard / replica / partial`、以及 `reduction_state` 的 init / update / merge / finalize / semantic tier。
- L2 distributed dataflow IR：根据 L1 的 placement 和 reduction_state 合同，生成 local stream、cross-core movement、collective、redistribute、on_arrive、slot、counter 和 event-driven pipeline。
- L3 hardware / tile IR：把 L2 的 local compute、movement 和 event lowering 到 local tile compute、local DRAM load/prefetch、NoC collective、write_notify、wait_counter 等硬件动作。
```

然后补一句：

```text
L1 不提供 opaque `softmax / attention / flash_attention` primitive。它们可以作为数学规格或库模板名称出现，但进入 L2 前必须展开为 map、stream、reduction_state 和 placement/movement 可见结构。
```

---

### 5.2 新增或修订章节：reduction_state 的分层归属

建议标题：

```text
## reduction_state：L1 数学合同，L2 分布式实例化，L3 硬件实现
```

建议正文：

```text
`reduction_state` 的数学合同属于 L1 算子算法语义层。L1 必须定义：

- state fields；
- init；
- update；
- merge；
- finalize；
- semantic tier；
- state memory requirement；
- finalize timing constraint。

L2 不应从 opaque high-level op 中自动发明 reduction_state。L2 只能实例化 L1 已定义的 reduction_state，将其落到：

- local stream update；
- cross-core merge；
- `cc.reduce`；
- ring / tree / allgather + local merge；
- `on_arrive` handler；
- slot / counter / epoch；
- event-driven pipeline。

L3 再将 L2 的抽象动作 lowering 到：

- local tile compute；
- hardware NoC collective；
- programmable merge node；
- runtime hook；
- `write_notify + local merge` fallback；
- DMA / prefetch / wait_counter。
```

---

### 5.3 加入 reduction_state schema

建议在 L1 部分加入 schema：

```mlir
ddf.reduction_state @name {
  fields = (...)
  init = (...)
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
}
```

并解释：

```text
该 schema 表达数学合同，不包含 core id、slot、counter、NoC、DMA 或 prefetch。
```

---

### 5.4 明确 FlashAttention 中的 attn state

请加入一个简短示例，避免用 `online_softmax` 作为 opaque op。

建议写法：

```text
以 FlashAttention 为例，L0 数学规格可以写作：

O = softmax(QK^T)V

但 L1 不应提供 opaque `softmax` 或 `attention` op。L1 应定义一个显式的 `@attn_online_state`：

fields = (m, l, acc)

update:
  score = Q · K_tile^T
  m_new = max(m, rowmax(score))
  old_scale = exp(m - m_new)
  p = exp(score - m_new)
  l_new = l * old_scale + rowsum(p)
  acc_new = acc * old_scale + p @ V_tile

merge:
  对两个 state 的 m 做 max，对 l/acc 做 rescale 后合并。

finalize:
  out = acc / l
```

必须加一句：

```text
`@attn_online_state` 是 L1 显式定义的 reduction_state symbol，不是 L1 的 high-level softmax primitive，也不是 L2 的 opaque online_softmax builtin。
```

---

### 5.5 修正 L2 中对 reduction_state 的表达

如果当前文档中有类似：

```text
ddf.stream axis=Sk
  update @online_softmax
```

请改成：

```text
%state0 = ddf.reduce.init @attn_online_state

%state1 = ddf.stream axis=Sk, carry=%state0 {
  %state_next = ddf.reduce.update @attn_online_state
                 %state, %Q, %K_tile, %V_tile
}

%out = ddf.reduce.finalize @attn_online_state %state1
```

并说明：

```text
这里的 `ddf.reduce.update @attn_online_state` 是对 L1 已定义 reduction_state 的实例化调用，不是高层 softmax op。
```

---

### 5.6 修正 cross-core merge 表达

对于跨核 KV shard / attention state merge，建议写成：

```mlir
%merged = cc.reduce %state_partial
          {state = @attn_online_state,
           topology = tree_or_ring,
           semantic_tier = pairwise_tree}
```

但必须解释：

```text
`cc.reduce @attn_online_state` 表示使用 L1 中已定义的 merge 语义进行跨核 state 合并。它不等同于 `hw.noc.reduce(op=sum)`。
```

---

### 5.7 明确 L3 lowering 边界

加入或修正以下说明：

```text
`cc.reduce @sum` 可以 lowering 到 `hw.noc.reduce(op=sum)`、fixed reduce tree 或 `write_notify + local add` fallback。

`cc.reduce @attn_online_state` 这类 user-defined multi-field merge 通常需要 programmable merge node、runtime hook，或 `write_notify + local merge` tree。除非硬件显式支持该 state merge，不应假设它可以直接 lowering 到普通 `hw.noc.reduce(op=sum)`。
```

建议加表：

| L2 op | L1 semantic contract | L3 possible lowering |
|---|---|---|
| `cc.reduce @sum` | scalar/vector sum | `hw.noc.reduce(op=sum)` / fixed tree / notify fallback |
| `cc.reduce @max` | scalar/vector max | `hw.noc.reduce(op=max)` / fixed tree / notify fallback |
| `cc.reduce @attn_online_state` | multi-field state merge with rescale | programmable merge node / runtime hook / write_notify + local merge |
| `cc.allgather shard` | shard → repl movement | `hw.noc.allgather` / multicast / ring / notify fallback |
| `cc.broadcast` | cross-core L1 payload movement | `hw.noc.broadcast` / multicast / notify fallback |

---

## 6. Phase 1 禁止事项

修改 `wse_ir_and_hardware_mapping.md` 时不要：

1. 不要把 `softmax` 作为 L1 DSL primitive；
2. 不要把 `online_softmax` 作为 L2 opaque builtin；
3. 不要让 L2 从 high-level formula 自动发明 reduction_state；
4. 不要把 `reduction_state.update` 写成包含 core / NoC / slot / DMA 的硬件过程；
5. 不要把 `cc.reduce @attn_online_state` 默认 lowering 到 `hw.noc.reduce(op=sum)`；
6. 不要弱化 `allgather / broadcast / multicast / reduce` 的第二层一等性；
7. 不要改变已有四文档结构。

---

# Phase 2：重构 wse_operator_examples.md

目标文件：

```text
docs/wse_operator_examples.md
```

## 7. Phase 2 总目标

将 `wse_operator_examples.md` 重构为 `wse_ir_and_hardware_mapping.md` 的 casebook。

采用方向：

```text
基础 IR 规则示例
+ 综合算子示例
+ DeepSeek 轻量组合映射
+ 每个示例强制带“对应 IR 规则”
```

特别要根据 Phase 1 新分层修正 FlashAttention 相关表达：

- `O = softmax(QK^T)V` 只能作为 L0 数学规格；
- L1 必须显式定义 `@attn_online_state`；
- L2 只能实例化该 state；
- L3 才做硬件 lowering。

---

## 8. examples 文档开头定位

请在文档开头写清：

```text
本文不是新的设计说明，也不是算法教程，而是 `wse_ir_and_hardware_mapping.md` 的示例手册。每个示例都从 L0 数学规格或 L1 算子算法语义出发，展示 placement propagation 如何产生 `shard / partial / owner-changing`，L2 ddf IR 如何显式表达 movement / reduction / event，L3 如何 lowering 到 local tile compute、DMA、NoC collective 或 fallback `write_notify`。
```

同时写明：

```text
本文中 `softmax / attention` 只在 L0 数学规格中出现；examples 不应把它们作为 L1 DSL primitive 或 L2 opaque op。
```

---

## 9. examples 统一模板

每个示例必须使用统一模板：

```text
### Case X：标题

#### L0 数学规格 / 目标语义
仅在需要时给出 reference semantics。可写 `O = softmax(QK^T)V`，但必须说明不是 IR op。

#### L1 算子算法语义
列出 shape、placement intent、stream axis、reduction_state 定义或 local transform 意图。

#### 输入 dtensor / placement
列出输入 tensor 的 shape、placement、memory space。

#### placement propagation / owner mapping
说明 placement 如何传播，是否产生 partial，是否 owner-preserving。

#### L2 ddf IR
给出简化 ddf IR 或伪 IR。必须展示关键 movement / reduction / event op。

#### verifier 命中规则
列出 verifier 需要检查的规则。

#### L3 hardware lowering
说明可能 lowering 到 local tile compute、load/prefetch、NoC collective、programmable merge、write_notify fallback 等。

#### cost model 关注点
说明 S0 / S1 / S2、payload、地址规律、slot、buffer、prefetch 等。

#### 对应 IR 规则
列出对应 `wse_ir_and_hardware_mapping.md` 的规则名或章节名。
```

如果某个示例不需要 L0，可写：

```text
本例不需要单独 L0 规格；直接从 L1 placement / transform 语义开始。
```

---

## 10. examples 建议目录

请将 `wse_operator_examples.md` 组织为：

```text
# WSE 算子示例：从 L1 算子语义到 L2 ddf IR / L3 Hardware Lowering

1. 示例文档定位与阅读方式
   1.1 本文是 wse_ir_and_hardware_mapping.md 的 casebook
   1.2 L0 / L1 / L2 / L3 在示例中的用法
   1.3 统一示例模板

2. 基础 IR 规则示例
   2.1 Matmul split-k：shard<k> → partial<k,sum> → cc.reduce
   2.2 Matmul split-n：shard<n> → shard output；必要时 cc.allgather 输入
   2.3 partial 不能用 allgather 解析的反例
   2.4 owner-preserving transpose
   2.5 owner-changing transpose → redistribute / all-to-all
   2.6 owner-preserving tensor broadcast
   2.7 owner-changing tensor broadcast → allgather / broadcast / multicast
   2.8 tensor broadcast vs NoC broadcast
   2.9 sum 硬化 reduce vs attn_online_state programmable merge
   2.10 on_arrive / notify：前同步与后并发的最小例子

3. 综合算子示例
   3.1 FFN：权重过大，split-k / split-n 两种策略
   3.2 FlashAttention：L1 显式 attention reduction_state + L2 stream / merge
   3.3 KV shard / Ring：输入或 KV cache 过大，movement 拓扑

4. DeepSeek decode 一层轻量组合映射
   4.1 DeepSeek 不是第四类机制，而是前述 case 的组合
   4.2 模块 → 触发 IR 规则 → 复用示例 case
   4.3 一期不覆盖项

5. 示例覆盖的 IR 规则总表
```

---

## 11. FlashAttention 示例必须按新分层重写

这是本轮 examples 重构的重点。

### 11.1 不允许的写法

不要写成：

```text
第一层语义：
O = softmax(QK^T)V

第二层：
update @online_softmax
```

不要写成：

```text
ddf.softmax
ddf.attention
ddf.online_softmax
```

除非明确说明它只是已展开 reduction_state 的 symbol，而不是 opaque op。

### 11.2 推荐写法

FlashAttention 示例应写成：

```text
#### L0 数学规格 / 目标语义

O = softmax(QK^T)V

该式只作为 reference semantics，不是 L1 DSL primitive，也不是 L2 ddf op。
```

```text
#### L1 算子算法语义

定义 `@attn_online_state`：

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

merge(state_a, state_b):
  m = max(m_a, m_b)
  rescale l_a/l_b and acc_a/acc_b
  combine

finalize(state):
  out = acc / l

semantic_tier:
  pairwise_tree or associative_reorderable depending on determinism requirement
```

```text
#### L2 ddf IR

%state0 = ddf.reduce.init @attn_online_state

%state1 = ddf.stream axis=Sk, carry=%state0 {
  %K_tile = ddf.tile %K
  %V_tile = ddf.tile %V
  %state_next = ddf.reduce.update @attn_online_state
                 %state, %Q, %K_tile, %V_tile
}

%out = ddf.reduce.finalize @attn_online_state %state1
```

如果 KV 跨核 shard：

```text
%merged = cc.reduce %state_partial
          {state = @attn_online_state,
           topology = tree_or_ring,
           semantic_tier = pairwise_tree}
```

并说明：

```text
`cc.reduce @attn_online_state` 使用 L1 定义的 merge 语义。它不是普通 sum reduce，也不默认 lowering 到 `hw.noc.reduce(op=sum)`。
```

```text
#### L3 hardware lowering

- score / rowmax / exp / rowsum / p@V lowering 到 local tile compute；
- K/V tile 从 local DRAM load / prefetch 到 L1；
- local stream update 在本核完成；
- 跨核 state merge 可 lowering 到 programmable merge node、runtime hook 或 `write_notify + local merge` tree；
- 只有简单 sum/max/min 可考虑硬化 `hw.noc.reduce`。
```

---

## 12. 基础 IR 规则示例要求

请保留或新增以下基础 case。

### 12.1 Matmul split-k

必须展示：

- `shard<k>` 产生 `partial<k,sum>`；
- `partial` 必须通过 `cc.reduce @sum` 解析；
- `cc.reduce @sum` 可 lowering 到 `hw.noc.reduce(op=sum)` 或 fallback tree。

### 12.2 Matmul split-n

必须展示：

- split-n 不产生 sum partial；
- 输出是 shard；
- 如果 consumer 需要 repl，则由 consumer demand 推导 `cc.allgather`；
- 或将 consumer 改写为 shard-aware。

### 12.3 partial 不能 allgather 解析

必须展示反例：

```text
cc.allgather([p0, p1]) 只能收集 partial 列表，不能得到 p0 + p1。
```

正确路径：

```text
cc.reduce @sum([p0, p1]) -> p0 + p1
```

### 12.4 owner-preserving transpose

必须展示：

```text
X: [M,N], placement = shard(axis=0)
Y = transpose(X): [N,M], placement = shard(axis=1)
```

说明 owner 不变，local transpose 合法。

### 12.5 owner-changing transpose

必须展示：

```text
X: [M,N], placement = shard(axis=0)
Y = transpose(X): [N,M], placement = shard(axis=0)
```

说明 owner 改变，必须 `ddf.redistribute / cc.alltoall / cc.permute`。

### 12.6 owner-preserving tensor broadcast

必须展示：

```text
x: [M,1], placement = shard(axis=0)
y = broadcast(x): [M,N], placement = shard(axis=0)
```

说明 local broadcast 合法。

### 12.7 owner-changing tensor broadcast

必须展示：

```text
x: [M,1], placement = shard(axis=0)
y = broadcast(x): [M,N], placement = replica
```

说明必须 `cc.allgather / cc.broadcast / cc.multicast` 后再 local broadcast。

### 12.8 tensor broadcast vs NoC broadcast

必须明确区分：

| 概念 | 含义 | 是否跨核 |
|---|---|---|
| tensor broadcast | shape 语义，如 `[M,1] -> [M,N]` | 不一定 |
| local_broadcast | 本核内 shape expand | 否 |
| NoC broadcast | 某 core 向一组 cores 发送 L1 payload | 是 |
| `cc.broadcast` | L2 通信原语，可 lowering 到 NoC broadcast | 是 |

### 12.9 sum reduce vs attn_online_state merge

必须展示：

```text
cc.reduce @sum
  -> hw.noc.reduce(op=sum) / fixed tree / notify fallback

cc.reduce @attn_online_state
  -> programmable merge node / runtime hook / write_notify + local merge
```

### 12.10 on_arrive / notify 最小例子

必须展示：

- receiver 预分配 slot / counter / source tag；
- payload 到达触发 `on_arrive`；
- `on_arrive` 中调用 L1 已定义 state 的 merge/update；
- `wait_counter` 不是全局 barrier。

---

## 13. 综合算子示例要求

### 13.1 FFN

FFN 必须写成基础 case 的组合：

复用：

- Matmul split-k；
- Matmul split-n；
- partial 不能 allgather 解析；
- `cc.reduce @sum`；
- consumer demand 推导 allgather；
- local elementwise map。

必须强调：

```text
split-n 本身不产生 sum partial，但可能把通信压力前移为对输入激活的 `cc.allgather`，或者要求 down projection 改写为 shard-aware consumer。
```

### 13.2 FlashAttention

按第 11 节重写。

必须强调：

- L0 可以写 `O = softmax(QK^T)V`；
- L1 显式定义 `@attn_online_state`；
- L2 实例化 stream/update/merge；
- L3 做 local tile compute / prefetch / programmable merge / notify fallback；
- 不存在 opaque softmax op。

### 13.3 KV shard / Ring

必须写成基础 case 的组合：

复用：

- movement 一等性；
- ring 是 movement topology；
- attention state 是 L1 reduction_state；
- 跨核 merge 由 L2 负责；
- on_arrive / slot / counter 支撑后并发；
- L3 用 NoC / notify / programmable merge 支撑。

---

## 14. DeepSeek decode 轻量组合映射

DeepSeek 章节不要写成新机制或独立模型分析。

必须写明：

```text
DeepSeek decode 一层不是第四类机制，而是前述 case 的组合映射。
```

建议表格：

| 模块 | 触发的 IR 规则 | 复用示例 case |
|---|---|---|
| QKV projection | matmul split-k / split-n | Case 2.1 / 2.2 |
| Output projection | `partial<k,sum>` + `cc.reduce @sum` | Case 2.1 |
| FFN up/gate/down | split-n + split-k + possible allgather | FFN 综合示例 |
| Attention score streaming | L1 `@attn_online_state` + L2 stream update | FlashAttention |
| KV shard decode | `cc.reduce @attn_online_state` + movement topology | KV shard / Ring |
| Bias / elementwise | replica + local_broadcast / local map | tensor broadcast case |
| RMSNorm | explicit reduction_state or local reduction template | basic reduction case / open |
| MoE top-k routing | data-dependent dispatch | open issue |
| Sampling | dynamic output selection | out of scope |

不要扩写为大段 DeepSeek 算子分析。

---

## 15. examples 文末覆盖总表

文末必须加入：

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
| L1 `reduction_state` | FlashAttention, KV shard |
| user-defined merge | `@attn_online_state` programmable merge |
| `on_arrive / notify` | event-driven allgather / ring |
| `ddf.stream` | FlashAttention |
| `ddf.ring` | KV shard / Ring |
| elastic prefetch | FlashAttention streaming |

---

# Phase 3：跨文档一致性检查

## 16. 术语一致性

全局检查并统一以下术语：

```text
L0 数学规格层
L1 算子算法语义层
L2 distributed dataflow IR
L3 hardware / tile IR
reduction_state
attn_online_state
online_softmax
softmax
attention
update
merge
finalize
semantic tier
cc.reduce
hw.noc.reduce
write_notify fallback
```

建议规则：

- `softmax` 只出现在 L0 数学规格或说明文字中；
- 不应出现 `ddf.softmax`；
- 不应出现 opaque `ddf.online_softmax`；
- `online_softmax` 如需保留，只能作为历史称呼或说明，应推荐替换为 `@attn_online_state`；
- `@attn_online_state` 必须被说明为 L1 显式定义的 `reduction_state` symbol。

---

## 17. 推荐 grep 检查

执行：

```bash
grep -R "ddf.softmax" docs/ || true
grep -R "ddf.attention" docs/ || true
grep -R "ddf.online_softmax" docs/ || true
grep -R "update @online_softmax" docs/ || true
grep -R "cc.reduce @online_softmax" docs/ || true
```

如果有结果，应改成：

```text
@attn_online_state
```

并确保附近文字说明它是 L1 已定义 reduction_state，不是 opaque softmax op。

也执行：

```bash
grep -R "O = softmax" docs/ || true
```

如果有结果，附近必须明确写明：

```text
该式只作为 L0 数学规格 / reference semantics，不是 L1 DSL primitive 或 L2 ddf op。
```

---

## 18. 不要做的事

Codex 执行本计划时不要：

1. 不要改变当前四文档结构；
2. 不要新增一个独立 reduction_state 文档；
3. 不要把 examples 扩成完整算法教程；
4. 不要把 DeepSeek 扩成模型分析长文；
5. 不要让 `softmax / attention` 成为 L1 opaque primitive；
6. 不要让 `online_softmax` 成为 L2 opaque builtin；
7. 不要让 L2 承担从数学公式自动发明 reduction_state 的职责；
8. 不要把 L1 reduction_state 的 update 写成包含 NoC / slot / DMA 的执行过程；
9. 不要把 `cc.reduce @attn_online_state` 默认 lowering 到 `hw.noc.reduce(op=sum)`；
10. 不要删除已有关于 NoC collective 一等性的论证；
11. 不要弱化 owner-preserving shape/layout transform 规则；
12. 不要把 tensor broadcast 和 NoC broadcast 混为一谈。

---

## 19. 验收标准

完成后应满足：

1. `wse_ir_and_hardware_mapping.md` 明确给出 L0 / L1 / L2 / L3 分层；
2. `wse_ir_and_hardware_mapping.md` 明确 `reduction_state` 的数学合同属于 L1；
3. `wse_ir_and_hardware_mapping.md` 明确 L2 负责实例化 local stream / cross-core merge / movement / event；
4. `wse_ir_and_hardware_mapping.md` 明确 L3 负责硬件 lowering；
5. 文档明确 `softmax / attention` 只属于 L0 数学规格或注释；
6. 文档不把 `softmax / attention` 当作 L1 DSL primitive；
7. 文档不把 `online_softmax` 当作 L2 opaque builtin；
8. FlashAttention 示例使用 `@attn_online_state`；
9. `@attn_online_state` 明确包含 fields / init / update / merge / finalize；
10. `cc.reduce @attn_online_state` 明确是使用 L1 merge 语义的 L2 cross-core merge；
11. `cc.reduce @attn_online_state` 不默认 lowering 为 `hw.noc.reduce(op=sum)`；
12. `wse_operator_examples.md` 成为 casebook；
13. examples 每个 case 都有“对应 IR 规则”；
14. DeepSeek 章节是轻量组合映射；
15. 全文保持“第一层定义数学合同，第二层表达 distributed dataflow，第三层做 hardware lowering”的一致口径。

---

## 20. Codex 输出要求

修改完成后，请 Codex 输出：

```text
1. 修改了哪些文件；
2. `wse_ir_and_hardware_mapping.md` 中新增或修订了哪些分层规则；
3. 如何定义 L0 / L1 / L2 / L3；
4. 如何说明 reduction_state 属于 L1；
5. 如何修正 softmax / online_softmax 的表达；
6. 如何重构 FlashAttention 示例；
7. `wse_operator_examples.md` 是否已经变成 casebook；
8. 每个示例是否都有“对应 IR 规则”；
9. DeepSeek 是否已改成轻量组合映射；
10. 是否还有不确定的技术判断点；
11. 提供 diff。
```

---

## 21. 给 Codex 的简短启动指令

可以直接对 Codex 说：

```text
请根据 `wse_reduction_state_layering_and_examples_refactor_plan.md` 执行修改。

执行顺序必须是：
1. 先修正 `docs/wse_ir_and_hardware_mapping.md`，明确 L0/L1/L2/L3 分层：L0 只是数学规格；L1 定义 `reduction_state` 的数学合同；L2 将它实例化为 local stream、cross-core merge、movement、event；L3 用硬件指令实现 L2。
2. 再重构 `docs/wse_operator_examples.md`，让它成为 IR/硬件映射文档的 casebook。

关键要求：
- `softmax / attention` 只能作为 L0 reference semantics，不得作为 L1 DSL primitive 或 L2 opaque op。
- `online_softmax` 不得作为 L2 opaque builtin。
- FlashAttention 示例必须使用 L1 显式定义的 `@attn_online_state`，包含 fields/init/update/merge/finalize。
- L2 只能实例化 `@attn_online_state`，例如 `ddf.reduce.update` 或 `cc.reduce`。
- `cc.reduce @attn_online_state` 不默认 lowering 到 `hw.noc.reduce(op=sum)`，而应说明 programmable merge / runtime hook / write_notify fallback。
- examples 采用“基础 IR 规则示例 + 综合算子示例 + DeepSeek 轻量组合映射”，每个示例必须有“对应 IR 规则”。

不要改变四文档结构。完成后输出修改说明和 diff。
```
