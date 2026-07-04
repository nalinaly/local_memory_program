# WSE 文档补充计划：Shape/Layout Transform 的 owner-preserving 约束

## 0. 本计划目的

本计划用于指导 Codex 在当前 WSE 文档体系中补充一条重要规则：

> **在 WSE 上，`transpose / broadcast / reshape / expand / layout_cast` 等 shape/layout transform，默认只能作为 owner-preserving 的本地变换；一旦变换会改变元素归属 core，就必须显式表达为跨核 movement / redistribution，而不能隐式依赖 global memory 或普通 load/store。**

这条规则用于补充当前文档中的以下主线：

1. WSE 没有核间共享 global memory workspace；
2. local DRAM 是每核私有，不能被其他 core 直接读取；
3. NoC collective / write_notify / on_arrive 是跨核通信的核心机制；
4. `allgather / broadcast / multicast / reduce / redistribute` 必须是第二层 ddf IR 的语义一等公民；
5. 硬件 NoC collective 必须是第三层 hardware / tile IR 的硬件一等公民；
6. 与 CUDA / Ascend C 相比，WSE 不能把全局 shape/layout 重排隐藏在 GM / global memory + kernel boundary 后面。

本计划不是要求重构整体文档结构，而是要求在已有 docs 中补充一个规则性章节，并在主文档、IR/硬件映射文档、示例文档中进行小范围一致性修改。

---

## 1. 总体判断

### 1.1 核心结论

请在文档中明确表达：

```text
普通 shape/layout op 只能 owner-preserving。
owner-changing 的 shape/layout transform 必须显式 lowering 为 movement / redistribution。
```

也就是说，在 WSE 上：

- `transpose` 不是天然的全局重排；
- `broadcast` 不是天然的全局展开；
- `reshape / expand / layout_cast` 也不能隐式改变元素归属；
- 对 sharded tensor 做这些操作时，必须检查 transform 前后元素的 owner core 是否保持不变；
- 如果 owner 不变，可以 local lowering；
- 如果 owner 改变，必须显式插入 `cc.allgather / cc.broadcast / cc.multicast / cc.alltoall / cc.permute / ddf.redistribute`；
- 如果硬件 collective 无法支持对应地址规律，verifier 应拒绝或要求改 placement/layout。

### 1.2 owner-preserving 的定义

建议在文档中给出如下定义：

```text
对于输入元素 x[i] 和输出元素 y[j]，如果 shape/layout transform 只是改变逻辑索引、stride、tile layout 或轴顺序，但满足：

owner_in(x[i]) == owner_out(y[j])

则该 transform 是 owner-preserving。

如果某个输出元素需要由另一个 core 拥有，而输入元素原本属于当前 core，则该 transform 是 owner-changing，必须显式表达为 movement。
```

对于 transpose，可写成：

```text
X[i, j] -> Y[j, i]

如果 owner_in(X[i, j]) == owner_out(Y[j, i])，则 transpose 是 local transform。
否则 transpose 是跨核 redistribution。
```

对于 broadcast，可写成：

```text
x[i] -> y[i, k]

如果生成 y[i, k] 的 core 已经拥有 x[i]，则 broadcast 是 local broadcast。
否则 broadcast 需要跨核 movement。
```

---

## 2. 为什么这条规则必须加入文档

### 2.1 它是 NoC movement 一等性的具体例子

当前文档已经强调：

> WSE 的核间通信必须是第二层语义一等公民，第三层硬件一等公民。

`transpose / broadcast / reshape / expand` 这类 op 正是最容易被误写成“普通 tensor op”的地方。
如果不补充 owner-preserving 规则，读者可能会误以为：

```text
shard tensor 也可以像 GPU / Ascend C 中那样直接做全局 transpose / broadcast。
```

但在 WSE 中，这并不成立。
一旦 transform 改变 owner，就不是普通 shape/layout op，而是跨核 movement。

### 2.2 它能解释为什么需要第一层和第二层语义

这条规则能很好地体现：

> **为什么 WSE 不能只依赖第三层硬件指令或 CUDA/Ascend C 风格 kernel 编程，而必须提炼第一层和第二层编程语义。**

原因是：

1. 第一层需要表达用户想要的逻辑语义：
   例如 `transpose(x)`、`broadcast(bias)`、`reshape(x)`、`x + bias`。

2. 第二层需要判断这个逻辑语义在当前 placement 下是否 owner-preserving：
   - 如果 owner-preserving，lowering 为 local transform；
   - 如果 owner-changing，lowering 为显式 movement / redistribution；
   - 如果无法合法 movement，verifier 拒绝。

3. 第三层只能执行具体硬件动作：
   - local tile transpose；
   - local broadcast；
   - NoC broadcast；
   - NoC allgather；
   - NoC alltoall；
   - write_notify fallback；
   - local merge / local compute。

第三层硬件指令本身无法知道用户想要的是“张量语义 broadcast”还是“NoC 通信 broadcast”，也无法自动判断 owner mapping 是否改变。因此必须有第一层和第二层语义。

### 2.3 它能解释 WSE 与 CUDA / Ascend C 的关键差异

在 CUDA / Ascend C 中，全局 transpose / broadcast 常常可以依赖 GM / global memory 作为兜底：

```text
kernel 1: 从 GM 读入分片，写出 transpose / broadcast 后的结果到 GM
kernel 2: 后续 kernel 从 GM 读取新的 layout
```

或者：

```text
每个 block / AI Core 从 GM 读取所需输入值，重复读取或物化 broadcast 结果。
```

但 WSE 中：

- local DRAM 是每核私有；
- 其他 core 不能直接从本 core 的 local DRAM 读取数据；
- 没有一个核间共享 GM workspace 用于隐式重排；
- 跨核 owner-changing transform 必须经过 NoC movement；
- 因此 shape/layout op 不能再隐式包含全局数据重排。

这正是 WSE 需要第一层语义和第二层 ddf IR 的原因。

---

## 3. 需要修改的文件

请 Codex 修改以下文件：

```text
docs/wse_operator_language_requirements.md
docs/wse_ir_and_hardware_mapping.md
docs/wse_operator_examples.md
docs/wse_appendix_and_open_issues.md
```

其中：

- 主文档只加短说明；
- IR/硬件映射文档加完整规则；
- 示例文档加入 transpose / broadcast 例子；
- 附录可加 CUDA / Ascend C 差异补充或术语说明。

不要改变当前“四文档 + README”的整体结构。

---

## 4. 主文档修改计划

目标文件：

```text
docs/wse_operator_language_requirements.md
```

### 4.1 建议新增位置

在以下任一位置加入短小节：

```text
2. 语言新要求
```

或：

```text
3. 核间通信的双重一等性
```

建议小节标题：

```text
### Shape/Layout Transform 的 owner-preserving 约束
```

### 4.2 主文档只写短说明

主文档不要写成长篇规则，建议加入如下内容：

```text
在 WSE 上，`transpose`、`broadcast`、`reshape`、`expand`、`layout_cast` 等 shape/layout op 不能默认被视为全局重排。由于 WSE 没有核间共享 global memory workspace，普通 shape/layout op 只能在 owner-preserving 条件下作为本地变换：即变换前后每个元素的 owner core 不变。

如果一个 sharded tensor 的 shape/layout transform 会改变元素归属，例如 `[M,N] shard(M)` transpose 后要求得到 `[N,M] shard(N)`，或者 `[M,1] shard(M)` broadcast 后要求得到 replicated `[M,N]`，则它不再是普通 local transform，而必须显式表达为 `ddf.redistribute`、`cc.allgather`、`cc.broadcast`、`cc.multicast`、`cc.alltoall` 或 `cc.permute` 等 movement。若硬件 NoC collective 无法满足对应地址规律，verifier 应拒绝或要求改变 placement/layout。

这条规则体现了 WSE 与 CUDA / Ascend C 的关键差异：在有 GM / global memory 的体系中，全局 transpose / broadcast 可以通过 workspace 或后续 kernel 兜底；在 WSE 中，owner-changing 的 shape/layout transform 必须进入第一层语义与第二层 movement IR，不能隐藏在普通 load/store 或 local DRAM 访问中。
```

### 4.3 需要强调第一层/第二层必要性

在主文档同一小节中补充：

```text
因此，第一层 DSL 需要保留用户的逻辑 shape 语义，例如 `transpose`、`broadcast`、`x + bias`；第二层 ddf IR 需要根据 placement 判断该语义是否 owner-preserving，并在 owner-changing 时显式插入 movement。第三层 hardware IR 只负责执行 local tile transform 或 NoC collective，不应负责猜测高层 tensor 语义。
```

---

## 5. IR 与硬件映射文档修改计划

目标文件：

```text
docs/wse_ir_and_hardware_mapping.md
```

这是本次补充的主要落点。

### 5.1 建议新增章节

在 placement / movement / verifier 相关章节附近新增：

```text
## Shape/Layout Transform 与 Redistribution 的边界
```

或：

```text
## Owner-preserving Shape/Layout Transform
```

### 5.2 必须加入的规则

请加入以下规则：

```text
`transpose`、`broadcast`、`reshape`、`expand`、`layout_cast` 这类 shape/layout op，在 WSE 上默认只允许 owner-preserving lowering。它们可以改变本核 tile 的逻辑 shape、stride、轴顺序或局部 layout，但不能隐式改变元素归属 core。

如果 transform 前后 owner mapping 不变：
- 允许 lowering 为 local view、local stride change、local tile transpose、local broadcast 或 local compute；
- placement 可以随逻辑轴自动变换；
- 不需要跨核 communication。

如果 transform 后 owner mapping 改变：
- 不允许静默 lowering；
- 必须显式插入 `ddf.redistribute`、`cc.allgather`、`cc.broadcast`、`cc.multicast`、`cc.alltoall`、`cc.permute` 等 movement；
- 必须由 verifier 检查地址规律、core group、slot、buffer、alignment 和硬件 collective 支持；
- 如果不满足要求，verifier 应拒绝或要求改变 placement/layout。
```

### 5.3 加入 verifier 规则

在 verifier rules 中增加：

```text
owner-preserving transform rule：

对于 shape/layout transform op，verifier 必须计算或保守判断 transform 前后的 owner mapping。若 transform 被标记为 local / layout-only，但 owner mapping 改变，则 verifier 报错。若 transform 需要 owner-changing，则 IR 必须显式包含 movement op。
```

### 5.4 建议 IR 表达

加入示例：

#### local transpose

```mlir
%y = ddf.local_transpose %x
     {perm = [1, 0]}
```

约束：

```text
必须 owner-preserving。
```

#### transpose + redistribution

```mlir
%t = ddf.local_transpose %x
     {perm = [1, 0]}

%y = ddf.redistribute %t
     {from = shard(axis=1), to = shard(axis=0)}
```

#### local broadcast

```mlir
%y = ddf.local_broadcast %x
     {from_shape = [M, 1], to_shape = [M, N]}
```

约束：

```text
生成本核输出 shard 所需输入必须已在本核可见。
```

#### shard to replica broadcast

```mlir
%x_repl = cc.allgather %x_shard
          {axis = M, group = %mesh}

%y = ddf.local_broadcast %x_repl
     {from_shape = [M, 1], to_shape = [M, N]}
```

或：

```mlir
%x_repl = cc.broadcast %x_local
          {root = %core0, group = %row_group}
```

但必须说明：

```text
`cc.broadcast` 是 NoC 通信原语；`ddf.local_broadcast` 是张量 shape 扩展。二者不能混为一谈。
```

### 5.5 tensor broadcast 与 NoC broadcast 必须区分

请加入小节或警告框：

```text
Tensor broadcast 与 NoC broadcast 是两个不同概念：

- tensor broadcast：张量 shape 语义，例如 `[M,1] -> [M,N]`；
- NoC broadcast：跨核通信原语，例如某个 core 将 L1 数据广播给一组 cores。

二者可能在 lowering 中组合，但不能用一个 `broadcast` op 同时表达。第二层 ddf IR 必须区分 `ddf.local_broadcast` 与 `cc.broadcast`。
```

### 5.6 与 CUDA / Ascend C 的差异说明

在本节末尾加入短对比：

```text
在 CUDA / Ascend C 中，owner-changing 的 transpose / broadcast 可以通过 GM / global memory 作为中转：先写出新 layout 到 GM，再由后续 kernel 读取。WSE 没有这种核间共享 workspace，因此 owner-changing transform 必须显式表达为 NoC movement，而不是普通 shape/layout op。
```

---

## 6. 示例文档修改计划

目标文件：

```text
docs/wse_operator_examples.md
```

### 6.1 新增小节

建议在示例文档中增加一个小节：

```text
## Shape/Layout Transform 示例：transpose 与 broadcast
```

可放在 FFN / Flash / Ring 之后，DeepSeek 映射之前；也可以作为“补充示例”。

### 6.2 transpose 示例

加入两个例子。

#### 合法 local transpose

```text
X: [M, N], placement = shard(axis=0)
Y = transpose(X): [N, M], placement = shard(axis=1)
```

说明：

```text
输入按 M 轴切分。transpose 后，原 M 轴变成输出的 axis=1。如果输出 placement 也随轴变换为 shard(axis=1)，则每个元素的 owner core 不变。该操作可 lowering 为 local transpose + placement metadata update。
```

#### 需要 redistribute 的 transpose

```text
X: [M, N], placement = shard(axis=0)
Y = transpose(X): [N, M], placement = shard(axis=0)
```

说明：

```text
输入按 M 切分，输出要求按 N 切分，元素 owner 发生变化。该操作不能作为普通 transpose lowering，必须显式表达为 local transpose + ddf.redistribute / cc.alltoall / cc.permute。
```

### 6.3 broadcast 示例

加入两个例子。

#### 合法 local broadcast

```text
x: [M, 1], placement = shard(axis=0)
y = broadcast(x): [M, N], placement = shard(axis=0)
```

说明：

```text
每个 core 持有一段 M，对应输出也仍按 M 切分。每个 core 已经拥有生成本地输出 shard 所需的 x，因此可以 local_broadcast。
```

#### 需要 movement 的 broadcast

```text
x: [M, 1], placement = shard(axis=0)
y = broadcast(x): [M, N], placement = replica
```

说明：

```text
输出要求每个 core 拥有完整 [M,N]，但每个 core 原来只拥有一段 M。该操作需要 cc.allgather / cc.broadcast / cc.multicast 后再 local_broadcast，不能作为普通 tensor broadcast。
```

### 6.4 bias broadcast 示例

建议加入一个与实际算子更贴近的例子：

```text
x: [M, N], placement = shard(axis=0)
bias: [N], placement = replica
y = x + bias
```

说明：

```text
bias 是 replica，每个 core 都拥有完整 bias。bias broadcast 到 [M_local, N] 是 local_broadcast，不需要通信。
```

再给出反例：

```text
x: [M, N], placement = shard(axis=0 over M)
bias: [N], placement = shard(axis=0 over N)
```

说明：

```text
每个 core 的 x shard 需要完整 N 维 bias，但 bias 被按 N 切分。此时需要 cc.allgather(bias) + local_broadcast，或将 x 的 placement 改写为与 bias shard 兼容的 shard-aware add。
```

---

## 7. 附录文档修改计划

目标文件：

```text
docs/wse_appendix_and_open_issues.md
```

### 7.1 建议位置

在“架构与编程模型对照”中加入一个短小节：

```text
### CUDA / Ascend C 中的全局 layout transform 与 WSE 的差异
```

### 7.2 建议内容

加入如下要点：

```text
在 CUDA / Ascend C 中，transpose / broadcast / reshape 这类 layout 或 shape 变换，即使涉及跨 block 或跨 AI Core 的数据重排，也通常可以借助 GM / global memory 作为中转。一个 kernel 可以写出新的 layout，后续 kernel 再读取新的 layout。

WSE 的 local DRAM 是每核私有的，不构成核间共享 workspace。因此，任何会改变元素 owner core 的 layout transform 都不能被隐藏为普通 tensor op，而必须显式进入 movement IR。这个差异是 WSE 必须区分第一层 tensor 语义、第二层 distributed movement 语义和第三层硬件 NoC 指令的原因之一。
```

---

## 8. 术语建议

请在相关文档中统一以下术语：

| 术语 | 建议含义 |
|---|---|
| `owner` | 某个 tensor 元素当前归属的 core |
| `owner-preserving` | transform 前后元素 owner 不变 |
| `owner-changing` | transform 后元素需要移动到其他 core |
| `local_broadcast` | 本核内 shape 扩展 |
| `cc.broadcast` | NoC 通信广播 |
| `local_transpose` | 本核内 tile transpose |
| `redistribute` | 改变 placement / owner mapping 的跨核 movement |
| `tensor broadcast` | 张量 shape 语义 |
| `NoC broadcast` | 硬件通信语义 |

不要混用 `broadcast` 这个词而不说明它是 tensor broadcast 还是 NoC broadcast。

---

## 9. 与第一层 / 第二层语义的关系

请在主文档或 IR 文档中明确加入以下总结性表述：

```text
Shape/layout transform 的 owner-preserving 规则说明，WSE 不能只靠第三层硬件指令来表达算子语义。

第一层 DSL 需要保留用户的 tensor 语义，例如 `transpose`、`broadcast`、`x + bias`。这些语义本身不指定跨核通信。

第二层 ddf IR 需要结合 placement、layout 和 consumer demand 判断这些 tensor 语义是否 owner-preserving。如果 owner 不变，则 lowering 为 local shape/layout transform；如果 owner 改变，则必须显式生成 movement / redistribution。

第三层 hardware IR 只承接具体执行动作，例如 local tile transpose、local broadcast、NoC allgather、NoC broadcast、NoC alltoall 或 write_notify fallback。第三层不应反向猜测第一层 tensor 语义。
```

这段是本次补充的关键。它能直接支撑文档主线：

> 必须提炼出第一层与第二层编程语义表达，不能把 WSE 编程模型降格为 CUDA / Ascend C 风格的局部 kernel + load/store 编码问题。

---

## 10. Codex 执行步骤

### Step 1：修改主文档

修改：

```text
docs/wse_operator_language_requirements.md
```

加入短小节：

```text
Shape/Layout Transform 的 owner-preserving 约束
```

说明：

- 普通 shape/layout op 只能 owner-preserving；
- owner-changing 必须 movement；
- 这体现 WSE 与 CUDA / Ascend C 的差异；
- 这说明第一层和第二层语义是必要的。

### Step 2：修改 IR/硬件映射文档

修改：

```text
docs/wse_ir_and_hardware_mapping.md
```

新增完整规则章节：

```text
Shape/Layout Transform 与 Redistribution 的边界
```

加入：

- owner-preserving 定义；
- verifier 规则；
- local transpose / redistribute 示例；
- tensor broadcast 与 NoC broadcast 区分；
- local_broadcast / cc.broadcast IR 示例；
- 与 CUDA / Ascend C 的差异说明。

### Step 3：修改示例文档

修改：

```text
docs/wse_operator_examples.md
```

新增示例小节：

```text
Shape/Layout Transform 示例：transpose 与 broadcast
```

包含：

- local transpose 示例；
- transpose + redistribute 示例；
- local broadcast 示例；
- broadcast + movement 示例；
- bias broadcast 示例。

### Step 4：修改附录

修改：

```text
docs/wse_appendix_and_open_issues.md
```

在架构对照中加入：

```text
CUDA / Ascend C 中的全局 layout transform 与 WSE 的差异
```

保持简短，不要抢主文档职责。

### Step 5：检查术语一致性

全局检查：

```text
local_broadcast
cc.broadcast
local_transpose
redistribute
owner-preserving
owner-changing
tensor broadcast
NoC broadcast
```

确保用法一致。

---

## 11. 禁止事项

Codex 执行时不要：

1. 不要改变当前四文档结构；
2. 不要把本补充写成独立新文档；
3. 不要把主文档写得过长；
4. 不要把 CUDA / Ascend C 对照写成教程；
5. 不要声称 shard tensor 绝对不能 transpose / broadcast；
6. 不要把 tensor broadcast 和 NoC broadcast 混为一谈；
7. 不要让普通 `transpose` / `broadcast` 隐式改变 owner；
8. 不要默认 owner-changing transform 可以靠 local DRAM 或 load/store 解决；
9. 不要把第三层硬件 IR 写成能自动推断第一层 tensor 语义；
10. 不要引入未经原文讨论的新硬件能力。

---

## 12. 验收标准

完成后，文档应满足以下标准：

1. 主文档明确提到 shape/layout transform 的 owner-preserving 约束；
2. IR/硬件映射文档有完整 verifier 规则；
3. 示例文档有 transpose 与 broadcast 的正反例；
4. 附录有 CUDA / Ascend C 与 WSE 在全局 layout transform 上的差异说明；
5. 文档明确区分：
   - tensor broadcast；
   - NoC broadcast；
   - local transpose；
   - redistribution；
6. 文档明确说明：
   - replica tensor 的 transpose / broadcast 通常可以 local；
   - shard tensor 的 transpose / broadcast 不一定非法；
   - 只有 owner-changing 的 transform 才必须 movement；
7. 文档明确说明：
   - owner-changing transform 不能隐式依赖 GM / global memory；
   - 这正是第一层 tensor 语义和第二层 distributed movement 语义存在的必要性；
8. 不新增冗余文件；
9. 不破坏现有主线；
10. 不削弱 `allgather / broadcast / multicast / reduce` 二层/三层一等性的论证。

---

## 13. 给 Codex 的简短启动指令

可以直接对 Codex 说：

```text
请根据 `wse_shape_layout_owner_preserving_plan.md` 对当前 docs 做小范围补充。不要改变四文档结构，不要新增独立文档。

重点加入一条规则：`transpose / broadcast / reshape / expand / layout_cast` 等 shape/layout op 在 WSE 上默认只能 owner-preserving；如果 transform 会改变元素 owner core，必须显式 lowering 为 `ddf.redistribute / cc.allgather / cc.broadcast / cc.multicast / cc.alltoall / cc.permute` 等 movement，不能隐式依赖 GM/global memory 或普通 load/store。

请分别修改：
1. `wse_operator_language_requirements.md`：加入短小节，说明规则及其对第一层/第二层语义必要性的支撑；
2. `wse_ir_and_hardware_mapping.md`：加入完整 verifier 规则、IR 示例、tensor broadcast 与 NoC broadcast 区分；
3. `wse_operator_examples.md`：加入 transpose / broadcast 的 owner-preserving 与 owner-changing 示例；
4. `wse_appendix_and_open_issues.md`：加入 CUDA / Ascend C 中全局 layout transform 与 WSE 的差异。

完成后输出修改说明和 diff。
```
