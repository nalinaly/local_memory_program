# WSE 文档重构 Codex 执行计划

## 0. 本计划的目的

本计划用于指导 Codex 对当前 WSE 算子编程模型相关文档进行实际重构。

当前问题不是“内容不够”，而是：

1. 文档有些啰嗦；
2. 主线和章节层次不够清晰；
3. 当前两份主产出同时承担“主文档 / IR 规范 / 示例证明 / 架构对照 / 附录”的角色；
4. 一些关键判断没有被提升到主线位置，尤其是：
   - WSE 硬件会增加 NoC 级 broadcast / multicast / allgather / reduce 等硬化通信指令；
   - 因此 `allgather` 这类核间通信不应默认 lowering 成普通 load/store 组合；
   - 核间通信应同时是第二层 ddf IR 的语义一等公民，以及第三层 hardware / tile IR 的硬件一等公民；
   - 真正困难不只是 `map + reduction_state`，而是结合律约束、硬化 collective 地址规律、跨核流水同步、DRAM 波动与 prefetch 之间的共同编译问题。

最终目标是形成一套：

> **条理清晰、不冗余啰嗦、主文档可独立阅读，同时又能通过规范文档、示例文档和附录互相参考印证的文档体系。**

---

## 1. 总体结论：不保持当前两个文档原状，也不合并成一个超长文档

推荐路线：

> **一个主文档 + 三个核心支撑文档 + 若干附录。**

理由：

1. **只保留当前两个文档原状不合适**：当前两个文档都太大而全，主线、规范、示例、证明、对照互相混在一起，继续轻微润色无法解决“条理不清”和“冗余”问题。
2. **全部合成一个文档也不合适**：会得到一个更长的超大文档，虽然自包含，但读者负担更重，Codex 后续维护也困难。
3. **拆成主文档 + 支撑文档更合适**：主文档负责清楚回答“WSE 对算子语言的新诉求”，支撑文档分别承接 IR 规范、硬件映射、示例证明和架构对照。

最终文档体系应满足：

- 主文档 20～30 分钟可读完；
- 主文档不被代码、IR spec、长对照淹没；
- 示例文档可以证明主文档观点；
- IR 规范可以供实现者参考；
- 硬件映射文档明确 NoC collective 是第三层一等能力；
- 附录保留现有材料的技术深度。

---

## 2. Codex 执行原则

### 2.1 不要直接“大改成一篇新文章”

Codex 不应直接把所有内容重新写成一篇新的长文档。当前材料中有大量有价值内容，应通过“拆分、降重、重排、提炼”来保留。

### 2.2 不要保持当前两个文档原状

当前两个主产出：

- `wse_local_memory_programming_model.md`
- `ffn-flash-ring-opus-code.md`

都过于大而全，不建议继续保持现状。它们应被拆分并重新定位。

### 2.3 不要拆得过碎

不建议拆成大量零散小文档，避免读者需要在十几个文件之间跳转。推荐采用：

> **一个主文档 + 三个核心支撑文档 + 若干附录。**

其中主文档必须能够独立回答“WSE 架构对算子语言的新诉求是什么”。

### 2.4 不新增未经讨论的新技术判断

Codex 可以重组、压缩、归纳、改写已有观点，但不要主动引入新的芯片规格、新的硬件假设或未经原文支持的新术语。

允许强化和显式化以下已确认判断：

1. 核间通信在第二层和第三层都应是一等公民；
2. `allgather` 不应默认由普通 load/store 拼装；
3. 结合律 / 交换律决定通信拓扑和到达顺序的自由度；
4. 硬化 collective 要求编译器生成规则地址；
5. 跨核流水需要前同步与后并发；
6. local DRAM 波动使全局 cycle-exact 编译不可行，需采用 event-driven + prefetch + multibuffer 的弹性流水。

---

## 3. 推荐目标文件结构

请在 `docs/` 目录下形成如下文档结构。

如果当前仓库没有 `docs/` 目录，则新建。

```text
docs/
  wse_operator_language_requirements.md
  ddf_ir_spec.md
  hardware_tile_ir_mapping.md
  wse_operator_examples_ffn_flash_ring.md
  reduction_state_appendix.md
  architecture_comparison_appendix.md
  deepseek_decode_mapping.md
  roadmap_and_open_issues.md
```

### 3.1 主文档

```text
docs/wse_operator_language_requirements.md
```

定位：

> 唯一主文档。回答 `goal.txt` 的原始问题：WSE 这种 local memory + NoC + event/notify 架构，对算子编程语言提出了哪些新要求。

主文档应做到：

- 读者不看其他文档，也能明白核心观点；
- 不塞长代码；
- 不展开完整 IR spec；
- 不写长篇 Groq / Cerebras / Voxel 对照；
- 只保留三大示例的摘要；
- 把“核间通信双重一等性”和“四个真实挑战”提升为主章节。

### 3.2 第二层 IR 规范

```text
docs/ddf_ir_spec.md
```

定位：

> 第二层 ddf IR 的语义规范。

内容包括：

- memory space；
- placement；
- tensor / state / partial 类型；
- `ddf.stream`；
- `cc.allgather`；
- `cc.reduce`；
- `cc.broadcast`；
- `cc.multicast`；
- `ddf.ring`；
- `write_notify`；
- `on_arrive`；
- counter；
- epoch；
- slot lifecycle；
- verifier 规则；
- 与第三层 hardware IR 的接口边界。

### 3.3 第三层硬件映射

```text
docs/hardware_tile_ir_mapping.md
```

定位：

> 第三层 hardware / tile IR 如何承接 tile compute、DMA、NoC 指令和硬化 collective。

必须明确：

- 第三层不是只做单核 compute；
- 第三层不重新决定通信语义，但必须能表达硬件 NoC 指令；
- `allgather / broadcast / multicast / reduce` 可以 lowering 到硬件 collective；
- fallback 才是 `write_notify` / 点对点搬运；
- `load_dram` / `prefetch` / `multibuffer` / `noc.*` 指令如何协作。

### 3.4 示例文档

```text
docs/wse_operator_examples_ffn_flash_ring.md
```

定位：

> 用 FFN / FlashAttention / Ring-KV 三个场景证明主文档抽象够用。

该文档不再承担主文档职责，只做示例和验证。

### 3.5 reduction_state 附录

```text
docs/reduction_state_appendix.md
```

定位：

> 放 online reduction monoid 的形式化说明、`init/update/merge/finalize`、online softmax、sum 退化态、结合律/交换律 verifier 等。

### 3.6 架构对照附录

```text
docs/architecture_comparison_appendix.md
```

定位：

> 放 Groq / Cerebras / Voxel / GPU / NPU 的长对照材料。

主文档只保留必要差异，详细对照移入这里。

### 3.7 DeepSeek 映射文档

```text
docs/deepseek_decode_mapping.md
```

定位：

> DeepSeek V4 decode 一层的算子映射、权重 / KV / attention / FFN 场景归类。

如果当前 DeepSeek 内容不多，也可以暂时放在示例文档末尾，后续再拆。

### 3.8 Roadmap 和开放问题

```text
docs/roadmap_and_open_issues.md
```

定位：

> 放 prefill、MoE top-k routing、dynamic dispatch、sampling、mesh-aware scheduling 等非一期内容。

---

## 4. 当前文件迁移表

请根据以下迁移表处理当前文件。

| 当前文件 | 处理方式 |
|---|---|
| `goal.txt` | 保留为原始目标；其核心内容并入主文档第 1 章 |
| `wse_local_memory_programming_model.md` | 重构为主文档 `wse_operator_language_requirements.md` 的主要来源 |
| `ffn-flash-ring-opus-code.md` | 拆成示例文档、ddf IR 规范、hardware mapping、DeepSeek 映射等部分 |
| `wse_reduction_state_dataflow.md` | 作为 `reduction_state_appendix.md` 的来源；删去重复主线表述，保留形式化价值 |
| `wse_document_revision_suggestions.md` | 作为本轮重构依据，不作为最终发布文档的一部分 |

---

## 5. 主文档目标结构

请将 `docs/wse_operator_language_requirements.md` 组织为如下结构。

```text
# WSE Local Memory 架构下的算子语言新诉求

0. 结论先行
1. 硬件事实与编程后果
2. 语言新要求
3. 核间通信的双重一等性
4. WSE 编程语言的真实挑战
5. 三层分工
6. 三个代表场景摘要
7. Verifier 与 Cost Model
8. 一期范围与后续扩展
```

---

## 6. 主文档第 0 章：结论先行

### 6.1 必须表达的核心结论

请把主文档开头的核心结论改为：

```text
WSE 算子语言的新要求，不是多几个内置 op，而是必须把 placement、movement、online reduction_state、event-driven pipeline 和 elastic prefetch 同时变成一等概念。

因为 WSE 没有 global memory 作为 kernel 之间的 workspace，partial、状态、KV/权重流、跨核合并、NoC collective 和同步事件都不能再隐含在运行时或全局内存里，而必须在语言 / IR 中显式表达。
```

### 6.2 替换过窄表达

避免把全文主线写成：

```text
一切算子 = map + reduction_state
```

应改成：

```text
WSE 算子语言 =
    placement
  + local map / tile compute
  + online reduction_state
  + movement / NoC collective
  + event-driven pipeline
  + elastic prefetch / multibuffer
  + verifier / cost model
```

### 6.3 解释每个概念

在第 0 章用简短 bullet 解释：

- `placement`：决定数据如何分布、哪根轴被 shard、哪里产生 partial；
- `map`：本核 tile compute，产生本地结果或 partial；
- `reduction_state`：定义 partial 如何在线、可重排、可合并；
- `movement`：表达跨核供数、广播、合并、环流、集合通信；
- `event-driven pipeline`：表达 notify、on_arrive、counter、slot、epoch；
- `elastic prefetch`：通过 async prefetch、多缓冲、slack window 吸收 DRAM 波动；
- `verifier / cost model`：保证语义合法、容量安全、死锁安全和 overlap 可行。

---

## 7. 主文档第 1 章：硬件事实与编程后果

### 7.1 来自 goal.txt 的核心硬件事实

请从 `goal.txt` 中提炼如下内容：

1. GPU / NPU 有 L2 / HBM 这类核间共享 global memory；
2. Groq 是纯 SRAM，没有 L2 / HBM；
3. WSE 有：
   - 每核 L1，核内可见；
   - L1 通过 NoC 核间可访问；
   - 每核 local DRAM，约 300MB，只能与本核 L1 互通，不能核间访问；
   - batch_memory 是对外 I/O 边界；
   - NoC 是类集合通信语义，不是完全无感知 load/store；
   - 控制总线提供 event record / notify；
   - 数据搬运指令包括 local DRAM→L1、本核 L1→远端 L1；
   - 计算指令只能写本核 L1。

### 7.2 编程后果

本章要直接推出以下后果：

1. 不能依赖 GPU 式 global workspace；
2. partial 不能落 GM 等下一个 kernel combine；
3. 跨核通信不能被隐藏成普通内存访问；
4. 算子内部必须显式表达：
   - 数据分布；
   - 归约状态；
   - 通信语义；
   - 同步事件；
   - L1 residency；
   - DRAM prefetch 与 buffering。

---

## 8. 主文档第 2 章：语言新要求

这一章不要写成长篇证明，写成“语言必须具备的表达能力”。

建议结构：

```text
2.1 memory space type
2.2 placement
2.3 local map / tile compute
2.4 reduction_state
2.5 movement / NoC collective
2.6 event-driven pipeline
2.7 elastic prefetch / multibuffer
2.8 verifier / cost model
```

### 8.1 memory space type

必须表达：

- `l1`；
- `local_dram`；
- `batch_memory`；
- 计算只直接作用于本核 L1；
- local DRAM 必须通过 `load_dram / prefetch` 进入 L1；
- 远端 L1 通过 NoC movement 到达。

### 8.2 placement

必须表达：

- `shard(axis)`；
- `replicate`；
- `partial(axis, op)`；
- placement 决定 partial 是否产生；
- placement propagation 决定是否需要 `allgather / reduce / broadcast`；
- placement 不只是逻辑切分，还必须能推导物理 core group、layout、alignment、collective compatibility。

### 8.3 map

必须表达：

- map 是本核 tile compute；
- map 对 placement 正交；
- map 可以在 sharded / replicated 数据上执行；
- map 可能产生 partial。

### 8.4 reduction_state

必须表达：

- `init / update / merge / finalize`；
- `update` 处理容量 streaming；
- `merge` 处理分布 reduction；
- `finalize` 与 `merge` 正交；
- sum 是退化态；
- online softmax 是满配态；
- 结合律 / 交换律决定通信重排自由度。

### 8.5 movement / NoC collective

必须表达：

- `stream`；
- `ring`；
- `reduce_tree`；
- `allgather`；
- `broadcast`；
- `multicast`；
- `write_notify` fallback；
- movement 是第二层语义一等公民；
- movement 可以 lowering 到第三层 NoC 硬件指令。

### 8.6 event-driven pipeline

必须表达：

- `write_notify`；
- `on_arrive`；
- `counter`；
- `epoch`；
- `slot lifecycle`；
- `source tag`；
- `consume-as-arrived`；
- barrier 不是默认同步模型。

### 8.7 elastic prefetch / multibuffer

必须表达：

- DRAM load 有波动；
- prefetch 是为了暴露请求和平滑波动，不是为了 cycle 对齐；
- 双缓冲 / 三缓冲用于吸收不确定性；
- cost model 用 slack window 而不是固定 cycle 点。

---

## 9. 主文档第 3 章：核间通信的双重一等性

请新增独立章节，标题建议为：

```text
# 3. 核间通信的双重一等性：L2 是语义一等，L3 是硬件一等
```

本章必须表达以下观点。

### 9.1 关键判断

```text
WSE 的核间通信不能被视为普通 load/store 的组合优化。由于硬件 NoC 提供类集合通信能力，并可能提供 broadcast / multicast / allgather / reduce 等硬化通路，编程语言必须在两个层级同时承认核间通信的一等地位。
```

### 9.2 第二层：语义一等

写清楚：

- `cc.allgather`；
- `cc.reduce`；
- `ddf.ring`；
- `cc.broadcast`；
- `cc.multicast`；
- `write_notify`；
- `on_arrive`；

这些 op 在第二层表达：

- 需要什么通信；
- 通信服务于什么语义；
- 数据是否允许流式消费；
- 是否需要顺序；
- 是否允许乱序；
- 如何计数完成；
- 如何绑定 consumer。

### 9.3 第三层：硬件一等

写清楚：

- 第三层不重新决定通信语义；
- 但第三层必须能表达硬件 NoC 指令；
- 第二层 `allgather` 不应默认 lowering 成 load/store loop；
- 应优先 lowering 到：
  - NoC broadcast；
  - NoC multicast；
  - NoC allgather；
  - NoC reduce；
  - collective DMA；
  - runtime ABI hook；
- fallback 才使用 `write_notify` 点对点拼装。

### 9.4 必须加入的对比

加入以下错误/正确对比：

```text
错误分层：
第二层 allgather → 第三层 load/store 循环

正确分层：
第二层 cc.allgather 表达语义与依赖
    → cost model 选择 bulk-HW / ring / tiled multicast / fallback p2p
    → 第三层映射到 NoC broadcast / multicast / collective DMA / runtime hook
```

### 9.5 第三层示意 IR

加入简短示例：

```mlir
hw.noc.broadcast %src, %dst, group=%row_group
hw.noc.multicast %src, %dst, group=%rect_group
hw.noc.allgather %src, %dst, group=%mesh_group
hw.noc.reduce %partial, %out, op=sum, group=%tree_group
hw.noc.wait %event
```

说明这些不是用户第一层手写，而是第二层 collective lowering 的硬件实现。

---

## 10. 主文档第 4 章：WSE 编程语言的真实挑战

请新增独立章节，标题建议为：

```text
# 4. WSE 编程语言的真实挑战：通信、同步与 DRAM 不确定性的共同编译
```

这一章要完整表达用户提出的四点。

### 10.1 挑战一：结合律是通信拓扑自由度的许可证

必须表达：

1. 结合律不是普通数学注解；
2. 它决定编译器能否改变 reduce topology；
3. 对 `sum reduction`，应允许选择：
   - 指定顺序相加；
   - 两两树形相加；
   - k-ary tree；
   - 乱序到达后合并；
4. 对 `allgather`，如果只是数据重组，通常可以允许乱序到达后按 offset 放置；
5. 对 floating-point reduction，乱序相加会影响 bitwise 结果；
6. 因此语言需要语义档位。

建议加入表格：

| 语义档位 | 含义 | 编译器允许的通信策略 |
|---|---|---|
| strict_ordered | 固定顺序，bitwise 更稳定 | 固定 reduce order，不允许乱序合并 |
| pairwise_tree | 指定两两相加或固定树 | 可使用固定 tree，结果可复现 |
| associative_reorderable | 允许结合律重排 | 可选择不同 tree / k-ary tree |
| commutative_unordered | 允许乱序到达与合并 | 可使用 on_arrive / counter / unordered collective |

### 10.2 挑战二：硬化 collective 要求规则地址，通信必须由编译器给出

必须表达：

1. 硬件 collective 通常需要规则地址；
2. 不能靠用户手写不规则 send/recv；
3. 不能靠后端临时拼 load/store；
4. 编译器必须从 placement、layout、consumer demand 推导通信；
5. placement 需要包含或推导：
   - logical shard axis；
   - physical core group；
   - local tile layout；
   - remote receive layout；
   - alignment；
   - stride；
   - packing；
   - collective compatibility；
6. 如果不满足硬化 collective 要求，才 fallback 到点对点 `write_notify`。

### 10.3 挑战三：前同步推出后并发

必须表达：

1. 高效核间流水需要接收方提前准备：
   - buffer slot；
   - counter；
   - epoch；
   - source tag；
   - consumer contract；
2. 这就是前同步；
3. 但如果数据到达后仍等待 barrier，则无法掩盖 compute 和 load_dram；
4. 因此必须支持后并发：
   - `on_arrive`；
   - `notify`；
   - consume-as-arrived；
   - local callback；
   - counter 到达触发；
5. 或者在非常确定的路径中使用 cycle-based 编译假设；
6. 但 WSE 的全局模型不应默认 Groq 式 cycle-exact。

### 10.4 挑战四：DRAM 波动使 cycle 对齐编译不可行

必须表达：

1. local DRAM load 存在波动；
2. 大颗粒连续访存要求引发 prefetch；
3. prefetch 是为了平滑 DRAM 波动，不是保证精确 cycle 到达；
4. 因此不应承诺如下静态节拍：

```text
cycle 100: tile i 到 L1
cycle 104: compute i 开始
cycle 108: NoC send i 开始
cycle 112: remote consume i 开始
```

5. 应改为：
   - async prefetch；
   - double / triple buffer；
   - event completion；
   - slack window；
   - capacity-safe scheduling；
   - best-effort overlap；
6. cost model 用区间和裕量，而不是固定单点 latency。

---

## 11. 主文档第 5 章：三层分工

请将三层分工改成如下表述。

| 层级 | 负责什么 | 通信地位 |
|---|---|---|
| 第一层 DSL | 表达算法语义、placement 意图、reduction_state 名称 | 用户不直接写底层 send/wait，但 placement 会触发通信 |
| 第二层 ddf IR | 表达分布、partial、movement、collective、状态、事件依赖 | 通信是语义一等公民 |
| 第三层 hardware / tile IR | 表达本核 tile compute、DMA、prefetch、NoC 指令、硬件 collective intrinsic | 通信是硬件一等公民 |

必须避免再写：

```text
第三层只做单核 tile compute
```

应改成：

```text
第三层仍然以每个 core 的本地程序为视角，但这个本地程序可以发起 DMA、prefetch 和 NoC collective 指令。第三层不重新推导 collective 的语义，但必须保留承接硬件 collective 的表达面。
```

---

## 12. 主文档第 6 章：三个代表场景摘要

主文档只做摘要，不放长代码。

建议表格：

| 场景 | 放不下什么 | 切哪根轴 | 核心机制 | 证明的语言要求 |
|---|---|---|---|---|
| FFN | 权重 | k / n | placement + sum reduction + allgather/reduce | placement 会推出 collective |
| FlashAttention | 中间值 `QK^T` | softmax reduction axis | online_softmax state + streaming | reduction_state 让 full-axis op 在线化 |
| Ring / KV shard | 输入 / KV cache | seqlen | movement + online state merge | movement 与 on_arrive 是一等语义 |

每个场景只写 3～5 段，长推导移入 `wse_operator_examples_ffn_flash_ring.md`。

---

## 13. 示例文档重构计划

将 `ffn-flash-ring-opus-code.md` 重构为：

```text
docs/wse_operator_examples_ffn_flash_ring.md
```

每个场景统一使用以下模板。

```text
1. 场景目标
2. 放不下什么
3. 切哪根轴
4. placement 如何表达
5. 是否产生 partial
6. 使用什么 reduction_state
7. 使用什么 movement
8. 第二层 ddf IR 如何表达
9. 第三层可能如何 lowering
10. verifier 检查什么
11. cost model 关注什么
12. 该场景证明了哪条语言要求
```

### 13.1 FFN 场景必须强化

FFN 场景必须增加：

- `allgather` 不是用户手写；
- `allgather` 是由 placement propagation 推导出来；
- 第二层出现 `cc.allgather`；
- 第三层可以 lowering 到硬件 broadcast / multicast / allgather；
- fallback 才是点对点 `write_notify`。

### 13.2 Flash 场景必须降噪

Flash 场景重点只保留：

- 中间值撑爆 L1；
- 不 materialize `S=QK^T`；
- online_softmax state；
- `update / merge / finalize` 区分；
- 这是容量 streaming 轴的代表。

不要在 Flash 场景里重复完整硬件架构总论。

### 13.3 Ring / KV shard 场景必须强化

Ring 场景必须增加：

- movement 是一等语义；
- ring 是 movement 的一种，不是 reduction_state 本身；
- reduce_tree 与 ring 的区别；
- 是否允许乱序 merge 取决于 `reduction_state` 的语义档位；
- `on_arrive` / `notify` 是跨核流水核心。

---

## 14. ddf IR 规范重构计划

从现有两篇文档中抽取 IR 规范，形成：

```text
docs/ddf_ir_spec.md
```

建议结构：

```text
# ddf IR Spec

1. 设计目标
2. Memory Space
3. Placement Type
4. Tensor / State / Partial Type
5. reduction_state Declaration
6. Movement Ops
   6.1 ddf.stream
   6.2 cc.allgather
   6.3 cc.broadcast / cc.multicast
   6.4 cc.reduce
   6.5 ddf.ring
   6.6 write_notify
7. Event and Sync Ops
   7.1 on_arrive
   7.2 wait_counter
   7.3 epoch
   7.4 slot lifecycle
8. Prefetch and Buffering
9. Verifier Rules
10. Lowering Contract to Hardware IR
```

注意：

- ddf IR 规范不要再解释 Groq / Cerebras；
- 不要展开 DeepSeek 场景；
- 不要长篇证明完备性；
- 规范语言要精确、可实现。

---

## 15. hardware tile IR 映射计划

新建：

```text
docs/hardware_tile_ir_mapping.md
```

建议结构：

```text
# Hardware / Tile IR Mapping

1. 第三层定位
2. Tile Compute
3. local DRAM → L1
   3.1 load_dram
   3.2 prefetch
   3.3 double / triple buffer
4. L1 → remote L1
   4.1 write_notify fallback
   4.2 event record / notify
5. NoC Collective Instructions
   5.1 broadcast
   5.2 multicast
   5.3 allgather
   5.4 reduce
6. ddf collective 到 hardware collective 的 lowering
7. 地址规律与硬件约束
8. cycle-based 局部假设与 event-driven 全局模型
9. fallback 策略
```

必须强调：

```text
第三层不是“没有通信”的单核 compute IR。它是每个 core 的本地程序视角，但该程序可以发起 NoC collective 指令。
```

---

## 16. reduction_state 附录计划

将 `wse_reduction_state_dataflow.md` 的有价值部分迁移到：

```text
docs/reduction_state_appendix.md
```

建议结构：

```text
# reduction_state Appendix

1. online reduction monoid 定义
2. init / update / merge / finalize
3. sum 退化态
4. online_softmax 满配态
5. finalize 与 merge 的正交性
6. 结合律 / 交换律 / deterministic mode
7. 4 核 reduce tree 示例
8. verifier 规则
```

注意：

- 不要再作为主文档；
- 不要重复 WSE 整体架构；
- 只保留形式化和例子；
- 可以保留“历史来源说明”，但不要让读者误以为这是必须先读的文件。

---

## 17. 架构对照附录计划

新建：

```text
docs/architecture_comparison_appendix.md
```

迁移 Groq / Cerebras / Voxel 的长对照。

主文档只保留简短结论：

```text
GPU/NPU 有 global memory，因此 partial 可以落 workspace 后由后续 kernel combine。
Groq 纯 SRAM，cycle-exact 静态调度更可行。
WSE 多了 local DRAM，容量更大，但 DRAM 波动使全局 cycle-exact 不可行，需要 event-driven + prefetch 的弹性流水。
```

详细对照全部放附录。

---

## 18. DeepSeek decode 映射计划

如果保留 DeepSeek V4 decode 一层内容，请新建：

```text
docs/deepseek_decode_mapping.md
```

建议只做映射表，不写成长篇主论证。

结构：

```text
# DeepSeek Decode Mapping

1. Scope
2. Tensor / Weight Residency Assumption
3. FFN Mapping
4. Attention / KV Mapping
5. QKV / Output Projection
6. Which Scenario Each Operator Belongs To
7. Open Issues
```

如果当前阶段内容还不够完整，可以暂时只保留 TODO 和少量表格。

---

## 19. 分阶段 Patch 计划

请 Codex 按阶段执行，不要一次性提交巨大 patch。

### Phase 0：建立新目录和空骨架

动作：

1. 新建 `docs/`；
2. 创建 8 个目标 md 文件；
3. 每个文件写入标题、定位、目录；
4. 暂不大规模迁移正文。

验收标准：

- 文件结构存在；
- 每个文件的定位清楚；
- 主文档目录与本计划一致。

### Phase 1：重构主文档前四章

动作：

1. 创建或重写 `docs/wse_operator_language_requirements.md`；
2. 写完：
   - 第 0 章结论先行；
   - 第 1 章硬件事实与编程后果；
   - 第 2 章语言新要求；
   - 第 3 章核间通信双重一等性；
   - 第 4 章真实挑战；
3. 从原文迁移必要内容；
4. 删除重复证明和长代码。

验收标准：

- 主文档前 40% 可以独立说明 WSE 语言新要求；
- 明确出现 `allgather` 二层/三层一等公民；
- 明确出现四个真实挑战；
- 不出现大段示例代码；
- 不再把 `map + reduction_state` 当成唯一总公式。

### Phase 2：完成主文档后四章

动作：

1. 写第 5 章三层分工；
2. 写第 6 章三个代表场景摘要；
3. 写第 7 章 verifier 与 cost model；
4. 写第 8 章一期范围与后续扩展；
5. 添加到支撑文档的交叉引用。

验收标准：

- 三层分工中第三层明确承接 NoC collective；
- 三个场景只摘要，不长篇证明；
- verifier / cost model 覆盖：
  - L1 residency；
  - no full-axis materialization；
  - reduction_state legality；
  - collective compatibility；
  - slot/counter/epoch；
  - prefetch buffer safety。

### Phase 3：拆出 ddf IR 规范

动作：

1. 从原文中迁移 ddf IR 指令、类型、verifier 相关内容；
2. 形成 `docs/ddf_ir_spec.md`；
3. 主文档中只保留概述和链接；
4. 删除主文档中的重复 IR spec。

验收标准：

- ddf IR spec 可单独阅读；
- 主文档不再包含完整 IR 指令集；
- `cc.allgather / cc.broadcast / cc.multicast / cc.reduce / ddf.ring / write_notify / on_arrive` 均有位置。

### Phase 4：拆出 hardware tile IR 映射

动作：

1. 新建并填充 `docs/hardware_tile_ir_mapping.md`；
2. 明确第三层包含：
   - tile compute；
   - local DRAM load/prefetch；
   - NoC collective；
   - event wait；
3. 加入硬件 collective lowering 示例。

验收标准：

- 明确第三层通信是一等硬件能力；
- `allgather` 不默认 lowering 成 load/store；
- 说明 fallback 与硬化 collective 的区别。

### Phase 5：重构示例文档

动作：

1. 重构 `docs/wse_operator_examples_ffn_flash_ring.md`；
2. 按统一模板重写 FFN / Flash / Ring；
3. 删除重复主论证；
4. 保留必要代码，但代码只服务示例。

验收标准：

- 三个场景结构一致；
- 每个场景说明证明了哪条语言要求；
- FFN 场景体现 allgather 的二层语义与三层硬件 lowering；
- Flash 场景体现 online_softmax streaming；
- Ring 场景体现 movement、on_arrive、merge 语义档位。

### Phase 6：整理附录

动作：

1. 创建 `docs/reduction_state_appendix.md`；
2. 创建 `docs/architecture_comparison_appendix.md`；
3. 根据需要创建或初步填充 `docs/deepseek_decode_mapping.md`；
4. 创建 `docs/roadmap_and_open_issues.md`。

验收标准：

- 主文档中的长对照和长证明已移出；
- 附录与主文档互相引用；
- 读者不读附录也能理解主文档。

### Phase 7：全局降重和术语统一

动作：

1. 搜索重复段落；
2. 统一术语：
   - `local DRAM`；
   - `L1`；
   - `NoC`；
   - `movement`；
   - `reduction_state`；
   - `placement`；
   - `event-driven pipeline`；
   - `elastic prefetch`；
   - `hardware collective`；
3. 统一 allgather / broadcast / multicast / reduce 的大小写和命名；
4. 检查交叉引用。

验收标准：

- 同一概念不在多个文件中重复长篇定义；
- 主文档引用支撑文档；
- 支撑文档不反过来抢主文档职责；
- 没有“本文与某某文档分工”的重复说明。

---

## 20. Codex 每阶段输出要求

每个 phase 完成后，Codex 应输出：

```text
1. 本阶段修改了哪些文件
2. 每个文件的主要变化
3. 删除 / 移动了哪些内容
4. 新增了哪些章节
5. 是否有不确定的技术判断
6. 下一阶段建议
```

并提供 diff。

---

## 21. 禁止事项

Codex 执行时不要做以下事情：

1. 不要把所有文档合并成一个超长文档；
2. 不要保持当前两个大文档原状，只做轻微润色；
3. 不要在主文档中保留完整代码样例；
4. 不要在主文档中保留完整 ddf IR spec；
5. 不要把 Groq / Cerebras / Voxel 长对照放在主文档前半部分；
6. 不要把第三层写成“只做单核 tile compute”；
7. 不要把 `allgather` 默认写成 load/store 或 send/recv 拼装；
8. 不要忽略 hardware broadcast / multicast / allgather / reduce 指令；
9. 不要把 `map + reduction_state` 写成唯一核心公式；
10. 不要引入未经原文支持的新硬件事实；
11. 不要一次性提交不可审查的巨大 patch。

---

## 22. 最终验收标准

重构完成后，应满足以下标准。

### 22.1 主文档验收

读者只读 `docs/wse_operator_language_requirements.md`，应能回答：

1. WSE 和 GPU/NPU/Groq 的关键区别是什么？
2. 为什么没有 global memory workspace 会改变算子语言？
3. 为什么 placement 是一等概念？
4. 为什么 movement 是一等概念？
5. 为什么 `allgather` 是二层语义一等、三层硬件一等？
6. 为什么 `reduction_state` 需要结合律 / 交换律声明？
7. 为什么 `on_arrive / notify` 是必要的？
8. 为什么 DRAM 波动导致 cycle-exact 编译不可行？
9. 为什么需要 elastic prefetch / multibuffer？
10. FFN / Flash / Ring 分别证明了哪些语言要求？

### 22.2 支撑文档验收

- `ddf_ir_spec.md`：能作为第二层 IR 规范；
- `hardware_tile_ir_mapping.md`：能说明第三层硬件 lowering；
- `wse_operator_examples_ffn_flash_ring.md`：能用三个场景证明抽象够用；
- `reduction_state_appendix.md`：能形式化解释 online reduction monoid；
- `architecture_comparison_appendix.md`：能承接长对照，不干扰主线。

### 22.3 风格验收

- 不冗余；
- 不反复解释同一概念；
- 主次清楚；
- 结论先行；
- 证明后置；
- 示例统一模板；
- 主文档不被代码和 spec 淹没；
- 支撑文档之间互相映射，但不互相抢角色。

---

## 23. 推荐给 Codex 的启动指令

可以将以下指令直接发给 Codex：

```text
请阅读以下文件：
- goal.txt
- wse_local_memory_programming_model.md
- ffn-flash-ring-opus-code.md
- wse_reduction_state_dataflow.md
- wse_document_revision_suggestions.md
- wse_codex_refactor_execution_plan.md

请严格按照 `wse_codex_refactor_execution_plan.md` 执行文档重构。

重要要求：
1. 不要一次性大改所有文件；
2. 先执行 Phase 0，建立 docs 目录和目标文件骨架；
3. 然后执行 Phase 1，只重构主文档前四章；
4. 每个 phase 完成后输出修改说明和 diff，等待确认；
5. 不要新增未经原文或计划文件支持的新技术判断；
6. 主文档必须把“核间通信双重一等性”和“四个真实挑战”作为核心章节；
7. 第三层 hardware / tile IR 必须承认 NoC broadcast / multicast / allgather / reduce 等硬化 collective 是一等硬件能力；
8. allgather 不应默认被写成普通 load/store 组合；
9. 保留有价值内容，但通过拆分、压缩、引用来降低冗余。
```

---

## 24. 最终建议

本次重构不建议走“保持当前两个文档”的路线，也不建议走“全部合并成一个文档”的路线。

推荐路线是：

> **一个主文档负责清晰回答问题，若干支撑文档负责规范、示例、形式化和对照。**

这样既能保证主线清楚、不冗余，又能保留当前文档中大量有价值的证明、代码、IR 规范和架构对照材料。
