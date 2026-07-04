# WSE 算子编程模型文档重构建议

## 0. 总体判断

当前几份文档的方向是对的，内容也有价值，但主要问题不是“缺少结论”，而是**结论被证明过程、背景对照、代码样例和 IR 规范细节淹没了**。

`goal.txt` 的原始目标其实很聚焦：

> 探索昇腾新的 Groq-like / WSE 芯片架构，对算子编码语言提出了哪些新的要求。

这个目标的核心不是证明某个抽象本身有多优美，而是回答：

> **当芯片没有核间共享 global memory，只有每核 local DRAM、本核 L1、跨核 NoC、event/notify 机制时，算子编程语言必须新增哪些表达能力？**

现有文档已经形成了一套很有价值的答案，但目前的问题是：

1. 主文档、实现文档、规范文档、例子文档互相抢角色；
2. `map + reduction_state` 被放得太中心，但它还不足以完整覆盖 WSE 的语言诉求；
3. 核间通信、硬化 collective、on_arrive/notify、DRAM 波动、prefetch 弹性流水等真正工程难点没有被提升到主线位置；
4. 很多内容每一段都对，但整体阅读时读者很难抓住“新语言到底要解决什么问题”。

因此，下一步不应继续逐句润色，而应先进行**文档责任重排和主线重构**。

---

## 1. 建议重写后的核心结论

原来的核心结论类似于：

> 一切算子 = map + reduction_state

这个结论有启发性，但还不够完整。它更适合描述“算子语义的代数化表达”，而不是完整描述 WSE 的编程语言新诉求。

建议改成：

> **WSE 算子语言的新要求，不是多几个内置 op，而是必须把 placement、movement、online reduction_state、event-driven pipeline 和 elastic prefetch 同时变成一等概念。**
>
> 因为 WSE 没有 global memory 作为 kernel 之间的 workspace，partial、状态、KV/权重流、跨核合并、NoC collective 和同步事件都不能再隐含在运行时或全局内存里，而必须在语言 / IR 中显式表达。

更完整的公式可以写成：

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

其中：

- `placement` 决定数据如何分布、哪根轴被 shard、哪里产生 partial；
- `map` 负责本核 tile 计算，产生本地结果或 partial；
- `reduction_state` 定义 partial 能否在线、可重排、可合并；
- `movement` 在第二层表达跨核通信语义，并在第三层映射到 NoC 硬件 collective；
- `event-driven pipeline` 解决跨核流水的前同步与后并发；
- `elastic prefetch` 解决 local DRAM 波动下的弹性流水；
- `verifier / cost model` 保证合法性、死锁安全、容量安全和 overlap 可行。

---

## 2. 当前文档的主要问题

### 2.1 文档角色混淆

当前 `wse_local_memory_programming_model.md` 和 `ffn-flash-ring-opus-code.md` 都在同时承担以下角色：

1. 设计理念说明；
2. 硬件背景对照；
3. ddf IR 规范；
4. 编程模型证明；
5. FFN / Flash / Ring 示例；
6. DeepSeek V4 decode 映射；
7. Groq / Cerebras / Voxel 对照；
8. prefill 扩展；
9. 完备性证明；
10. 风险与改进讨论。

这导致两篇文档都变成“大而全”，每一段都似乎有价值，但读者不知道哪一篇才是主文档，哪一篇只是补充证明。

### 2.2 同一结论反复证明

例如以下概念在多处反复展开：

- online reduction monoid；
- `sum` 退化态 / `online_softmax` 满配态；
- `init / update / merge / finalize`；
- 容量 streaming vs 分布 reduction；
- `merge` 的结合律和交换律；
- FFN split-k 与 attention online-softmax 的统一性。

这些概念应当在主文档中**定义一次**，后续示例只引用，不应每到一个场景都重新完整论证。

### 2.3 背景对照过早、过长

Groq、Cerebras、Voxel 的对照有价值，但如果放在主文档开头展开过多，会把读者从“WSE 语言新诉求”带到“AI 芯片架构综述”。

建议主文档只保留必要对照：

- GPU / NPU：有 global memory；
- Groq：纯 SRAM、cycle-exact 静态调度更可行；
- WSE：local DRAM 带来容量红利，也带来 DRAM 波动和 prefetch 需求。

更长的 Groq / Cerebras / Voxel 对照应移入附录或独立研究备忘录。

### 2.4 证明与答案顺序倒置

现在文档很早进入“完备性命题”“三类操作数溢出 × 两根部署轴”，但读者还没有先拿到“语言到底要新增什么”。

建议顺序调整为：

1. 先给结论：WSE 语言需要哪些一等概念；
2. 再解释为什么硬件导致这些新要求；
3. 再讲三层分工；
4. 最后用 FFN / Flash / Ring 证明这套抽象够用。

---

## 3. 建议的文档拆分

建议把当前两篇大文档拆成四类文档。

| 文档 | 角色 | 应保留内容 | 应移出内容 |
|---|---|---|---|
| `wse_operator_language_requirements.md` | 主文档，回答 goal | 硬件差异、编程后果、语言新要求、三层分工、核心挑战、一期边界 | 大段代码、完整 IR spec、长篇对照 |
| `ddf_ir_spec.md` | IR 规范文档 | 类型系统、op、verifier、lowering 规则、同步语义 | 业务背景、芯片综述、DeepSeek 长篇 |
| `wse_operator_examples_ffn_flash_ring.md` | 典型场景验证 | FFN / Flash / Ring 三个场景按同一模板推导 | 重复总论、重复 spec、完整背景介绍 |
| `wse_architecture_appendix.md` | 背景与扩展附录 | Groq / Cerebras / Voxel 对照、prefill 扩展、MoE / top-k 边界 | 主结论和核心抽象不要放这里 |

`wse_reduction_state_dataflow.md` 已经标注为历史存档，这个处理是对的。它应该只保留为附录或备查，不应再作为理解主线的必要文档。

---

## 4. 主文档建议目录

建议主文档改成以下结构。

```text
# WSE Local Memory 架构下的算子语言新诉求

0. 结论先行
   0.1 WSE 不是需要更多内置 op，而是需要显式表达 placement / movement / reduction_state / event / prefetch
   0.2 一句话公式：WSE 算子语言 = placement + map + reduction_state + movement + event-driven pipeline + elastic prefetch
   0.3 本文边界：decode 优先、静态 shape 优先、暂不覆盖动态 dispatch

1. 硬件事实与编程后果
   1.1 GPU / NPU：有 global memory workspace
   1.2 Groq：纯 SRAM，cycle-exact 调度更可行
   1.3 WSE：L1 可跨核，local DRAM 私有，计算只写本核 L1
   1.4 WSE 的三条流水：S0 / S1 / S2
   1.5 没有 global memory 后，partial 不能落地等下一 kernel combine

2. 语言新要求
   2.1 memory space type：l1 / local_dram / batch_memory
   2.2 placement：shard / replicate / partial
   2.3 map：本核 tile 计算
   2.4 reduction_state：init / update / merge / finalize
   2.5 movement：stream / reduce_tree / ring / allgather / broadcast
   2.6 event-driven pipeline：write_notify / on_arrive / counter / slot / epoch
   2.7 elastic prefetch：async prefetch / multibuffer / slack window

3. 核心挑战：从语义归约到硬件通信
   3.1 结合律是通信拓扑自由度的许可证
   3.2 硬化 collective 反过来要求编译器生成规则地址
   3.3 前同步要求推出后并发模型
   3.4 DRAM 波动否定全局 cycle-exact 编译

4. 三层分工
   4.1 第一层 DSL：表达算法语义和 placement 意图
   4.2 第二层 ddf IR：表达分布、partial、movement、状态、事件依赖
   4.3 第三层 hardware / tile IR：承接 NoC 指令、DMA、tile compute
   4.4 核间通信的双重一等性：L2 是语义一等，L3 是硬件一等

5. 三个代表场景
   5.1 FFN：权重过大，split-k / split-n，sum reduction_state
   5.2 FlashAttention：中间值过大，online_softmax streaming
   5.3 Ring / KV shard：输入或 KV cache 过大，跨核 online merge / ring movement

6. Verifier 与 Cost Model
   6.1 L1 residency
   6.2 no full-axis materialization
   6.3 reduction_state legality
   6.4 slot / counter / epoch 配平
   6.5 collective compatibility
   6.6 S0 / S1 / S2 overlap 判定
   6.7 prefetch 粒度与 L1 buffer 安全

7. 一期范围与后续扩展
   7.1 decode 优先
   7.2 静态 shape 优先
   7.3 暂不覆盖 MoE top-k routing / token-level dynamic dispatch / sampling
   7.4 后续扩展：prefill、mesh-aware scheduling、动态路由

附录 A：reduction_state 形式化
附录 B：ddf IR 指令规范
附录 C：FFN / Flash / Ring 可执行样例
附录 D：Groq / Cerebras / Voxel 对照
```

---

## 5. 三层分工的修正

之前容易写成：

> 第三层只做单核 tile compute，不负责跨核语义。

这句话需要修正。更准确的说法是：

> **第三层不负责重新决定跨核通信语义，但第三层必须能够承接硬件级 NoC collective / broadcast / multicast / reduce 指令。**

因此三层分工应调整为：

| 层级 | 负责什么 | 核间通信是否一等 |
|---|---|---|
| 第一层 DSL | 用户表达算法、placement 意图、reduction_state 名称 | 不直接写底层 `send/wait/allgather`，但 placement 会间接触发 |
| 第二层 ddf IR | 表达分布、partial、collective、stream/ring/reduce_tree、事件依赖、同步语义 | **语义一等公民** |
| 第三层 hardware / tile IR | 落到每核程序、DMA、NoC 指令、硬件 collective intrinsic、tile compute | **硬件一等公民** |

关键点：

> `allgather` 的语义、合法性和拓扑选择在第二层 ddf IR 中表达；但 lowering 到第三层时，不应退化成普通 load/store 或软件模拟的点对点搬运组合，而应优先映射到硬件提供的 NoC collective / broadcast / multicast 指令或 runtime ABI hook。

错误分层是：

```text
第二层 allgather → 第三层 load/store 循环
```

正确分层是：

```text
第二层 cc.allgather 表达语义与依赖
    → cost model 选择 bulk-HW / ring / tiled multicast
    → 第三层映射到 NoC broadcast / collective DMA / runtime hook
```

第三层可以有类似这样的硬件 IR：

```mlir
hw.noc.broadcast %buf, group=%row_group
hw.noc.multicast %buf, group=%rect_group
hw.noc.allgather %src, %dst, group=%mesh_group
hw.noc.reduce %partial, op=sum, group=%tree_group
hw.noc.wait %event
```

这些不是用户在第一层手写的，也不是第二层语义本身，而是第二层 `cc.*` lowering 后选择的硬件实现。

---

## 6. 核间通信的双重一等性

建议在主文档中增加一个小节：

> **核间通信的双重一等性：第二层是语义一等，第三层是硬件一等。**

可直接写成：

```text
WSE 的核间通信不能被视为普通 load/store 的组合优化。由于硬件 NoC 提供类集合通信能力，并可能提供 broadcast / multicast / allgather / reduce 等硬化通路，编程语言必须在两个层级同时承认核间通信的一等地位。

第一，在第二层 ddf IR 中，核间通信是语义一等公民。`cc.allgather`、`cc.reduce`、`ddf.ring`、`write_notify`、`on_arrive` 等 op 用来表达 placement 解析、partial 消解、数据供给拓扑、完成计数与依赖关系。这里决定的是“需要什么通信”“通信服务于什么语义”“是否可以流式消费”“是否需要固定顺序”。

第二，在第三层 hardware / tile IR 中，核间通信是硬件一等公民。第二层的 collective 不应默认 lowering 成一串普通 load/store 或软件点对点搬运，而应优先映射到 NoC 级 broadcast / multicast / allgather / reduce 指令、collective DMA 或 runtime ABI hook。也就是说，第三层不重新决定 collective 的语义，但必须保留能够调用硬件 collective 的表达面。

因此，`allgather` 的正确分层不是：
“第二层 allgather → 第三层 load/store 循环”
而是：
“第二层 `cc.allgather` 表达语义与依赖 → cost model 选择 bulk-HW / ring / tiled multicast → 第三层映射到 NoC broadcast / collective DMA / runtime hook”。
```

这能避免把 WSE 错写成“只有软件 KPN + 点对点消息”的机器。WSE 的关键价值之一，恰恰在于 NoC 和控制总线提供了硬件级通信能力。

---

## 7. `allgather` 的三层表达建议

建议把 `allgather` 分成三层表达。

### 第一层 DSL

用户不直接写 `allgather`。用户只写权重和张量的 placement，例如：

```text
w2 按输出轴 n 切分
```

编译器根据消费者需求推导出某个激活需要被 allgather。

### 第二层 ddf IR

出现 `cc.allgather`。它表示：

- 某个 sharded 激活需要按消费者需求复制或重组；
- allgather 的 group、axis、payload、consumer、epoch、slot 生命周期被显式表达；
- 它可以是 async 的；
- 它可能被拆成 tiled allgather；
- 它可能与下游 compute 形成 send-as-produced / consume-as-arrived 流水。

示意：

```mlir
%h_repl = cc.allgather %h_shard
    group = %mesh_group
    axis = inter
    mode = async
    consumer = @down_proj
```

### 第三层 hardware / tile IR

`cc.allgather` 根据 regime lowering：

```text
decode 小 payload：
    lower 到硬件 bulk allgather / NoC broadcast / multicast

prefill 大 payload：
    lower 到 ring / tiled multicast / send-as-produced

fallback：
    lower 到 write_notify + on_arrive 的点对点数据流
```

如果硬件支持 broadcast 指令，不应退化成 P² 个软件 send/load/store。

---

## 8. WSE 编程语言的真实挑战

这部分建议作为主文档第三章。它来自当前讨论中最关键的四点。

### 8.1 结合律是通信拓扑自由度的许可证

`reduction_state` 的结合律不是普通数学注解，而是通信拓扑自由度的许可证。

只有当 `merge` 满足结合律时，编译器才有权改变：

- reduce tree；
- k-ary tree；
- ring reduce；
- mesh-aware tree；
- partial 合并颗粒；
- partial 到达顺序；
- 先到先合并策略。

如果 `merge` 还满足交换律，编译器才可以进一步允许 partial 乱序到达，并用 counter / on_arrive 取代固定 FIFO 顺序。

因此，语言不能只提供一个粗糙的 `@associative` 标记，而应区分至少三种语义档位：

| 档位 | 含义 | 编译器可做的优化 |
|---|---|---|
| strict deterministic | 固定顺序，要求 bitwise 稳定 | 不能改变合并顺序，只能固定 topology |
| associative reorderable | 允许结合律重排，但不一定允许乱序 | 可换 reduce tree，但需要保留某些顺序约束 |
| commutative unordered | 允许结合律 + 交换律，partial 可乱序到达 | 可使用 on_arrive / counter / 先到先合并 / 硬化 unordered collective |

这也意味着 verifier 不只是检查 `merge` 是否存在，而要检查：

- state 大小是否恒定；
- `merge` 是否声明可结合；
- 是否允许交换；
- 是否要求 deterministic mode；
- 当前 lowering 是否违反数值语义档位。

### 8.2 硬化 collective 反过来要求编译器生成规则地址

如果 NoC 提供 broadcast / multicast / allgather / reduce 这类硬化能力，那么硬件通常不会接受完全任意的“每核一堆不规则地址”。

硬件 collective 大概率要求：

- 源地址和目标地址按 block / tile 对齐；
- payload size 满足最小 burst 粒度；
- 源地址和目标地址具有规则 stride；
- core group 能被描述成 row / column / rectangle / tree group；
- receive slot 生命周期静态可验证；
- local tile layout 与 remote receive layout 可描述；
- bank / alignment / packing 满足约束。

因此：

> **核间通信不能主要靠用户显式写 send/recv，也不能靠第三层临时拼 load/store。它必须由编译器从 placement、layout、consumer demand 中推导出来，并尽量整理成硬件 collective 可接受的规则地址形态。**

这会影响 placement 的定义。`placement` 不能只是“张量切在哪些核上”，还要携带或推导：

```text
logical shard axis
physical core group
local tile layout
remote receive layout
collective compatibility
alignment / stride / packing requirement
```

换句话说，通信不是 IR 后端最后才生成的，而是从 placement propagation 开始就已经被塑形。

### 8.3 前同步要求推出后并发模型

核间流水不是简单的“我发你收”。要让数据到达后可以被消费，接收方必须提前准备好：

- buffer slot；
- counter；
- event；
- epoch；
- source tag；
- consumer callback；
- 是否允许乱序；
- 到达后是否立即触发计算。

这就是“前同步要求”。

但如果前同步之后，接收方仍然要等一个大 barrier，再统一开始计算，那么流水就没有意义。因此它必然推出“后并发要求”：

> **数据到达后必须能触发局部计算，而不是等全局阶段完成。**

所以第二层 ddf IR 不能只有 `send` 和 `wait`，还必须有事件驱动的数据流语义：

- `write_notify`；
- `counter`；
- `on_arrive`；
- slot lifecycle；
- epoch；
- source tag；
- backpressure；
- consume-as-arrived。

两种同步模型的定位应区分如下：

| 模型 | 适用前提 | WSE 上的地位 |
|---|---|---|
| cycle-based static schedule | 延迟高度确定，类似纯 SRAM / Groq 式路径 | 可作为 NoC 硬化 collective 内部或局部优化 |
| event-driven on_arrive / notify | DRAM、NoC、row-buffer、bank conflict 有波动 | WSE 主模型 |

WSE 可以局部使用 cycle assumption，但不能把全局编程模型建成 Groq 式 cycle-exact。

### 8.4 DRAM 波动否定全局 cycle-exact 编译

local DRAM 带来容量红利，也带来波动：

- row-buffer conflict；
- bank conflict；
- burst 粒度；
- prefetch 对齐；
- tensor-to-bank 映射；
- 多 outstanding 请求之间的干扰。

因此编译器很难保证如下形式的精确 cycle 对齐：

```text
cycle 100: tile i 到 L1
cycle 104: compute i 开始
cycle 108: NoC send i 开始
cycle 112: remote compute i 开始
```

这种精确调度在纯 SRAM / 静态数据流机器上可能成立，但在 WSE 上会被 local DRAM 波动打破。

因此，WSE 编译器更合理的目标不是“cycle 精确排程”，而是：

> **基于 async prefetch + 多缓冲 + event completion + slack window 的弹性流水。**

也就是：

- DRAM 侧做大颗粒、对齐、可预取；
- L1 侧用 double / triple buffer 吸收波动；
- NoC 侧用 notify / on_arrive 触发消费；
- 编译器只保证依赖与容量安全，不承诺每个 tile 的精确 cycle；
- cost model 用区间 / 裕量判断能否 overlap，而不是用单点 latency 做静态表。

prefetch 的目标不是让整个程序进入精确节拍，而是**提前暴露内存请求、平滑 DRAM 波动、增加 overlap slack**。

---

## 9. 建议直接加入主文档的一段正文

下面这段可以直接作为主文档中的“WSE 编程语言的真实挑战”小节。

```text
WSE 的新诉求不能简单概括为“把算子写成 map + reduction_state”。`map + reduction_state` 只是表达算子语义的核心抽象；真正困难的是，在没有 global memory workspace 的前提下，编译器必须同时处理归约代数约束、NoC 硬化 collective、跨核流水同步，以及 local DRAM 波动。

第一，`reduction_state` 的结合律不是普通数学注解，而是通信拓扑自由度的许可证。只有当 `merge` 满足结合律时，编译器才有权改变 reduce tree、ring、k-ary tree、mesh-aware tree 等合并拓扑；只有进一步满足交换律时，才可以允许 partial 乱序到达，并用 counter/on_arrive 取代固定 FIFO 顺序。因此，语言必须区分 strict deterministic、associative reorderable、commutative unordered 等语义档位，让编译器在数值确定性和通信优化之间作合法选择。

第二，硬化 NoC collective 反过来要求通信由编译器生成。硬件级 broadcast、multicast、allgather、reduce 往往要求输入/输出地址具备规则性，例如 tile 对齐、stride 规律、core group 可压缩、payload 粒度固定、slot 生命周期可静态校验。因此，核间通信不能被视为用户手写 send/recv，也不能退化成后端临时拼 load/store。编译器必须从 placement、layout、consumer demand 和 reduction_state 中推导通信，并尽量把不规则数据需求规整成硬件 collective 可接受的地址描述符。

第三，跨核流水存在“前同步”与“后并发”的耦合。接收方必须在数据到达前准备好 buffer slot、counter、epoch、source tag 和 consumer contract；但数据到达后又不能等待全局 barrier，而应通过 notify/on_arrive 立即触发局部消费。这意味着 WSE 的二层 ddf IR 不能只有 send 和 wait，还必须有事件驱动的数据流语义：write_notify、counter、on_arrive、slot 生命周期和背压规则。cycle-based schedule 可以作为硬化 collective 内部的局部优化，但不能成为全局同步模型。

第四，local DRAM 的波动否定了全局 cycle-exact 编译。WSE 的 local DRAM 带来容量红利，也带来 row-buffer、bank conflict、burst 粒度和 prefetch 对齐问题。大颗粒预取可以降低带宽损失，但它不能保证每个 tile 在精确 cycle 到达。因此，WSE 编译器的目标不是 Groq 式静态 cycle 对齐，而是基于 async prefetch、多缓冲、event completion 和 slack window 的弹性流水。编译器应保证依赖正确、L1 容量安全、slot/counter 配平和足够 overlap，而不是承诺每条 DRAM→L1、L1→NoC、NoC→remote L1 的精确周期。

因此，WSE 算子语言的新要求应表述为：placement 决定数据与计算分布，reduction_state 提供可重排归约的代数许可证，movement 在二层表达通信语义并由编译器规整成硬件 collective 可接受的地址模式，sync/event 模型保证跨核流水的前同步与后并发，而 prefetch/multibuffer 模型吸收 local DRAM 的不确定性。
```

---

## 10. 对 `ffn-flash-ring-opus-code.md` 的重构建议

建议将其改名为：

```text
wse_operator_examples_ffn_flash_ring.md
```

并严格按同一模板写每个场景：

```text
1. 放不下什么？
2. 切哪根轴？
3. 对应 placement 是什么？
4. 是否产生 partial？
5. 使用什么 reduction_state？
6. 使用什么 movement？
7. 第一层 DSL 如何表达？
8. 第二层 ddf IR 如何表达？
9. 第三层如何可能映射到硬件？
10. verifier 检查什么？
11. cost model 关注什么？
12. 该场景证明了哪条语言要求？
```

### 10.1 FFN 场景

FFN 应证明：

- 权重过大时，placement 决定 split-k 或 split-n；
- split-k 产生 partial，需要 `sum` reduction_state；
- split-n 可能需要 allgather；
- `allgather` 不应被解释成用户手写通信，而应由 placement propagation 推导；
- 如果硬件支持 broadcast / allgather，第三层应映射到硬件 collective。

### 10.2 FlashAttention 场景

Flash 应证明：

- 中间值 `S=QK^T` 放不下 L1；
- 所以沿 softmax reduction axis 做 streaming；
- `online_softmax` 是满配 reduction_state；
- 这里可以没有跨核通信，是容量 streaming 轴的纯态；
- `finalize=acc/l` 与 `merge` 的 rescale 不应混淆。

### 10.3 Ring / KV shard 场景

Ring / KV shard 应证明：

- 输入或 KV cache 过大，需要跨核切 seqlen；
- 每核先形成局部 online_softmax state；
- 跨核使用 `merge` 合并 state；
- movement 可以是 ring、reduce_tree 或硬件 collective；
- 是否允许乱序 merge 取决于 `reduction_state` 的结合律 / 交换律声明；
- on_arrive / notify 是跨核流水的核心，而不是附属实现。

---

## 11. 对 `wse_local_memory_programming_model.md` 的重构建议

这篇应成为唯一主文档，但应大幅瘦身。

### 11.1 应保留

- WSE 与 GPU / NPU / Groq 的关键差异；
- local DRAM + L1 + NoC + event/notify 的编程后果；
- S0 / S1 / S2 三流水；
- `placement + map + reduction_state + movement + event + prefetch` 总公式；
- 三层分工；
- 核间通信双重一等性；
- 四个真实挑战；
- 三个代表场景的简短摘要；
- 一期范围与边界。

### 11.2 应移出

- 完整 ddf IR 指令集；
- 过长代码样例；
- 过长 DeepSeek capstone；
- Groq / Cerebras / Voxel 长对照；
- prefill 大激活区深入展开；
- 与另一文档分工的反复说明；
- 完备性证明的长篇展开。

主文档的目标应是：

> 让读者在 20～30 分钟内明白：WSE 架构到底逼出了哪些语言新要求，以及为什么这些要求不是现有 GPU-style DSL 能自然覆盖的。

---

## 12. 更准确的最终主线

建议把全文主线收束为下面这条因果链：

```text
WSE 没有 global memory workspace
    ↓
partial / 中间状态 / combine workspace 不能跨 kernel 落地
    ↓
算子内部必须显式表达数据分布、通信、归约状态和同步事件
    ↓
placement 决定数据与计算分布
    ↓
map 产生本地结果或 partial
    ↓
reduction_state 判断 partial 是否可在线、可重排、可合并
    ↓
movement 表达跨核供数、合并、广播、环流、集合通信
    ↓
event-driven pipeline 保证数据到达后可立即消费
    ↓
elastic prefetch / multibuffer 吸收 local DRAM 波动
    ↓
verifier / cost model 保证容量安全、死锁安全、数值语义合法和 overlap 可行
```

这条主线比单独说“map + reduction_state”更完整，也更贴近 WSE 语言设计的真实挑战。

---

## 13. 最终建议摘要

可以把最终建议压缩成五句话，放在文档开头：

1. **WSE 的核心变化不是 local DRAM 多了一层这么简单，而是没有 global memory workspace 后，跨核 partial、状态合并和通信拓扑必须进入算子语言本身。**
2. **`map + reduction_state` 是语义核心，但还不够；完整语言要求应包括 placement、movement、event-driven pipeline 和 elastic prefetch。**
3. **核间通信在第二层 ddf IR 中是语义一等公民，在第三层 hardware IR 中也必须是硬件一等公民，不能退化成普通 load/store 组合。**
4. **结合律 / 交换律不是普通数学标记，而是编译器能否改变 reduce topology、乱序合并和使用硬化 collective 的许可证。**
5. **由于 local DRAM 有波动，WSE 不适合建立全局 Groq 式 cycle-exact 编程模型，而应采用 async prefetch、多缓冲、notify/on_arrive 和 slack window 组成的弹性流水模型。**

---

## 14. 建议的新文件关系

最终建议项目目录可以是：

```text
docs/
  wse_operator_language_requirements.md        # 主文档
  ddf_ir_spec.md                               # 第二层 IR 规范
  hardware_tile_ir_mapping.md                  # 第三层硬件 IR / NoC / DMA lowering
  wse_operator_examples_ffn_flash_ring.md      # 三大场景样例
  reduction_state_appendix.md                  # online reduction monoid 形式化
  architecture_comparison_appendix.md          # Groq / Cerebras / Voxel 对照
  deepseek_decode_mapping.md                   # DeepSeek V4 decode 一层映射
  roadmap_and_open_issues.md                   # prefill / MoE / dynamic dispatch 后续边界
```

其中当前文件可以这样迁移：

```text
goal.txt
  → 保留为项目目标说明，或并入主文档第 0 章

wse_local_memory_programming_model.md
  → 重构为 wse_operator_language_requirements.md

ffn-flash-ring-opus-code.md
  → 重构为 wse_operator_examples_ffn_flash_ring.md
  → 其中 ddf spec 部分拆入 ddf_ir_spec.md
  → hardware collective 部分拆入 hardware_tile_ir_mapping.md

wse_reduction_state_dataflow.md
  → 改为 reduction_state_appendix.md 或 historical_archive/
```

---

## 15. 推荐的下一步动作

建议不要直接继续改原文，而是按以下顺序重构：

1. **先新建主文档目录**：按第 4 节的新目录写出空骨架；
2. **把当前文档中的核心结论搬进去**：每节只保留结论，不搬长证明；
3. **把四个真实挑战写成独立章节**：这是当前主文档最缺的部分；
4. **再整理 FFN / Flash / Ring 示例文档**：严格按统一模板重写；
5. **最后再回头拆 ddf IR spec**：避免主文档继续膨胀；
6. **所有长背景对照进入附录**：主文档只保留必要差异。

判断是否重构成功，可以用一个简单标准：

> 一个不了解这几份历史文档的读者，读完主文档前 30% 后，应该能清楚回答：WSE 到底逼出了哪些算子语言新能力？为什么 GPU-style DSL 或简单 tile DSL 不够？为什么 NoC collective / on_arrive / prefetch 必须进入语言和 IR？
