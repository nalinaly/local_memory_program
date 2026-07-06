# TileLoom 与 WSE 设计文档全面对比说明

## 0. 结论先行

TileLoom 与 WSE 设计文档确实处在同一个大问题域：**spatial dataflow accelerator / local memory 架构下，如何让编译器显式管理数据移动、NoC、local memory 和算子执行。**

但二者的切入层级不同：

```text
TileLoom 解决“tile grid 如何映射到 spatial dataflow hardware”。

WSE 解决“什么样的 distributed operator 语义可以被合法地映射”。
```

因此，二者不是简单替代关系，而更像上下游关系：

```text
WSE Alg / DDF semantic layer
  -> TileLoom-style dataflow planning
  -> WSE-specific HW lowering
```

更直接地说：

```text
TileLoom = DDF/HW planning 的工程参照；
WSE = 更高一层的算子语义与分布式 IR 设计。
```

有了 TileLoom 之后，WSE 不是不需要了，而是应该更加清楚地收敛为：

```text
semantic layer + legality layer + WSE-specific lowerability layer
```

而不是另一个通用 dataflow planner。

---

## 1. 两者的基本定位不同

### 1.1 TileLoom 的定位

TileLoom 是一个 **MLIR-based end-to-end framework**，目标是把 Triton / Helion 这类 tile-based kernel 编译到 spatial dataflow accelerator 上。

它的典型 pipeline 是：

```text
tile-level kernel
  -> dataflow-agnostic MLIR
  -> dataflow planning
  -> dataflow-aware MLIR
  -> hardware backend
```

TileLoom 的基本问题是：

```text
给定一个 tile kernel / tile grid，
如何把 tile instances 映射到 core array 和 time waves，
如何规划 load / broadcast / buffer / NoC movement，
如何选择性能最好的 mapping。
```

因此，它面向的是：

```text
已有 tile program 之后，如何做 dataflow planning？
```

### 1.2 WSE docs 的定位

WSE 设计文档不是从已有 tile kernel 出发，而是从 **算子语言设计** 出发。它要回答的是：

```text
在 WSE local memory + NoC + event/notify 架构下，
算子编程语言需要新增哪些一等表达能力？
```

WSE docs 的主线是：

```text
local DRAM 每核私有
  -> 无 shared global workspace 兜底
  -> owner / placement 必须显式
  -> partial / state merge 必须显式
  -> movement / NoC collective 必须显式
  -> event-driven pipeline / prefetch / verifier / cost model 必须进入编译栈
```

因此，WSE 的基本问题是：

```text
一个新的 distributed operator，
在进入 tile/dataflow planning 之前，
应该如何表达 placement、partial、reduction_state、movement、finalize 和 legality？
```

这就是两者最根本的层级差异。

---

## 2. 最重要的差异总表

| 维度 | TileLoom | WSE docs |
|---|---|---|
| 目标 | 自动 dataflow planning | 设计 WSE 算子语言与 IR |
| 输入 | Triton / Helion tile kernel + launch grid | Alg 语义：placement、stream axis、reduction_state、semantic tier |
| 核心对象 | tile instances、spatiotemporal mapping、reuse、memory ops | owner、placement、partial、movement、reduction_state、event pipeline |
| IR 分层 | dataflow-agnostic MLIR -> dataflow-aware MLIR -> backend | Spec -> Alg -> DDF -> HW |
| 关键编译问题 | 如何把 tile grid 映射到 core/time，并规划 broadcast/load/hoist | 如何从算子语义合法地产生跨核 movement、merge、collective、fallback |
| reduction 处理 | 作为 tile computation / kernel 内部逻辑存在 | `reduction_state` 是 Alg 层一等语义对象 |
| memory 假设 | 有 global memory / DRAM load baseline，可用 broadcast 减少流量 | per-core local DRAM 私有，不能作为跨核共享 workspace |
| NoC 表达 | broadcast / resource annotation / network model | `cc.*`、`write_notify`、slot/counter/epoch、CollectiveDescriptor、MovementPlan |
| 硬件描述 | `df` dialect：core / interconnect / memory / compute | 尚未形成完整硬件描述 dialect，但有 HW lowerability 需求 |
| 用户价值 | 让 tile kernel 自动适配 spatial accelerator | 让新 distributed operator 可以被表达、验证、lower |
| 成熟度 | 有 Tenstorrent 实验与结果 | 设计稿 / IR proposal / casebook |

这个表里最关键的是“输入”和“核心对象”的不同。

```text
TileLoom 的输入已经是 tile kernel；
WSE 的输入是更高层的 operator semantic。
```

---

## 3. 二者共同点：都认为 inter-core data movement 必须由编译器显式管理

TileLoom 和 WSE 的共同背景是：spatial dataflow accelerator 不能把跨核数据移动完全交给隐式 cache / runtime / global memory。

TileLoom 的思路是：

```text
通过 compiler-managed data movement over on-chip networks，
让 operands 在 processing elements 之间直接 forward，
减少对 high-latency / bandwidth-limited global shared memory 的依赖。
```

WSE 的思路是：

```text
传统 GPU / NPU 可以把很多跨 block / 跨 kernel 的中间状态放到 global memory / GM；
但 WSE 的 local DRAM 是每核私有；
跨核只能通过 L1、NoC collective、write_notify、event pipeline 完成。
```

所以两者都反对：

```text
跨核数据移动由硬件缓存 / runtime / global memory 隐式兜底。
```

两者都认为：

```text
placement、data movement、NoC、local buffer、memory hierarchy 需要进入编译器视野。
```

这说明 TileLoom 是对 WSE 设计主线的一个外部支撑。

---

## 4. 关键差异一：TileLoom 从 tile grid 出发，WSE 从 operator semantic 出发

TileLoom 的 pipeline 是：

```text
tile-level kernel
  -> dataflow-agnostic MLIR
  -> dataflow planning
  -> dataflow-aware MLIR
  -> hardware backend
```

TileLoom 当前支持 Triton 和 Helion 作为 kernel-development frontend；前端把 tile-level kernel 和 launch grid 规范化为 dataflow-agnostic MLIR，然后 planning 阶段再决定映射和数据移动。

WSE 的 pipeline 则更像：

```text
Spec reference
  -> Alg semantic
  -> DDF distributed dataflow
  -> HW lowering
```

WSE 的 Alg 层要先定义：

```text
placement intent
stream axis
reduction_state
semantic tier
dynamic dispatch boundary
```

然后 DDF 层才派生：

```text
owner mapping
partial
movement
collective
redistribute
event pipeline
fallback
```

所以，如果说 TileLoom 的核心问题是：

```text
已有 tile kernel，如何排布？
```

那 WSE 的核心问题是：

```text
新 distributed operator，如何表达才合法？
```

这就是为什么有 TileLoom 之后，WSE 这一层仍然有存在价值。

---

## 5. 关键差异二：WSE 的 `reduction_state` 是 TileLoom 没有显式提升的语言抽象

WSE 设计里最有价值的部分，是把：

```text
reduction_state = online reduction monoid
```

提升为 Alg 层一等对象。

它包括：

```text
state
init
update
merge
finalize
semantic tier
```

例如 attention 的 state 不是普通 sum，而是：

```text
state = (m, l, acc)
merge = max 对齐 + l/acc rescale + 合并
finalize = acc / l
```

这件事 TileLoom 不直接解决。TileLoom 可以规划 FlashAttention / FlashDecode 的 tile mapping，但它不是在语言层让用户声明一个可检查的 `@attn_online_state`。

这会导致一个重要区别：

```text
TileLoom 可以帮助“怎么排 attention tile”；
WSE 需要先定义“attention partial state 如何合法 merge”。
```

例如：

```text
cc.reduce @sum
```

和：

```text
cc.reduce @attn_online_state
```

在 DDF 层都叫 `cc.reduce`，但语义完全不同。

`@sum` 可能 lower 到硬件 `hw.noc.reduce(op=sum)`；  
`@attn_online_state` 通常不能直接 lower 到 `hw.noc.reduce(op=sum)`，而需要 programmable merge / write_notify fallback。

这是 TileLoom-style planner 不应该自己猜的东西。它需要 WSE semantic layer 先告诉它：

```text
这个 reduce 合并的到底是什么 state？
是否可结合？
是否可交换？
是否允许乱序？
是否需要 fixed tree？
finalize 是否只能在 global state 完成后执行？
```

---

## 6. 关键差异三：TileLoom 有 global memory / DRAM baseline，WSE 假设 local DRAM 私有

TileLoom 的 data reuse analysis 从一个 conservative baseline 开始：

```text
每个 core 直接从 global memory，例如 L2 cache 或 DRAM，加载自己的 tile；
如果发现 spatial reuse，就把多个 per-core load 变成少量 global load + NoC broadcast。
```

WSE 的假设不同：

```text
local DRAM 每核私有；
remote local DRAM 不可访问；
local DRAM 不能作为跨核共享 workspace；
只有 L1 处在 NoC 可写空间里。
```

这会带来非常大的语义差异。

在 GPU / TileLoom-style baseline 中，可以有：

```text
partial -> global workspace -> second combine kernel
```

而在 WSE 中不能这么假设。WSE 必须在算子内部表达：

```text
partial state 到达哪里；
谁负责 merge；
是否 on_arrive 即消费；
slot / counter / epoch 如何避免旧数据和新数据混淆；
finalize 何时执行。
```

所以，TileLoom 能优化 movement，但 WSE 必须先判断：

```text
这里是不是必须 movement？
这里是不是 partial？
这里是不是 owner-changing？
这里是不是需要 reduction_state merge？
```

这就是 WSE 层的必要性。

---

## 7. 关键差异四：TileLoom 的 mapping 是调度空间，WSE 的 placement 是类型 / owner 语义

TileLoom 的 spatiotemporal mapping 决定：

```text
logical tile grid 的哪些维度映射到 spatial dimensions；
哪些剩余维度映射为 temporal waves；
不同 loop order 如何影响 spatial reuse、temporal reuse 和 NoC traffic。
```

TileLoom 会枚举 candidate spatial-temporal mappings，不同 mapping 固定不同 loop nest structure，然后后续分析再用它推导 data placement、reuse 和 communication。

而 WSE 的 placement 不是单纯调度参数，它更像类型系统：

```text
repl
shard<axis>
partial<axis,op>
owner-preserving transform
owner-changing movement
```

TileLoom 问的是：

```text
这个 tile grid 怎么摆到 8x8 core mesh？
A tile 沿哪一维 broadcast？
B tile 是否 hoist？
loop wave order 怎么排？
```

WSE 问的是：

```text
这个 tensor 的 owner 是谁？
这个 result 是 shard 还是 partial？
partial 被 dense consumer 使用前是否已经 reduce？
这个 transpose 是否 owner-preserving？
这个 broadcast 是 tensor shape broadcast，还是 NoC broadcast？
```

所以二者一个偏 schedule / mapping，一个偏 semantic / ownership。

---

## 8. TileLoom 对“硬化 collective 地址规律反向约束 DDF”的强支撑

这是 TileLoom 对 WSE 最有价值的论据之一。

WSE 文档中有一个关键判断：

```text
NoC 核间通信指令会有地址规律性诉求，
所以反过来对 DDF 描述有约束。
```

也就是说，DDF 不能只写：

```mlir
%y = ddf.cc.allgather %x
```

还必须说明：

```text
core group
source / destination slice pattern
layout
payload size
alignment
是否有 tail
fallback policy
```

TileLoom 正好给了公开系统证据。它要求前端把所有 memory access 表达为 affine function；reuse analysis 会检查访问表达式依赖哪些 spatial / temporal induction variables，从而判断 spatial reuse 和 temporal reuse。

TileLoom 还会把 broadcast 信息作为 load instruction annotation，并根据 hardware representation 里的 network description 枚举合法 broadcast patterns；也就是说，它不是后端随便猜 broadcast，而是要求 IR 保留足够规则的访问表达式和 mapping 信息。

这和 WSE 的 Case 2.11 完全同向：

```text
TileLoom：
  从 affine access 推导 broadcast / hoist / reuse。

WSE：
  从 placement / owner mapping / consumer demand 推导 collective / redistribute / reduce。
```

底层原则是同一个：

```text
硬件 NoC 和 memory hierarchy 不是纯后端细节；
它们会反向要求 IR 保留足够规则的 access、tile、layout、owner mapping 信息。
```

所以，TileLoom 强烈支持 WSE 的判断：

```text
CollectiveDescriptor / MovementPlan 不是过度设计；
它们是 HW collective lowerability 反向要求 DDF 描述结构化的结果。
```

---

## 9. TileLoom 的 reuse analysis 是 WSE DDF planning 可以吸收的部分

TileLoom 对 reuse 的拆分很清楚：

```text
spatial reuse：
  某个 tile 被多个 core 复用；
  可用 broadcast / multicast 减少 global load。

temporal reuse：
  某个 tile 在多个 temporal loop iteration 中复用；
  可通过 hoist load、延长 buffer lifetime 实现。
```

它会枚举 load / broadcast 的合法 hoisting levels，计算 buffer footprint，并丢弃超过硬件容量的候选。

这对 WSE 很有启发。

WSE 现在已有：

```text
CollectiveDescriptor
MovementPlan
verifier
cost model
prefetch / multibuffer
```

但可以吸收 TileLoom 的：

```text
affine / symbolic access representation
spatial reuse analysis
temporal reuse / hoisting level
buffer footprint pruning
NoC resource annotation
legal broadcast pattern enumeration
```

建议在 WSE 的后续设计里，把 TileLoom-style planning 当作 DDF/HW 的一个子 pass：

```text
WSE Alg semantic
  -> DDF legality and movement requirements
  -> TileLoom-style spatial / temporal reuse planning
  -> HW collective / event / prefetch lowering
```

这样 WSE 不重复造 planner，而是把 planner 放到正确层次。

---

## 10. TileLoom 的 `df` hardware representation 对 WSE HW 层有直接启发

TileLoom 用 `df` dialect 描述硬件，包括：

```text
spatial_dim
core
interconnects
memory
mux
matrix / vector / scalar compute units
```

这个 hardware representation 会描述 core 的空间布局、interconnect、memory hierarchy、connectivity 和 compute resources；performance model 与 mapping passes 都读取这个硬件描述，而不是把架构写死在优化 pass 里。

这对 WSE 很有价值。

WSE 目前有 HW lowering requirements，但还缺一个完整硬件描述 dialect。后续可以参考 TileLoom 的 `df`，但需要加入 WSE 特有字段：

```text
local_dram is private to core
remote local_dram inaccessible
L1 is remote-writable through NoC
NoC collective legality constraints
event / counter / notify capability
slot / epoch capability
DRAM bank / row-buffer / prefetch parameters
```

TileLoom 的 `df` 可以作为模板，但 WSE 不能照搬，因为 WSE 的 local DRAM 私有性、L1 remote-write、event-driven arrival semantics 是更特殊的硬件事实。

---

## 11. TileLoom 的 performance model 与 WSE cost model 的关系

TileLoom 的 performance model 在 candidate dataflow schedule 已经确定后，估计 compute、memory、network cost，然后选择 top candidates 做后端 profiling。它还考虑 compute-memory overlap、NoC contention、不同 broadcast pattern 对 link resource 的占用。

这和 WSE cost model 的方向很接近。

但二者的输入不同：

```text
TileLoom cost model 输入：
  loop nest
  memory operations
  broadcast annotation
  buffer allocation
  hardware df description

WSE cost model 输入：
  placement
  partial / reduction_state
  MovementPlan
  CollectiveDescriptor
  prefetch / multibuffer
  NoC lowerability
  S0 / S1 / S2 overlap constraint
```

所以 WSE 可以借鉴 TileLoom 的 cost model 结构，但还要增加 WSE-specific 维度：

```text
S0 local DRAM -> L1 bandwidth
local DRAM bank / row-buffer / tensor-to-bank mapping
event-driven pipeline slack
slot / counter / epoch overhead
programmable merge vs hw.noc.reduce
partial finalize legality
```

也就是说：

```text
TileLoom cost model 是 WSE cost model 的一个工程参照；
但不是完整替代。
```

---

## 12. TileLoom 的工程成熟度高于当前 WSE docs

TileLoom 已经有：

```text
MLIR framework
Triton / Helion frontend
dataflow planning
df hardware representation
performance model
Tenstorrent backend
Wormhole / Blackhole 实验
```

WSE docs 当前还是：

```text
language design
IR proposal
casebook
architecture comparison
open issues
```

所以，TileLoom 对 WSE 的启发不是“你不需要 WSE”，而是：

```text
如果 WSE 要继续推进，
下一阶段需要从语言设计走向：
  hardware description
  planning pass
  reuse analysis
  candidate enumeration
  cost model
  backend lowering
  benchmark evaluation
```

---

## 13. 两者在不同算子上的表现差异

### 13.1 GEMM / matmul

TileLoom 对 GEMM 很适合，因为 GEMM 的 tile grid、affine access、spatial reuse、temporal reuse 都很清晰。TileLoom 能很好地分析 A / B tile 是否可以 broadcast、hoist、复用。

WSE 对 GEMM 的关注点不同。WSE 要先决定：

```text
split-k -> partial<k,sum> -> cc.reduce @sum
split-n -> shard<n> -> allgather input or shard-aware consumer
```

TileLoom 可以负责后续 mapping，但 WSE 先定义 split-k / split-n 的语义差异。

### 13.2 FlashAttention

TileLoom 可以规划 FlashAttention tile mapping，尤其是 full prefill attention 中 key/value tile reuse。

WSE 则更关注：

```text
online softmax state = (m,l,acc)
update / merge / finalize
KV shard 后 cross-core state merge
finalize 不能提前
```

所以 TileLoom 优化的是 FlashAttention 的 tile/dataflow；WSE 定义的是 FlashAttention 的 distributed semantic。

### 13.3 FlashDecode

TileLoom 认为 FlashDecode 是 FlashAttention 的特殊情况：query length = 1 后，query dimension 不再提供 spatial parallelism，主要并行来自 batch dimension 和 key/value reduction split；这使 planning space 更小，优化重点转向 key/value partition 与 cross-core gather-reduce orchestration。

这和 WSE 的 KV shard / state merge 非常接近。

但 WSE 更进一步把 state merge 显式为 `@attn_online_state.merge`，并区分：

```text
KV shard decode = ownership + local update + cross-core state merge
Ring movement = movement topology
```

TileLoom 可以作为后续 planner，但 WSE 负责把这两层语义拆开。

### 13.4 RMSNorm / LayerNorm / norm variants

TileLoom 可以规划 norm kernel 的 tile mapping，但不会替代 WSE 对 norm 的语义拆解。

WSE 认为 RMSNorm 即使 hidden 维装得下，也不应该作为 opaque op，因为它会隐藏：

```text
sum_sq state
finalize boundary
eps / scale fusion
placement 对 cross-core merge 的影响
```

这正是 WSE semantic layer 的价值。

### 13.5 Sparse selection / indexer / top-k

TileLoom 主要处理 affine access 和 tile-level planning。对于 data-dependent dispatch、top-k、indexer、sparse KV selection 这类问题，TileLoom 本身并不等价于完整解决方案。

WSE docs 已经把这类内容放在后续扩展边界中：它们不应伪装成普通 `reduction_state`，而应作为 dynamic dispatch / selection 扩展。

---

## 14. 如果只有 TileLoom，没有 WSE，会怎样？

如果只采用 TileLoom-style planner，而没有 WSE semantic layer，工程上仍然可以做：

```text
tile kernel
+ dataflow planning
+ backend lowering
```

但当遇到新 distributed operator 时，很容易走向：

```text
pattern recognizer
special-case attention kernel
special-case norm kernel
special-case scan kernel
special-case sparse decode path
```

这条路线能跑 benchmark，但不容易形成可扩展的算子语言。

因为很多信息不在 tile kernel 的普通计算里自然显式：

```text
partial 是否已经解析；
merge 是否可结合；
finalize 是否能提前；
state 是否可以乱序合并；
owner-changing transform 是否必须 movement；
top-k 是否是 dispatch 而不是 reduction。
```

WSE 的意义就是把这些东西提前结构化为：

```text
placement
partial
movement
reduction_state
semantic tier
finalize
dispatch boundary
```

让后续 planner 有合法语义输入。

---

## 15. 有了 TileLoom 后，WSE 应该如何调整自己的边界？

WSE 不应该再把自己讲成“完整 dataflow planner”，而应该明确讲成：

```text
semantic layer + legality layer + WSE-specific lowerability layer
```

WSE 应该少做或不做：

```text
通用 spatial-temporal mapping search；
通用 affine reuse analysis；
通用 hardware description 框架；
通用 performance-model ranking；
通用 backend profiling loop。
```

这些 TileLoom 已经给了很好的参考。

WSE 应该保留并强化：

```text
Alg 层：
  placement intent
  stream axis
  reduction_state
  semantic tier
  dispatch boundary

DDF 层：
  owner / shard / repl / partial
  movement / collective / redistribute
  event / slot / counter / epoch
  CollectiveDescriptor / MovementPlan
  verifier legality

HW 层：
  local DRAM 私有性
  L1 remote-writable
  NoC collective lowerability
  programmable merge / fallback
  elastic prefetch / multibuffer
```

最终推荐架构：

```text
WSE Alg semantic
  -> WSE DDF legality + movement requirements
  -> TileLoom-style spatial / temporal planning
  -> WSE-specific HW lowering
```

---

## 16. TileLoom 可以直接补强 WSE 文档的地方

### 16.1 Appendix 增加 TileLoom 对照小节

放在：

```text
wse_appendix_and_open_issues.md
2. 架构与编程模型对照
```

标题：

```text
TileLoom：tile-based kernel 到 spatial dataflow 的自动 planning
```

说明：

```text
TileLoom 是 DDF/HW planning 参照，而不是 Alg semantic 替代。
```

### 16.2 IR 文档补 TileLoom-style planning 子 pass

放在 cost model / CollectiveDescriptor / MovementPlan 附近：

```text
DDF planning 可借鉴 TileLoom-style spatial / temporal reuse analysis：
在合法 placement 和 movement 已确定后，
进一步枚举 spatial mapping、temporal waves、broadcast / hoist / buffer lifetime。
```

### 16.3 Case 2.11 引用 TileLoom 作为外部印证

Case 2.11 是：

```text
HW 地址规律如何反向约束 DDF 描述
```

可以加一句：

```text
TileLoom 的 affine access + broadcast annotation 是同类思想在 tile-grid 层面的体现；
WSE 的不同是，这些规律还必须和 owner mapping、partial/reduction_state 以及 local DRAM 私有性结合。
```

### 16.4 HW 层引入 hardware description TODO

TileLoom 的 `df` dialect 证明，硬件描述不应该散落在 cost model 和 lowering 中。WSE 后续也需要类似：

```text
wse.hw.core_grid
wse.hw.l1
wse.hw.local_dram
wse.hw.noc
wse.hw.collective_capability
wse.hw.event_capability
```

### 16.5 Roadmap 增加工程化路线

WSE 后续可以明确写：

```text
语言设计完成后，下一阶段是：
  1. hardware description dialect；
  2. DDF planning pass；
  3. TileLoom-style reuse analysis；
  4. cost model + profiling loop；
  5. backend lowering；
  6. benchmark validation。
```

---

## 17. 最终判断

TileLoom 对 WSE 是 **强参照，但不是替代品**。

TileLoom 证明了：

```text
spatial dataflow accelerator 需要 compiler-managed mapping / movement / hardware representation / cost model。
```

但 WSE 仍然要证明：

```text
在 local memory + 无共享 workspace 的 WSE 上，
新算子必须如何表达 placement、partial、movement、reduction_state 和 finalize，
才能让后续 dataflow planning 合法、可验证、可 lower。
```

所以最终关系是：

```text
TileLoom = DDF/HW planning 的工程参照；
WSE = 更高一层的算子语义与分布式 IR 设计。
```

更工程化地说：

```text
TileLoom 可以成为 WSE 后端 planning 阶段的模板；
WSE 的独特价值在 TileLoom 之前：
  定义 distributed operator 的语义对象和 legality 边界。
```

这也是为什么有了 TileLoom 后，WSE 不是不需要了，而是应该更清楚地收敛为：

```text
semantic layer + legality layer + WSE-specific lowerability layer
```

而不是另一个通用 dataflow planner。
