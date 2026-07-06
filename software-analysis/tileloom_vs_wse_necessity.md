# 有了 TileLoom，为什么仍然需要 WSE 这一层设计？

## 0. 结论先行

有了 TileLoom 之后，**WSE 这一层仍然有必要**，但它的职责应该收窄和变清楚。

最准确的分工是：

```text
WSE Alg / DDF semantic layer
  -> TileLoom-style dataflow planning
  -> HW backend
```

或者更简洁地说：

```text
TileLoom 解决“tile grid 如何映射到 spatial dataflow hardware”。

WSE 解决“什么样的 distributed operator 语义可以被合法地映射”。
```

因此，二者不是替代关系，而是上下游关系：

```text
WSE 是 semantic layer / legality layer；
TileLoom 是 planning layer / mapping layer。
```

如果目标只是把已有 Triton / Helion tile kernel 自动映射到 spatial dataflow accelerator，TileLoom 已经覆盖了很大一部分需求。  
但如果目标是为 WSE local memory 架构设计一套可以表达新 distributed operator 的语言，那么仍然需要 WSE 这一层。

---

## 1. TileLoom 已经解决了什么？

TileLoom 的核心能力是：

```text
给定一个 tile-based kernel / launch grid，
自动规划 tile instances 如何映射到空间阵列，
如何复用数据，
如何通过 NoC broadcast / movement 降低 global memory traffic，
如何生成 dataflow-aware IR，
再 lower 到具体硬件后端。
```

它主要覆盖：

```text
tile-level kernel
spatial-temporal mapping
data reuse analysis
NoC broadcast / movement planning
buffer allocation / hoisting
candidate enumeration
performance model
hardware-specific backend
```

也就是说，TileLoom 非常擅长回答：

```text
已有 tile program 之后，tile grid 应该怎么排？
哪些 tile 可以 spatial reuse？
哪些 load 可以 hoist？
哪些数据可以 broadcast？
哪些 buffer lifetime 能装进 local memory？
哪种 mapping 性能最好？
```

这部分能力对 WSE 设计很有参考价值。WSE 不应该重复发明完整的 spatial-temporal mapping search、通用 reuse analysis 和硬件后端规划机制。

---

## 2. TileLoom 没有直接解决什么？

TileLoom 的输入通常是已经存在的 tile kernel 或 tile grid。  
它默认用户已经把算法写成了某种 tile-level program。

但在 WSE 里，问题还要更早一步：

```text
一个新的 distributed operator 应该如何表达？
```

在进入 tile/grid planning 之前，编译器必须先知道：

```text
哪些 tensor 是 shard？
哪些 tensor 是 replicate？
哪些结果是 partial？
partial 如何变成 dense？
跨核 merge 是 sum，还是 online softmax state merge？
finalize 什么时候做？
merge 是否允许乱序？
是否要求 fixed tree？
owner-changing transpose / broadcast 是否必须变成 movement？
```

这些问题不是 TileLoom 的主要职责，而是 WSE semantic layer 的职责。

换句话说：

```text
TileLoom 更像 planner；
WSE 这一层更像 semantic front-end + legality layer。
```

---

## 3. 最重要的差异总表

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

这个表的关键结论是：

```text
TileLoom 强在“tile kernel 之后的 planning”；
WSE 强在“tile kernel 之前的 distributed operator semantic”。
```

---

## 4. WSE 的必要性一：定义 distributed operator 的语义对象

WSE 这一层最重要的任务，是把 distributed operator 中的关键语义对象显式化：

```text
placement intent
shard / replicate / partial
owner mapping
reduction_state
semantic tier
movement topology
finalize boundary
event / slot / counter / epoch
```

这些不是普通 tile scheduler 能自然推导出来的。

例如，在 attention decode 中，多个 core 可能各自产生局部 attention state。编译器必须知道：

```text
这些 state 不是普通 tensor partial sum；
它们的 merge 需要 max 对齐、l/acc rescale；
finalize = acc / l 只能在全局 state 完成后执行。
```

如果没有 WSE 的 `reduction_state`，这类信息只能通过后端 pattern match 或 hardcode attention kernel 来处理。

这会导致系统退回到：

```text
支持一批 known kernels；
每个新变体都靠后端 special case；
用户无法自然定义新 distributed operator。
```

WSE 的目标是避免这种情况。

---

## 5. WSE 的必要性二：`reduction_state` 不是 TileLoom 可以替代的抽象

WSE 最有价值的抽象是：

```text
reduction_state = online reduction monoid
```

它把归约状态拆成：

```text
state
init
update
merge
finalize
semantic tier
```

例如 attention 的 online softmax state：

```text
state = (m, l, acc)

merge(state_a, state_b):
  m = max(m_a, m_b)
  l = l_a * exp(m_a - m) + l_b * exp(m_b - m)
  acc = acc_a * exp(m_a - m) + acc_b * exp(m_b - m)

finalize(state):
  out = acc / l
```

这个抽象回答的是：

```text
跨核 state 如何合法合并？
merge 是否可结合？
是否允许乱序到达？
能不能用 tree？
finalize 是否可以提前？
```

TileLoom 可以规划 tile movement 和 buffer reuse，但它不直接提供一个用户可声明、verifier 可检查、跨核可 merge 的 `reduction_state` 语义接口。

所以：

```text
TileLoom 更擅长“tile dataflow planning”；
WSE 更强调“归约语义如何合法地跨核化”。
```

---

## 6. WSE 的必要性三：WSE 的 memory model 更苛刻

TileLoom 这类系统通常可以从 global memory load 出发，再通过 broadcast / hoist / reuse 降低 global memory traffic。

但 WSE 的假设更特殊：

```text
local DRAM 每核私有；
local DRAM 不能作为所有 core 的共享 workspace；
只有 L1 可以通过 NoC 远端写；
partial 不能先落到 global workspace，再起一个 combine kernel。
```

这意味着，在 WSE 上：

```text
partial 不能被默认 materialize 到共享 workspace；
owner-changing layout transform 不能隐藏为普通 tensor op；
跨核 state merge 不能留给后续 kernel；
movement 必须在 DDF 层显式表达。
```

所以 WSE 必须表达：

```text
owner
placement
partial
movement
state merge
event-driven pipeline
```

TileLoom 可以优化 movement，但前提是 WSE 层已经判断出：

```text
这里必须 movement；
这里必须 reduce；
这里不能 allgather 解析 partial；
这里必须按 @attn_online_state.merge 合并；
这里 finalize 不能提前。
```

---

## 7. WSE 的必要性四：区分“合法性”和“性能规划”

TileLoom 主要回答性能规划问题：

```text
怎么映射更快？
怎么复用更多？
怎么减少 NoC traffic？
怎么 hoist load？
怎么安排 temporal waves？
```

WSE 层主要回答合法性问题：

```text
这个 operator 的 distributed semantics 是什么？
这个 partial 是否已经被解析？
这个 state merge 是否满足 semantic tier？
这个 owner-changing transform 是否已经显式 movement？
这个 finalize 是否在正确位置？
这个 DDF lowering 是否符合 WSE local memory 约束？
```

两类问题都重要，但层次不同。

可以概括为：

```text
TileLoom 解决“怎么排”；
WSE 解决“什么可以合法地排”。
```

---

## 8. TileLoom 对“硬化 collective 地址规律反向约束 DDF”的强支撑

WSE 文档中有一个关键判断：

```text
NoC 核间通信指令会有地址规律性诉求，
所以反过来要求 DDF 描述保留足够规则的地址、layout、payload、core group 信息。
```

也就是说，DDF 不能只写：

```mlir
%y = ddf.cc.allgather %x
```

它必须能说明：

```text
哪些 core 参与；
每个 core 拥有哪些 logical slice；
src / dst layout 是否规则；
payload size 是否 uniform；
是否存在 irregular tail；
是否满足 alignment；
fallback 是 pack/unpack、tail split 还是 write_notify。
```

TileLoom 正好提供了一个公开系统的对应证据。

### 8.1 TileLoom 如何体现这个思想？

TileLoom 要求前端把 memory access 表达为 affine function。  
然后 reuse analysis 检查访问表达式依赖哪些 spatial / temporal loop indices：

```text
如果某个 load 不依赖某个 spatial index，
说明沿这个 spatial 维度多个 core 访问的是同一 tile，
于是这个 tile 具有 spatial reuse，
可以用 NoC broadcast 替代每个 core 各自 global load。
```

它还会把 broadcast 信息作为 load instruction annotation，并根据 hardware representation 中的 network description 枚举 legal broadcast patterns。

也就是说，TileLoom 不是在后端随便猜一个 broadcast；它要求 IR 中有足够规则的 affine access 和 loop structure，才能证明 broadcast 合法。

### 8.2 这与 WSE Case 2.11 完全同向

WSE 的 Case 2.11 强调：

```text
DDF 不能只写 cc.allgather；
必须能说明 core group、slice pattern、layout、payload、tail、fallback。
```

TileLoom 的等价思想是：

```text
compiler 不能只知道“这里有 load”；
必须知道该 load 的 affine access 如何依赖 spatial / temporal indices；
才能判断它是否可 broadcast、何时 hoist、需要多少 buffer。
```

二者区别在于推导起点不同：

```text
TileLoom：
  从 affine accesses 推导 broadcast / hoisting / reuse。

WSE：
  从 placement / owner mapping / consumer demand 推导 collective / redistribute / reduce。
```

但底层原则一致：

```text
硬件 NoC 和 memory hierarchy 不是纯后端细节；
它们会反向要求中间 IR 保留足够规则的访问、tile、layout、mapping 信息。
```

### 8.3 对 WSE 文档的直接启发

因此，可以把 TileLoom 作为 WSE lowerability 判断的外部支撑：

```text
TileLoom 证明了：
  硬件 NoC broadcast 是否可用，取决于 IR 能否证明访问和 tile mapping 的规律性。

WSE 进一步要求：
  硬化 collective 是否可用，取决于 DDF 能否证明 owner mapping、slice pattern、layout、payload、tail 和 fallback 的合法性。
```

这加强了 WSE 中 `CollectiveDescriptor / MovementPlan / verifier / cost model` 的必要性。

---

## 9. TileLoom 的 reuse analysis 对 WSE 很有启发

TileLoom 把 reuse 拆成两个方向：

```text
spatial reuse：
  多个 core 在同一时间或同一 spatial 维度上复用同一 tile；
  可通过 NoC broadcast / multicast 实现。

temporal reuse：
  同一个 core 或同一组 core 在多个 temporal wave 中复用同一 tile；
  可通过 hoisting load / 延长 buffer lifetime 实现。
```

这对 WSE 的 DDF planning 很有启发。

WSE 目前已经有：

```text
CollectiveDescriptor
MovementPlan
verifier
cost model
prefetch / multibuffer
event pipeline
```

但可以吸收 TileLoom 的两个 planning 概念：

```text
spatial reuse annotation
temporal reuse / hoisting level
```

更具体地说，WSE 可以把 TileLoom-style reuse analysis 作为 DDF planning 的一个子 pass：

```text
1. WSE Alg 层给出 placement / reduction_state / semantic tier；
2. DDF 生成合法的 owner mapping、movement、partial 解析要求；
3. TileLoom-style planning 分析 spatial reuse / temporal reuse；
4. 枚举 broadcast / hoist / buffer lifetime 候选；
5. 再结合 WSE-specific lowerability、S0/S1/S2 cost model 和 local DRAM 私有性做选择。
```

这说明：

```text
WSE 不应该重造 TileLoom 的 planning；
WSE 应该把 TileLoom-style planning 吸收到 DDF/HW 的优化阶段。
```

---

## 10. TileLoom 的 hardware representation 对 WSE HW 层有启发

TileLoom 使用 `df` dialect 描述硬件，包括：

```text
spatial dimensions
core array
interconnect
memory hierarchy
memory connectivity
matrix / vector / scalar compute unit
```

这个思路对 WSE 的 HW 层也很有价值。

WSE 也需要类似的硬件描述，只是字段不同。至少应表达：

```text
core grid / group
L1 capacity / bandwidth
local DRAM capacity / bandwidth / bank / row-buffer
NoC topology
NoC collective capability
L1 remote-write capability
event / counter / notify capability
slot / epoch capability
compute unit throughput
```

TileLoom 的 `df` dialect 可以表达 core、L1、NoC、DRAM channel 和 compute unit，但 WSE 还需要额外强调：

```text
local DRAM is private to core；
remote local DRAM inaccessible；
L1 is remote-writable through NoC；
NoC collective has legality constraints；
event / notify can trigger on-arrive consumption。
```

所以，TileLoom 可以作为 WSE HW 描述层的工程参照，但 WSE 需要加入 local DRAM 私有性和 event-driven communication 的特殊能力。

---

## 11. TileLoom 的成熟度差异也很重要

TileLoom 已经是一个相对完整的工程系统：

```text
MLIR framework；
Triton / Helion front-end；
dataflow planning；
hardware representation；
performance model；
Tenstorrent backend；
实验评测。
```

WSE docs 目前则是：

```text
language design；
IR proposal；
casebook；
architecture comparison；
open issues。
```

这意味着：

```text
TileLoom 可以作为 WSE 后续工程化路线图；
但它不能直接替代 WSE 的 semantic design。
```

从工程化角度看，WSE 后续如果要推进，应补齐：

```text
1. hardware description dialect；
2. DDF planning pass；
3. spatial / temporal reuse analysis；
4. candidate enumeration；
5. cost model；
6. backend lowering hooks；
7. benchmark cases。
```

但这些应作为 WSE 后端 / planning 方向，而不是替代 Alg 语义层。

---

## 12. 例子一：`cc.reduce @sum` 和 `cc.reduce @attn_online_state`

如果只有 TileLoom-style planning，系统可能知道：

```text
这里有一组 tiles 需要 reduce。
```

但 WSE 层必须进一步区分：

```text
cc.reduce @sum:
  numeric tensor partial
  merge = add
  可能 lowering 到 hw.noc.reduce(op=sum)

cc.reduce @attn_online_state:
  structured state = (m, l, acc)
  merge = max 对齐 + rescale + 合并
  通常不能 lowering 到 hw.noc.reduce(op=sum)
  需要 programmable merge / write_notify fallback
```

这不是简单的 mapping 问题，而是语义问题。

---

## 13. 例子二：RMSNorm 为什么不能是 opaque op

RMSNorm 的 hidden 维通常可能装得下，所以从容量角度看，它不一定需要复杂 streaming 或跨核 movement。

但 WSE 仍然不应该把 RMSNorm 做成 opaque op。

原因是：

```text
RMSNorm = map(square) + reduction_state(sum_sq) + finalize(rsqrt / scale)
```

如果把它固化成：

```text
ddf.rmsnorm(x)
```

就会隐藏：

```text
sum_sq state
finalize 边界
eps 放置
scale 融合边界
LayerNorm / QK-norm / norm-scale fusion 等变体
placement 对 cross-core merge 的影响
```

这说明 WSE 的必要性不只是“某些轴装不下”，而是：

```text
不能让 high-level opaque op 隐藏 reduction_state 和 finalize。
```

TileLoom 可以规划 RMSNorm kernel 的 tile mapping，但它不替代 WSE 对 RMSNorm 语义边界的定义。

---

## 14. 例子三：owner-changing transpose / broadcast

TileLoom 可以根据 affine access 和 NoC 能力规划数据移动。

但 WSE 必须先判断：

```text
这个 transpose 是否 owner-preserving？
这个 broadcast 是否只是本地 expand？
还是会改变元素 owner？
```

如果 owner 不变，它可以是 local view / local transform。

如果 owner 改变，它必须进入：

```text
ddf.redistribute
cc.allgather
cc.broadcast
cc.alltoall
MovementPlan
```

这个判断是 WSE 的 owner / placement type system 的职责，不是单纯的后端规划。

---

## 15. 如果没有 WSE，会发生什么？

如果只有 TileLoom-style planner，而没有 WSE semantic layer，工程上仍然可以做，但系统很可能会变成：

```text
TileLoom-style planning
+ pattern recognizer
+ special-case attention kernel
+ special-case norm kernel
+ special-case scan kernel
+ special-case decode / prefill path
```

这条路可以跑 benchmark，但不容易形成一门可扩展的算子语言。

每出现一个新变体，比如：

```text
新的 attention state
新的 norm variant
新的 sparse KV selection
新的 scan-like state
新的 owner-changing layout transform
```

都可能需要后端 hardcode 或 pattern match。

WSE 的价值就是把这些东西提前结构化：

```text
placement
movement
reduction_state
semantic tier
finalize
dispatch boundary
```

让它们成为可声明、可验证、可 lower 的语言对象。

---

## 16. 有了 TileLoom 后，WSE 应该如何收敛？

有了 TileLoom 后，WSE 不应该再重复造一个完整 planner。

WSE 应该避免重复：

```text
完整 spatial-temporal mapping search；
通用 reuse analysis；
通用 hardware description 机制；
通用 performance model；
通用 backend lowering 框架。
```

这些可以借鉴 TileLoom。

WSE 应该保留并强化：

```text
Alg 层：
  placement intent
  reduction_state
  semantic tier
  stream axis
  dynamic dispatch 边界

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
  fallback
```

最终架构应是：

```text
WSE Alg semantic
  -> WSE DDF legality + movement requirements
  -> TileLoom-style spatial / temporal planning
  -> WSE HW lowering
```

---

## 17. WSE 应吸收 TileLoom 的哪些思想？

TileLoom 对 WSE 最有价值的不是“替代 Alg 层”，而是补强 DDF/HW planning。

建议吸收：

```text
1. affine / symbolic access representation
2. spatial reuse analysis
3. temporal reuse / hoisting-level enumeration
4. buffer footprint pruning
5. NoC resource annotation
6. legal broadcast pattern enumeration
7. hardware description dialect
8. performance-model first selection + hardware profiling second selection
```

其中与 WSE 最相关的是：

```text
affine access / symbolic owner mapping；
NoC resource annotation；
legal collective pattern enumeration；
memory-capacity pruning；
buffer lifetime + prefetch depth；
hardware description of local DRAM / L1 / NoC / event.
```

这些应进入 WSE 的 DDF/HW planning 阶段，而不是 Alg 层。

---

## 18. 是否“一定需要”WSE？

答案取决于目标。

### 如果目标只是运行已有 tile kernels

如果目标是：

```text
已有 Triton / Helion tile kernel；
只需要自动映射到 spatial dataflow accelerator；
只关心 broadcast / reuse / buffer / NoC planning；
```

那么 TileLoom 已经很强，WSE 这一层不是刚需。

### 如果目标是设计 WSE 的新算子语言

如果目标是：

```text
为 WSE local memory 架构设计一套可写新算子的语言；
支持新 distributed operator；
不依赖 global workspace；
不靠后端 hardcode attention / norm / scan 变体；
让 partial、movement、merge、finalize 都可验证；
```

那么 WSE 这一层仍然需要，而且必要性很强。

它的必要性不在于替代 TileLoom，而在于给 TileLoom 之前的东西命名、定界、验证。

---

## 19. 一句话总结

```text
TileLoom 证明了 spatial dataflow accelerator 需要 compiler-managed mapping / movement / hardware representation / cost model。

WSE 进一步要解决的是：
在 local memory + 无共享 workspace 的 WSE 上，
新算子如何表达 placement、partial、movement、reduction_state 和 finalize，
让后续 dataflow planning 有合法、可验证的语义输入。
```

所以：

```text
TileLoom = DDF/HW planning 的工程参照；
WSE = 更高一层的算子语义与分布式 IR 设计。
```

有了 TileLoom，WSE 不是不需要了，而是应该更加明确地定位为：

```text
semantic layer + legality layer
```

而不是另一个通用 dataflow planner。
