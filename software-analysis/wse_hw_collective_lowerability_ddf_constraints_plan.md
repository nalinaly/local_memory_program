# WSE 文档补充计划：HW collective lowerability 对 DDF 的反向约束

## 0. 本计划目的

本计划用于指导 Codex 对当前 `software-analysis/docs` 文档做一轮小范围补充，主题是：

> **HW lowering 层对硬化 NoC collective 的地址规律、payload 规律、core group 规律和 topology 的要求，会反向约束 DDF 层。DDF 层不能只表达抽象 `cc.allgather / cc.broadcast / cc.reduce / ddf.redistribute`，还必须携带足够的 layout、tiling、core group、src/dst slice pattern、payload、alignment、semantic tier 和 fallback policy，使 HW lowering 可以判断该通信是否可合法且高效地映射到硬件 collective。**

本轮修改目标：

1. 在 `wse_ir_and_hardware_mapping.md` 中新增或强化 “HW collective lowerability 对 DDF 的反向约束”；
2. 明确 DDF 层需要一个结构化的 `CollectiveDescriptor` / `MovementPlan`；
3. 明确 DDF verifier 需要检查 collective lowerability；
4. 明确硬化 collective 的约束分为：
   - legality constraints：不满足则不能 lowering；
   - profitability constraints：不满足则可 fallback；
5. 明确 DDF 可以根据 HW 约束做 tiling normalization、padding、regular body + irregular tail split、pack/unpack、fallback；
6. 在 `wse_operator_examples.md` 中加入少量示例，说明同一个抽象 collective 在不同地址规律下如何选择硬化 collective 或 fallback；
7. 在主文档和附录中做简短联动，不要大幅扩写。

本轮不是重构整体文档，不改变当前“四文档 + README”结构。

---

## 1. 当前文档已有基础

当前文档已经建立了以下主线：

- Spec 层：数学规格，只做 reference semantics；
- Alg 层：算子算法语义层，定义 shape、placement intent、`reduction_state` 数学合同；
- DDF 层：distributed dataflow IR，表达 local stream、movement、collective、redistribute、event；
- HW 层：hardware / tile IR，lowering 到 local tile compute、DMA、NoC collective、notify 等硬件动作；
- NoC collective 是 DDF 层语义一等公民，也是 HW 层硬件一等能力；
- shape/layout transform 要区分 owner-preserving 与 owner-changing；
- `reduction_state` 的数学合同在 Alg 层，DDF 负责分布式实例化，HW 负责硬件 lowering。

本轮补充建立在这些内容之上，不要推翻已有分层。

---

## 2. 本轮要补充的核心观点

请在文档中明确表达：

```text
DDF 层不是只写 `cc.allgather / cc.broadcast / cc.reduce / ddf.redistribute` 这些抽象通信名字。
为了能 lowering 到硬化 NoC collective，DDF 必须携带或可推导出通信的结构化描述：

- participating core group；
- core order；
- source owner mapping；
- destination owner mapping；
- per-core source slice pattern；
- per-core destination slice pattern；
- tile shape；
- shard scheme；
- src/dst layout；
- src/dst stride；
- payload bytes；
- alignment；
- padding / tail；
- semantic tier；
- topology；
- lowering policy；
- fallback policy。

HW lowering 层对地址规律、payload 规律、core group 规律和 topology 的要求，会反向约束 DDF 的 placement、tiling、layout 和 movement plan。
```

一句话总结：

```text
HW collective 的地址规律要求，会把 DDF 从“抽象通信 IR”提升为“带 layout / tiling / address-pattern 合同的 distributed dataflow IR”。
```

---

## 3. 需要修改的文件

建议修改以下文件：

```text
docs/wse_ir_and_hardware_mapping.md
docs/wse_operator_examples.md
docs/wse_operator_language_requirements.md
docs/wse_appendix_and_open_issues.md
```

修改重点：

- `wse_ir_and_hardware_mapping.md`：主修改位置，加入完整规则；
- `wse_operator_examples.md`：加入 2~3 个小示例；
- `wse_operator_language_requirements.md`：只加简短主线说明；
- `wse_appendix_and_open_issues.md`：只加 CUDA / Ascend C 对照补充或 open issue，不要重复正文。

---

# Phase 1：修改 wse_ir_and_hardware_mapping.md

目标文件：

```text
docs/wse_ir_and_hardware_mapping.md
```

## 4. 新增章节：HW collective lowerability 对 DDF 的反向约束

建议在以下位置附近新增：

- DDF movement / collective 章节之后；
- verifier 规则之前；
- HW lowering 章节之前。

建议标题：

```text
## HW collective lowerability 对 DDF 的反向约束
```

或：

```text
## Collective Lowerability Contract
```

### 4.1 建议正文

加入如下内容：

```text
DDF 层的 `cc.allgather / cc.broadcast / cc.multicast / cc.reduce / cc.alltoall / cc.permute / ddf.redistribute` 不能只表达抽象通信语义，还必须携带或可推导出足够的 layout、tiling、core group、src/dst slice pattern、payload、alignment、semantic tier 和 topology 信息，使 HW lowering 能判断该通信是否可映射到硬化 NoC collective。

HW 层不是被动接受 DDF op。硬化 collective 对规则地址、规则 payload、规则 core group 和固定 topology 的要求，会反向约束 DDF 层的 placement、tiling、layout 和 movement plan。DDF verifier 必须在进入 HW lowering 前检查这些 lowerability 条件；若不满足，应选择 pack/unpack、regular body + irregular tail split、write_notify fallback，或要求上层改变 placement/layout。
```

---

## 5. 新增概念：CollectiveDescriptor / MovementPlan

请在 `wse_ir_and_hardware_mapping.md` 中引入一个 DDF 到 HW 的结构化合同。

建议名称：

```text
CollectiveDescriptor
```

或：

```text
MovementPlan
```

可以二者并存：

- `CollectiveDescriptor`：描述一个 `cc.*` collective 的 lowerability；
- `MovementPlan`：描述 owner-changing transform / redistribute 的完整 movement plan。

### 5.1 CollectiveDescriptor 建议字段

请加入如下 schema / 表格：

```text
CollectiveDescriptor {
  op: allgather | broadcast | multicast | reduce | alltoall | permute
  group: CoreGroup
  core_order: CoreOrder
  src_owner: OwnerMapping
  dst_owner: OwnerMapping
  src_slice_pattern: PerCoreSlicePattern
  dst_slice_pattern: PerCoreSlicePattern
  shard_scheme: block | cyclic | blocked_cyclic | irregular
  tile_shape: Shape
  src_layout: Layout
  dst_layout: Layout
  src_stride: Stride
  dst_stride: Stride
  payload_bytes: integer or symbolic
  alignment: bytes
  padding: none | padded | tail_split
  semantic_tier: strict_ordered | pairwise_tree | associative_reorderable | commutative_unordered
  topology: tree | ring | row | column | mesh | two_level | implementation_chosen
  lowering_policy: require_hw_collective | prefer_hw_collective | allow_fallback | force_notify
  fallback_policy: pack_unpack | regular_body_tail | write_notify | scalar_tiles | reject
}
```

说明：

```text
DDF 不需要暴露具体 NoC 指令 encoding、DMA channel 或寄存器细节；但必须提供 HW collective lowering 所需的结构化通信描述。该 descriptor 是 DDF 到 HW lowering 的合同。
```

### 5.2 MovementPlan 建议字段

对于 owner-changing transform，例如 transpose/broadcast/redistribute，建议引入：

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

说明：

```text
owner-changing shape/layout transform 不能只保留为一个抽象 `ddf.redistribute`。DDF 必须形成可验证的 MovementPlan，使 HW lowering 能判断它能否映射到 alltoall / permute / multicast / broadcast，或者必须 pack/unpack / fallback。
```

---

## 6. placement / shard scheme 的细化约束

当前文档可能只写：

```text
shard(axis=0)
```

本轮建议补充：

```text
DDF placement 需要能区分 shard scheme，因为同样是 `shard(axis=0)`，对 HW collective lowerability 的影响不同。
```

建议加入表格：

| placement scheme | 含义 | HW collective lowerability |
|---|---|---|
| `shard(axis, scheme=block)` | 每 core 持有连续 block | 最适合硬化 collective |
| `shard(axis, scheme=cyclic)` | 轮转分配 | 可能需要 gather/pack 或特定 stride 支持 |
| `shard(axis, scheme=blocked_cyclic)` | block + cyclic | 取决于 tile/block 规律 |
| `shard(axis, scheme=irregular)` | 不规则 owner mapping | 通常需要 pack/unpack 或 fallback |
| `partial(axis, op, scheme=block)` | 规则 partial | 适合固定 tree / reduce |
| `partial(axis, op, scheme=irregular)` | 不规则 partial | 需要显式 merge plan |

并加说明：

```text
Alg 层可以只表达 `shard / replica / partial` 的意图；DDF 层必须在 lowering 前细化成具体 shard scheme、tile shape 和 owner mapping。
```

---

## 7. collective lowerability 规则

请在 verifier 章节中新增规则组：

```text
Collective Lowerability Rules
```

### 7.1 Rule 1：Descriptor Completeness

每个 `cc.*` op 必须能生成完整的 `CollectiveDescriptor`。

```text
如果无法确定 group、src/dst owner mapping、src/dst slice pattern、payload、alignment 或 semantic tier，则不能进入 HW collective lowering。
```

### 7.2 Rule 2：Regular Address Requirement

如果 `lowering_policy = require_hw_collective`，则必须满足：

```text
- regular core group；
- uniform or hardware-supported payload；
- aligned src/dst addresses；
- regular src/dst stride；
- supported src/dst layout；
- supported topology；
- compatible semantic tier。
```

不满足则 verifier error。

如果 `lowering_policy = prefer_hw_collective`，不满足则允许 fallback。

### 7.3 Rule 3：Fallback Must Be Explicit

当地址模式不满足硬化 collective 要求时，DDF 不能继续假装它仍是同一个无约束 collective。

必须显式选择：

```text
- pack + collective + unpack；
- regular body + irregular tail；
- write_notify fallback；
- scalar/tile-wise irregular send；
- reject / require layout change。
```

### 7.4 Rule 4：Regular Body + Tail Split

如果大部分区域规则，尾部不规则，DDF 应支持拆分：

```text
regular body -> hw.noc.collective
tail -> fallback
```

说明：

```text
shape 不能整除不应该导致整个 collective 失去硬化机会。
```

### 7.5 Rule 5：Semantic Tier 与 Topology 匹配

如果 semantic tier 是：

```text
strict_ordered
```

则不能使用 unordered on_arrive merge 或任意乱序 topology。

如果是：

```text
pairwise_tree
```

则必须使用固定 deterministic tree。

如果是：

```text
associative_reorderable
```

可选择不同 tree / k-ary tree，但仍需满足 deterministic 或指定约束。

如果是：

```text
commutative_unordered
```

才允许更自由的乱序到达和 unordered merge。

### 7.6 Rule 6：Owner-changing Transform Must Produce MovementPlan

对于 owner-changing `transpose / broadcast / reshape / layout_cast / redistribute`：

```text
必须产生 MovementPlan。
```

如果无法形成合法 MovementPlan，则：

```text
- 插入 pack/unpack；
- 改变 tiling；
- 选择 fallback；
- 或 verifier 拒绝。
```

---

## 8. lowering_policy / fallback_policy

请在 DDF movement op 中加入或说明 lowering policy。

建议枚举：

```text
lowering_policy:
  require_hw_collective
  prefer_hw_collective
  allow_fallback
  force_notify
```

含义：

| policy | 含义 |
|---|---|
| `require_hw_collective` | 必须 lowering 到硬化 collective，不满足则报错 |
| `prefer_hw_collective` | 优先硬化 collective，不满足则 fallback |
| `allow_fallback` | 可直接选择 fallback |
| `force_notify` | 强制使用 write_notify / event-driven fallback |

建议 fallback policy：

```text
fallback_policy:
  pack_unpack
  regular_body_tail
  write_notify
  scalar_tiles
  reject
```

加入说明：

```text
DDF 层表达 lowering intent，但不表达具体硬件指令 encoding。HW lowering 根据 descriptor 和 policy 选择具体实现。
```

---

## 9. legality constraints vs profitability constraints

请区分两类约束：

### 9.1 Legality constraints

不满足就不能使用某硬件 collective，例如：

```text
- 硬件要求 group 是规则 row/column group；
- payload 必须统一；
- src/dst alignment 必须满足；
- topology 不允许该 semantic tier；
- user-defined merge 不能用 scalar sum reduce 指令。
```

### 9.2 Profitability constraints

不满足不一定非法，但可能不值得使用硬化 collective，例如：

```text
- payload 太小；
- pack/unpack 成本超过收益；
- tail 太大；
- ring latency 大于 tree；
- buffer pressure 太高；
- fallback 更简单。
```

建议加一句：

```text
DDF verifier 负责 legality；cost model 负责 profitability。二者都依赖 CollectiveDescriptor。
```

---

## 10. HW 约束对 DDF tiling 的反向影响

请加入说明：

```text
HW collective lowerability 可能要求 DDF 调整 tiling，而不是被动接受 Alg 层给出的抽象 shard。
```

具体包括：

```text
- tile normalization；
- padding；
- peeling；
- split regular body + irregular tail；
- change tile_shape；
- change shard granularity；
- choose row-wise / column-wise / two-level topology；
- insert pack/unpack buffer；
- change consumer to shard-aware。
```

示例说明：

```text
如果 Alg 层只表达 `X shard(axis=0)`，DDF 可能选择 `shard(axis=0, scheme=block, tile=128 rows)`，将不整除尾部拆成 tail fallback，以满足 HW collective 对 uniform payload 和 alignment 的要求。
```

---

## 11. 与 CUDA / Ascend C 的差异说明

请在本章节或附录中加入以下对照：

```text
在 CUDA / Ascend C 中，地址不规则通常首先表现为访存效率问题：kernel 可以从 GM/global memory 做 irregular read，再把规则或不规则结果写回 GM；后续 kernel 再从 GM 读取新的 layout。

在 WSE 中，local DRAM 是每核私有的，不构成跨核共享 workspace。远端 core 不能直接随机读取本 core 的 local DRAM。跨核 movement 主要依赖 NoC collective、multicast、allgather、alltoall 或 write_notify。因此，地址不规则不仅是性能问题，还可能成为 collective lowerability 问题。

这也是 DDF 层必须显式携带 layout / tiling / address-pattern 合同的原因。
```

---

# Phase 2：修改 wse_operator_examples.md

目标文件：

```text
docs/wse_operator_examples.md
```

## 12. 新增示例主题

请在基础 IR 规则示例中新增或补充以下 case：

```text
Case：规则 allgather 可 lowering 到硬化 collective
Case：不规则 shard 需要 pack/unpack 或 fallback
Case：owner-changing transpose 的 MovementPlan
Case：regular body + irregular tail split
```

不需要写成长篇，每个 case 只要说明 Alg / DDF / HW 的关键差异即可。

---

## 13. Case：规则 allgather 可 lowering 到硬化 collective

建议内容：

```text
Alg 层：
X: [M, N], placement intent = shard(axis=0)

DDF 层细化：
X: shard(axis=0, scheme=block, tile_shape=[128,N])
group = row_group
payload_bytes per core = uniform
src/dst alignment = 128B
dst layout = concat by core_order

DDF IR：
%y = cc.allgather %x {
  descriptor = {
    group = @row_group,
    shard_scheme = block,
    tile_shape = [128,N],
    payload = uniform,
    alignment = 128B,
    lowering_policy = prefer_hw_collective
  }
}

Verifier：
CollectiveDescriptor complete；
地址规律满足 hw.noc.allgather 要求。

HW lowering：
cc.allgather -> hw.noc.allgather
```

对应 IR 规则：

```text
CollectiveDescriptor
Descriptor Completeness
Regular Address Requirement
HW collective lowering
```

---

## 14. Case：不规则 shard 需要 pack/unpack 或 fallback

建议内容：

```text
Alg 层：
X: [M, N], placement intent = shard(axis=0)

DDF 层发现：
每个 core 的 M slice 大小不同，或 src stride 不规则。

DDF 选择：
方案 A：pack irregular slices into regular buffer -> hw.noc.allgather -> unpack
方案 B：regular body -> hw.noc.allgather, tail -> write_notify
方案 C：如果 policy=require_hw_collective，则 verifier error
```

必须说明：

```text
同样是 `cc.allgather` 语义，不同 address pattern 会导致不同 lowering。DDF 必须显式表达这个差异，不能只保留一个抽象 allgather 名称。
```

---

## 15. Case：owner-changing transpose 的 MovementPlan

建议内容：

```text
Alg 层：
Y = transpose(X)

X: [M,N], shard(axis=0)
Y: [N,M], shard(axis=0)
```

说明：

```text
这是 owner-changing transform。
```

DDF 层：

```text
1. local_transpose 得到 [N, M_local]，placement 变为 shard(axis=1)
2. 生成 MovementPlan，将 shard(axis=1) redistribute 为 shard(axis=0)
3. 检查 per src/dst tile 是否规则
4. 若规则，选择 cc.alltoall / cc.permute
5. 若不规则，选择 pack/unpack 或 fallback
```

对应 IR 规则：

```text
owner-changing transform
MovementPlan
Collective lowerability
alltoall / permute lowering
```

---

## 16. Case：regular body + irregular tail split

建议内容：

```text
M = 1000, cores = 8
每 core 理想 block = 125 rows，但硬件 collective 更适合 128-row tile 或统一 payload。
```

DDF 可选择：

```text
regular body:
  896 rows = 7 * 128 或按具体策略切分
  use hw.noc.collective

tail:
  remaining rows
  use write_notify fallback or scalar/tile-wise send
```

不必纠结具体数字是否最优，重点说明：

```text
DDF 可以为了 HW collective lowerability 拆分 regular body 与 tail，而不是让尾部不规则破坏整个 collective。
```

---

## 17. 对已有示例的联动修改

### 17.1 owner-changing broadcast 示例

在已有 owner-changing broadcast 示例中补充：

```text
如果 broadcast 后需要 replica，DDF 首先尝试形成规则 allgather / multicast descriptor。若源 shard 是 block 且 payload uniform，可 lowering 到硬化 collective；若 shard irregular，则需要 pack/unpack、regular body + tail split 或 write_notify fallback。
```

### 17.2 FFN split-n 示例

在 split-n 可能触发 input allgather 的地方补充：

```text
该 allgather 是否可硬化，取决于输入 activation shard 的 scheme、tile_shape、alignment 和 destination layout。DDF 需要生成 CollectiveDescriptor，而不是只保留抽象 allgather。
```

### 17.3 KV shard / Ring 示例

补充：

```text
ring topology 不只是语义选择，也受地址与 group 规律影响。DDF 需要描述 ring order、per-hop payload、slot layout 和 fallback policy，使 HW lowering 能判断使用硬化 ring/multicast 还是 write_notify pipeline。
```

---

# Phase 3：修改 wse_operator_language_requirements.md

目标文件：

```text
docs/wse_operator_language_requirements.md
```

## 18. 主文档只做短补充

不要大幅扩写。建议在“DDF 分布式数据流层”或“硬化 collective 一等性”附近加一段：

```text
DDF 层不能只表达抽象 collective 名称。由于 HW 层的 NoC collective 往往要求规则地址、规则 payload、规则 core group 和可支持 topology，DDF 层必须携带或可推导 layout、tiling、owner mapping、src/dst slice pattern、alignment、semantic tier 和 fallback policy。换言之，DDF 是可验证、可 lowering 的 distributed dataflow 合同，而不是简单的通信 API 列表。
```

再加一句 CUDA / Ascend C 对照：

```text
在 CUDA / Ascend C 中，不规则 layout transform 常可借助 GM/global memory 中转；在 WSE 中，local DRAM 私有，跨核 movement 不能隐式退回共享 GM workspace，因此地址规律会成为 collective lowerability 的一等约束。
```

---

# Phase 4：修改 wse_appendix_and_open_issues.md

目标文件：

```text
docs/wse_appendix_and_open_issues.md
```

## 19. 附录只做轻量补充

不要重复 IR 文档正文。建议在架构对照或 open issues 中加入：

```text
### Collective lowerability 与地址规律

在 CUDA / Ascend C 中，地址不规则通常首先是访存效率问题；在 WSE 中，地址不规则还可能成为 NoC collective lowerability 问题。未来需要进一步明确各类硬化 collective 对 src/dst layout、alignment、payload、core group 和 topology 的要求，并把这些要求反馈到 DDF verifier 与 cost model。
```

Open issue 可增加：

```text
- 硬件 collective 的最小合法 descriptor 集合是什么？
- 哪些 irregular pattern 可以通过 pack/unpack 变为 regular collective？
- regular body + tail split 的 cost model 如何定义？
- `require_hw_collective / prefer_hw_collective / allow_fallback` 的默认策略如何选择？
```

---

# Phase 5：一致性检查

## 20. 术语统一

请全局统一以下术语：

```text
CollectiveDescriptor
MovementPlan
collective lowerability
lowering_policy
fallback_policy
regular body
irregular tail
pack/unpack
write_notify fallback
shard_scheme
owner mapping
src/dst slice pattern
semantic tier
```

不要把这些概念写成硬件寄存器或具体指令 encoding。

---

## 21. grep 检查建议

执行：

```bash
grep -R "CollectiveDescriptor" docs/
grep -R "MovementPlan" docs/
grep -R "lowering_policy" docs/
grep -R "fallback_policy" docs/
grep -R "regular body" docs/
grep -R "irregular tail" docs/
```

这些术语应至少出现在：

```text
wse_ir_and_hardware_mapping.md
wse_operator_examples.md
```

主文档和附录可少量出现。

---

## 22. 不要做的事

Codex 执行本计划时不要：

1. 不要改变当前四文档结构；
2. 不要把本文主题扩写成新的长文档；
3. 不要把 DDF 写成具体硬件寄存器级 IR；
4. 不要让 HW 层反向污染 Alg 层的数学语义；
5. 不要把 `CollectiveDescriptor` 写成必须完全由用户手写；
6. 不要认为所有 `cc.allgather` 都必须硬化；
7. 不要认为不规则地址一定非法；
8. 不要忽略 fallback；
9. 不要让 `require_hw_collective` 和 `prefer_hw_collective` 混淆；
10. 不要弱化 NoC collective 的一等性；
11. 不要删除 owner-preserving transform 规则；
12. 不要把 CUDA / Ascend C 对照写成长篇教程。

---

## 23. 验收标准

完成后应满足：

1. `wse_ir_and_hardware_mapping.md` 明确说明 HW collective lowerability 会反向约束 DDF；
2. DDF movement / collective op 不再只是抽象通信名字；
3. 文档中定义了 `CollectiveDescriptor` 或等价结构；
4. 文档中定义了 `MovementPlan` 或等价结构；
5. verifier 中有 collective lowerability rules；
6. 文档区分 legality constraints 和 profitability constraints；
7. 文档说明 DDF 可做 tiling normalization、padding、regular body + tail split、pack/unpack、fallback；
8. 文档说明 placement 需要区分 `block / cyclic / blocked_cyclic / irregular` shard scheme；
9. examples 中有规则 allgather 和不规则 allgather 的对比例子；
10. examples 中 owner-changing transpose 使用 MovementPlan 解释；
11. 主文档有简短联动说明；
12. 附录有轻量 CUDA / Ascend C 对照或 open issue；
13. 没有把 DDF 降成硬件寄存器级；
14. 没有把 HW 约束错误上推到 Alg 数学语义；
15. 整体口径保持：Alg 定义语义合同，DDF 形成可验证 movement/dataflow 合同，HW 做具体 lowering。

---

## 24. Codex 输出要求

修改完成后，请 Codex 输出：

```text
1. 修改了哪些文件；
2. 在 IR/硬件映射文档中如何定义 HW collective lowerability；
3. CollectiveDescriptor / MovementPlan 包含哪些字段；
4. verifier 新增了哪些 lowerability rules；
5. 如何区分 legality 和 profitability；
6. examples 新增了哪些 case；
7. 主文档和附录做了哪些联动；
8. 是否还有不确定的硬件假设；
9. 提供 diff。
```

---

## 25. 给 Codex 的简短启动指令

可以直接对 Codex 说：

```text
请根据 `wse_hw_collective_lowerability_ddf_constraints_plan.md` 修改当前 docs。

核心目标：补充“HW collective lowerability 对 DDF 的反向约束”。DDF 层的 `cc.allgather / cc.broadcast / cc.reduce / ddf.redistribute` 不能只是抽象通信名，还必须携带或可推导出 layout、tiling、core group、src/dst slice pattern、payload、alignment、semantic tier、topology、lowering_policy 和 fallback_policy，使 HW lowering 能判断是否可映射到硬化 NoC collective。

请重点修改：
1. `wse_ir_and_hardware_mapping.md`：新增 Collective Lowerability Contract、CollectiveDescriptor / MovementPlan、verifier rules、legality vs profitability、DDF tiling 反向调整；
2. `wse_operator_examples.md`：新增规则 allgather、不规则 shard fallback、owner-changing transpose MovementPlan、regular body + tail split 示例；
3. `wse_operator_language_requirements.md`：短补充 DDF 是可验证可 lowering 的 communication contract；
4. `wse_appendix_and_open_issues.md`：轻量补充 CUDA / Ascend C 对照和 open issues。

不要改变四文档结构，不要把 DDF 写成硬件寄存器级 IR，不要把 HW 约束上推污染 Alg 数学语义。完成后输出修改说明和 diff。
```
