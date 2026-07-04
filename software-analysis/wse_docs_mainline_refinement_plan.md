# WSE 文档主线收束与术语精简执行计划

## 0. 本计划目的

本计划用于指导 Codex CLI 对当前 `software-analysis/docs` 做一轮“主线收束 + 术语统一 + 轻度压缩”修改。

本轮不是继续扩写技术内容，也不是重新拆分文档，而是把当前已经成型的主线表达得更清楚、更短、更一致：

> **WSE local memory 架构破坏了跨核 shared global memory 的隐式兜底，因此算子语言必须显式表达 owner / placement、由分布引发的 movement、由 partial/state 引发的 reduction_state，以及由硬化 NoC collective 引发的可映射性约束。**

本轮特别要避免继续使用“合同”作为核心术语。  
推荐统一改为：

```text
Alg 层：语义定义
DDF 层：数据流描述
HW 层：可映射性约束 / 硬件映射
```

---

## 1. 本轮修改范围

涉及文件：

```text
docs/README.md
docs/wse_operator_language_requirements.md
docs/wse_ir_and_hardware_mapping.md
docs/wse_operator_examples.md
docs/wse_appendix_and_open_issues.md
```

重点文件：

```text
docs/wse_operator_language_requirements.md
docs/wse_ir_and_hardware_mapping.md
```

轻度修改：

```text
docs/wse_operator_examples.md
docs/wse_appendix_and_open_issues.md
docs/README.md
```

不要改变当前“四文档 + README”的整体结构。

---

## 2. 核心术语调整

### 2.1 避免使用“合同”

全文尽量避免把核心概念称为：

```text
合同
Alg 合同
DDF 合同
HW 合同
communication contract
lowerability contract
```

除非英文上下文中确有必要使用 `contract`，否则中文统一替换为更自然的说法。

### 2.2 推荐替代表述

| 原表述 | 推荐表述 |
|---|---|
| Alg 合同 | Alg 语义定义 / 算子语义定义 |
| DDF 合同 | DDF 数据流描述 / 分布式数据流描述 |
| HW 合同 | HW 可映射性约束 / 硬件映射约束 |
| communication contract | communication description / collective descriptor |
| lowerability contract | lowerability constraints / 可映射性约束 |
| 分布式通信合同 | 分布式数据流描述 |
| 硬件 lowerability 合同 | 硬件可映射性约束 |

### 2.3 保留的英文术语

以下英文术语可以保留：

```text
CollectiveDescriptor
MovementPlan
lowering_policy
fallback_policy
collective lowerability
semantic tier
owner mapping
```

但中文解释时不要说“合同”，而说：

```text
CollectiveDescriptor：集合通信描述符
MovementPlan：跨核数据移动计划 / 重分布计划
collective lowerability：集合通信可映射性
lowering_policy：映射策略
fallback_policy：回退策略
```

---

## 3. 需要强化的最终主线

请在主文档和 README 中显式收束为以下因果链：

```text
local memory 私有化
  → 跨核数据不再有 shared global memory 隐式兜底
  → tensor owner / placement 必须显式化
  → owner 不匹配时 movement 必须显式化
  → partial / state 跨核合并需要 reduction_state 语义定义
  → DDF 层必须生成显式的 collective / redistribute / event 数据流描述
  → 硬化 NoC collective 要求地址、payload、core group、topology 具备规律
  → DDF 需要 CollectiveDescriptor / MovementPlan 支撑 verifier 与 HW lowering
```

主文档可使用一句话概括：

```text
WSE local memory 架构的关键影响是：跨核数据不再有共享 global memory 隐式兜底。因此，Alg 层必须显式定义 placement、partial 与 reduction_state 的语义；DDF 层必须把这些语义展开为可验证的分布式数据流描述；HW 层再根据 NoC collective 的地址规律、payload 规律和 core group 约束完成硬件映射或 fallback。
```

---

# Phase 1：修改 README.md

目标文件：

```text
docs/README.md
```

## 4. README 修改要求

README 中建议补充或改写一段“文档总主线”。

建议加入：

```text
这组文档的主线是：WSE local memory 架构取消了跨核 shared global memory 的隐式兜底，因此算子语言必须显式表达 owner / placement、movement、partial/state merge 和 event pipeline；同时，硬化 NoC collective 又要求 DDF 层提供可验证的地址、payload、core group 和 topology 描述，以支撑 HW 层判断可映射性并选择 fallback。
```

文档导航中建议这样描述各文件：

```text
- `wse_operator_language_requirements.md`：主文档，说明 local memory 如何推出 owner / placement / movement / reduction_state / lowerability 这些语言要求。
- `wse_ir_and_hardware_mapping.md`：IR 与硬件映射规范，说明 Alg 语义定义、DDF 数据流描述、HW 可映射性约束之间的边界。
- `wse_operator_examples.md`：示例手册，将 IR 规则实例化到 matmul、shape/layout transform、FlashAttention、KV shard 等 case。
- `wse_appendix_and_open_issues.md`：附录与开放问题，提供形式化补充、架构对照和未来待定项。
```

---

# Phase 2：修改 wse_operator_language_requirements.md

目标文件：

```text
docs/wse_operator_language_requirements.md
```

## 5. 主文档修改目标

主文档应从“功能清单”进一步收束成“因 local memory 引发的跨核通信与硬化 collective 语言需求”。

### 5.1 在结论先行中加入因果链

在 `0. 结论先行` 或文档开头附近加入：

```text
本文的主线不是“给 WSE 增加一组通信 API”，而是：local memory 使跨核数据可见性不再由 global memory 隐式兜底，迫使算子语言显式表达 owner、placement、movement、partial/state merge 和 event pipeline；同时，硬化 NoC collective 又要求这些通信具备可验证的地址规律、payload 规律和 core group 规律。因此 WSE 算子语言必须同时包含 Alg 层语义定义、DDF 层分布式数据流描述和 HW 层可映射性约束。
```

### 5.2 保留原有加法公式，但前面加因果链

原来的公式可以保留：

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

但请在前面加因果链：

```text
local memory 私有化
  → owner 显式化
  → placement / shard / replica / partial 显式化
  → owner-changing 时 movement 显式化
  → partial/state 跨核合并时 reduction_state 显式化
  → movement 进入 DDF collective / event / pipeline
  → 硬化 NoC collective 要求 CollectiveDescriptor / MovementPlan
  → verifier / cost model 判断合法性与收益
```

### 5.3 增加“三层不是通信脚本”的澄清

为了避免读者误解“WSE 算子语言 = 用户手写通信脚本”，请加入：

```text
本文不是主张让算子作者手写通信脚本。Alg 层仍应表达算法语义、placement 意图和 reduction_state 数学语义；具体 allgather、broadcast、reduce、ring、slot、counter、fallback 由 DDF 层和编译器根据 placement、consumer demand 和 HW 可映射性约束推导。通信成为一等公民，不等于通信由用户手写。
```

### 5.4 将“三类合同”改为“三类内容”

如果主文档中出现类似：

```text
Alg 合同
DDF 合同
HW lowerability 合同
```

请替换为：

```text
Alg 层：语义定义
DDF 层：数据流描述
HW 层：可映射性约束
```

建议加表：

| 层次 | 关注点 | 典型内容 |
|---|---|---|
| Alg 层 | 算子语义定义 | shape、placement intent、shard / replica / partial、reduction_state、semantic tier |
| DDF 层 | 分布式数据流描述 | cc.allgather、cc.broadcast、cc.reduce、ddf.redistribute、event、slot、counter、CollectiveDescriptor、MovementPlan |
| HW 层 | 可映射性约束与硬件映射 | NoC collective 地址规律、payload、core group、alignment、DMA/prefetch、write_notify fallback |

---

# Phase 3：修改 wse_ir_and_hardware_mapping.md

目标文件：

```text
docs/wse_ir_and_hardware_mapping.md
```

## 6. IR 文档修改目标

第二文档已经基本成型，本轮只做术语精简和局部结构优化。

### 6.1 替换“contract / 合同”表述

全局搜索：

```text
合同
contract
lowerability contract
communication contract
```

将不自然的中文“合同”替换为：

```text
语义定义
数据流描述
可映射性约束
描述符
约束
```

英文如果需要保留，可优先用：

```text
descriptor
description
constraints
requirements
```

### 6.2 第 9 章或 Collective Lowerability 部分加一句定位

在 `Collective Lowerability` 相关章节开头加入：

```text
DDF 不是一组通信 API 名称，而是把 Alg 层的分布式语义转化为可验证、可映射、可选择 fallback 的数据流描述。
```

如果已存在类似表达，请改得更精炼，不要重复。

### 6.3 CollectiveDescriptor 字段分组

当前 `CollectiveDescriptor` 字段较多，请分为两组展示，降低阅读压力。

建议：

#### 必需字段

```text
op
group
src_owner / dst_owner
src_slice_pattern / dst_slice_pattern
shard_scheme
tile_shape
payload_bytes
semantic_tier
lowering_policy
fallback_policy
```

#### lowering 扩展字段

```text
core_order
src_layout / dst_layout
src_stride / dst_stride
alignment
padding
topology
```

并加说明：

```text
必需字段用于判断 collective 的基本语义和可验证性；lowering 扩展字段用于 HW 层选择具体 NoC collective、pack/unpack、tail split 或 fallback。
```

### 6.4 MovementPlan 中文说明统一

将 `MovementPlan` 说明统一为：

```text
MovementPlan 是 owner-changing shape/layout transform 或 redistribute 的跨核数据移动计划，描述 owner mapping、per-core tile、pack/unpack、regular body、irregular tail 与 fallback 选择。
```

不要说“移动合同”。

### 6.5 保持 Alg / DDF / HW 分层口径

确保文档中使用：

```text
Alg 层：语义定义
DDF 层：数据流描述
HW 层：硬件映射 / 可映射性约束
```

不要再出现：

```text
Alg 合同
DDF 合同
HW 合同
```

---

# Phase 4：修改 wse_operator_examples.md

目标文件：

```text
docs/wse_operator_examples.md
```

## 7. examples 修改目标

第三文档已经像 casebook，本轮只轻度压缩综合示例，并同步术语。

### 7.1 基础 case 保持完整

以下基础 case 保持完整模板，不要压缩太多：

```text
Matmul split-k
Matmul split-n
partial 不能 allgather 解析
owner-preserving transpose
owner-changing transpose
owner-preserving tensor broadcast
owner-changing tensor broadcast
tensor broadcast vs NoC broadcast
sum reduce vs attn_online_state merge
on_arrive / notify
规则 allgather / 不规则 fallback
MovementPlan
regular body + irregular tail
```

这些是 IR 规则的实例化，不要为了精简删掉。

### 7.2 综合 case 轻度压缩

以下综合 case 可以压缩 10%～20%：

```text
FFN
FlashAttention
KV shard / Ring
DeepSeek decode 映射
```

压缩原则：

- 不重复完整规则；
- 只说明复用了哪些基础 case；
- 保留关键 Alg 语义定义；
- 保留关键 DDF 数据流；
- 保留关键 HW 可映射性约束；
- 保留“对应 IR 规则”。

建议在综合示例开头加一句：

```text
本节不重新定义基础规则，只展示 FFN / FlashAttention / KV shard 如何组合前文 case。
```

### 7.3 术语同步

将示例中的：

```text
contract
合同
communication contract
lowerability contract
```

替换为：

```text
语义定义
数据流描述
可映射性约束
CollectiveDescriptor
MovementPlan
```

### 7.4 避免过度压缩 FlashAttention

FlashAttention 是 `reduction_state` 的关键综合示例，不要删掉：

```text
@attn_online_state fields / init / update / merge / finalize
DDF stream
cc.reduce @attn_online_state
HW programmable merge / write_notify fallback
```

只能删重复解释，不能删结构。

---

# Phase 5：修改 wse_appendix_and_open_issues.md

目标文件：

```text
docs/wse_appendix_and_open_issues.md
```

## 8. 附录修改目标

第四文档继续“附录化”，减少与第二文档重复。

### 8.1 压缩重复 schema / verifier

如果附录中完整重复了第二文档的：

```text
reduction_state schema
@attn_online_state update 完整公式
verifier rules
CollectiveDescriptor 完整字段
MovementPlan 完整字段
```

请压缩为引用说明：

```text
完整 schema / verifier / CollectiveDescriptor 定义见 `wse_ir_and_hardware_mapping.md`。本附录只说明其形式化意义、架构对照和开放问题。
```

### 8.2 保留附录真正价值

附录应重点保留：

```text
reduction_state 为什么是 online reduction monoid
semantic tier 为什么影响 topology
finalize 为什么不能提前
user-defined merge 为什么不同于 hw.noc.reduce(op=sum)
CUDA / Ascend C / Groq / Cerebras / Voxel / WSE 架构对照
roadmap
open issues
```

### 8.3 术语同步

同样避免“合同”表述。

建议使用：

```text
形式化约束
语义定义
可映射性约束
描述符
开放问题
```

---

# Phase 6：全局一致性检查

## 9. grep 检查

请 Codex 执行：

```bash
grep -R "合同" docs/ || true
grep -R "contract" docs/ || true
grep -R "Alg 合同" docs/ || true
grep -R "DDF 合同" docs/ || true
grep -R "HW 合同" docs/ || true
grep -R "communication contract" docs/ || true
grep -R "lowerability contract" docs/ || true
```

如果仍有结果，请人工判断是否需要替换。

### 9.1 推荐保留情况

英文 `contract` 只有在确实表达“接口契约”且语境自然时才保留。  
一般情况下替换为：

```text
description
descriptor
constraints
requirements
semantics
```

### 9.2 推荐替换规则

```text
contract -> descriptor / constraints / description
合同 -> 描述 / 约束 / 语义定义
```

---

## 10. 主线检查

全文应能读出以下主线：

```text
local memory 私有化
→ owner / placement 显式化
→ movement / reduction_state 显式化
→ DDF collective / event 数据流描述
→ HW collective 可映射性约束
→ verifier / cost model / fallback
```

如果某段内容只是平铺概念，没有服务这条主线，可以考虑压缩或移动到附录。

---

## 11. 不要做的事

Codex 执行本计划时不要：

1. 不要改变四文档结构；
2. 不要新增文档；
3. 不要推翻 Spec / Alg / DDF / HW 分层；
4. 不要删除 CollectiveDescriptor / MovementPlan；
5. 不要把 DDF 写成硬件寄存器级；
6. 不要把 HW 可映射性约束上推污染 Alg 层数学语义；
7. 不要把通信一等性写成“用户手写通信脚本”；
8. 不要删除基础 case；
9. 不要把 FlashAttention 的 `@attn_online_state` 压缩到看不出 update / merge / finalize；
10. 不要把附录继续写成第二文档的重复版。

---

## 12. 验收标准

完成后应满足：

1. “合同”作为核心术语基本消失；
2. 主文档显式收束出 local memory → owner/placement → movement/reduction_state → DDF → HW lowerability 主线；
3. README 能让读者快速理解四个文档的分工；
4. 第二文档中 CollectiveDescriptor 字段分组展示；
5. 第二文档中 DDF 被描述为“数据流描述”，不是通信 API 名称列表；
6. 第三文档基础 case 保持完整；
7. 第三文档综合 case 有轻度压缩；
8. 第四文档减少与第二文档重复；
9. 全文统一使用：
   - Alg 层：语义定义；
   - DDF 层：数据流描述；
   - HW 层：可映射性约束 / 硬件映射；
10. 文档整体更短、更聚焦、更不啰嗦。

---

## 13. Codex 输出要求

修改完成后，请 Codex 输出：

```text
1. 修改了哪些文件；
2. 如何替换“合同”相关表述；
3. 主文档如何强化 local memory → 显式跨核通信主线；
4. README 如何调整；
5. CollectiveDescriptor 是否已分组；
6. examples 综合 case 压缩了哪些部分；
7. 附录删减或压缩了哪些重复内容；
8. grep 检查结果；
9. 是否仍有需要人工判断的术语；
10. 提供 diff。
```

---

## 14. 给 Codex 的简短启动指令

可以直接对 Codex 说：

```text
请根据 `wse_docs_mainline_refinement_plan.md` 对 docs 做一轮主线收束与术语精简。

核心要求：
1. 避免把核心概念称为“合同”，改用“语义定义 / 数据流描述 / 可映射性约束 / 描述符 / 计划”。
2. 主文档强化主线：local memory 私有化 → owner/placement 显式化 → movement/reduction_state 显式化 → DDF collective/event 数据流描述 → HW collective 可映射性约束 → verifier/cost model/fallback。
3. 第二文档保留 CollectiveDescriptor / MovementPlan，但中文解释改为“集合通信描述符 / 跨核数据移动计划”，并将 CollectiveDescriptor 字段分组。
4. 第三文档基础 case 保持完整，综合 case 轻度压缩。
5. 第四文档减少与第二文档重复，保留形式化意义、架构对照和 open issues。
6. 不改变四文档结构，不新增文档。

完成后输出修改说明、grep 检查结果和 diff。
```
