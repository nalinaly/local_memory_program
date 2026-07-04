# WSE 文档最终打磨执行计划：主线收束、去冗余、一致性修正与画图准备

## 0. 本计划目的

本计划用于指导 Codex CLI 对当前 `software-analysis/docs` 最新版文档做最后一轮“设计前打磨”。

当前文档已经基本成型，主线已经明确：

```text
WSE local memory 私有化
  -> 跨核 shared global memory 隐式兜底消失
  -> owner / placement 必须显式化
  -> owner 不匹配产生 movement
  -> partial / state 跨核合并需要 reduction_state
  -> DDF 层生成 collective / redistribute / event 数据流描述
  -> 硬化 NoC collective 对地址、payload、core group、topology 有可映射性约束
  -> verifier / cost model / fallback 共同决定 lowering
```

本轮不要继续新增大段理论，不要重构四文档结构。  
目标是：

1. 去除重复论述；
2. 修正小的不一致；
3. 让主文档更短、更像总论入口；
4. 让 IR 文档更像规范；
5. 让 examples 文档更像 casebook，而不是重复规范；
6. 让附录更像附录；
7. 为后续“设计与画图”提供清晰入口。

---

## 1. 当前版本总体判断

当前最新版整体方向正确，不建议推倒重来。

第二、第三文档已经基本成型：

```text
wse_ir_and_hardware_mapping.md
wse_operator_examples.md
```

它们已经把以下关键点表达出来：

- Spec / Alg / DDF / HW 分层；
- `reduction_state` 数学语义定义属于 Alg 层；
- DDF 层实例化 local stream、cross-core merge、movement、event；
- HW 层完成硬件映射；
- `softmax / attention` 不作为 Alg/DDF opaque op；
- owner-preserving / owner-changing shape/layout transform；
- tensor broadcast 与 NoC broadcast 的区别；
- partial 不能用 allgather 解析；
- CollectiveDescriptor / MovementPlan；
- collective 可映射性约束；
- regular body + irregular tail / pack-unpack / fallback。

现在主要问题不是内容缺失，而是：

1. 主文档有重复；
2. IR 文档中 CollectiveDescriptor 字段分组与 verifier completeness 存在小不一致；
3. examples 中 lowerability 相关 case 有局部重复；
4. 附录与主文档 / IR 文档有少量重复；
5. 文档还缺一个“画图与设计视角”的入口。

---

## 2. 本轮修改总原则

### 2.1 不再扩写

本轮不是继续丰富内容。Codex 应优先做：

```text
压缩
归并
改写
去重复
补少量设计入口
修正不一致
```

不要新增新的大章节理论。

### 2.2 保持四文档结构

保持：

```text
docs/README.md
docs/wse_operator_language_requirements.md
docs/wse_ir_and_hardware_mapping.md
docs/wse_operator_examples.md
docs/wse_appendix_and_open_issues.md
```

不要拆文档，不要新增核心文档。

### 2.3 保持术语口径

继续使用：

```text
Spec 数学规格层
Alg 算子算法语义层
DDF 分布式数据流层
HW 硬件映射层
```

继续避免使用“合同”作为核心术语。

推荐表述：

```text
Alg 层：语义定义
DDF 层：数据流描述
HW 层：可映射性约束 / 硬件映射
```

---

# Phase 1：README.md 最终定位调整

目标文件：

```text
docs/README.md
```

## 3. README 当前问题

README 已经足够简洁，但还可以做两点：

1. 删除“由原始 WSE 分析材料重构而来”这类过程性表述；
2. 加一个“推荐画图视角”，帮助后续设计与画图。

## 4. README 修改要求

### 4.1 删除过程性收尾

如果 README 末尾有类似：

```text
本目录文档由原始 WSE 分析材料重构而来...
```

请删除。  
最终文档不需要保留重构过程说明。

### 4.2 增加“推荐画图视角”

建议在阅读顺序后增加：

```text
后续设计与画图建议从三张图展开：

1. 编程栈分层图：Spec -> Alg -> DDF -> HW，说明数学规格、算法语义、分布式数据流和硬件映射的边界；
2. 数据路径与通信图：local DRAM -> L1、L1 -> remote L1 / NoC collective、event / notify 三条关键路径；
3. DDF 到 HW 的可映射性图：CollectiveDescriptor / MovementPlan -> verifier -> cost model -> HW collective / pack-unpack / write_notify fallback。
```

不要展开太长，只作为导航。

### 4.3 README 文档描述微调

将 README 对第二文档的描述改得更自然：

```text
IR 与硬件映射规范，说明 Alg 语义定义、DDF 数据流描述、HW 可映射性约束之间的边界。
```

保留即可。

---

# Phase 2：主文档 wse_operator_language_requirements.md 精简与收束

目标文件：

```text
docs/wse_operator_language_requirements.md
```

## 5. 主文档当前问题

主文档现在内容完整，但作为总论入口略长，主要重复点是：

1. `0. 结论先行`、`1. 硬件事实`、`3. 核间通信双重一等性`、`4.2 硬化 collective 要求规则地址` 都在反复解释“无 global memory -> 通信显式化”；
2. `1.2 与 CUDA / Ascend C 的差异` 和附录 `2.1-2.5` 重复较多；
3. `3. 核间通信双重一等性` 与 `5. 三层分工` 有一定重叠；
4. `6. 三个代表场景摘要` 与 examples 文档有轻度重复。

主文档目标应是：

```text
建立主线
解释为什么需要这些一等概念
给出三层职责
给出代表场景摘要
把细节引到 IR / examples / appendix
```

不是承担完整规范。

## 6. 主文档修改要求

### 6.1 保留结论因果链，但压缩后续重复解释

保留 `0. 结论先行` 中的因果链：

```text
local memory 私有化
  -> owner 显式化
  -> placement / shard / replica / partial 显式化
  -> owner-changing 时 movement 显式化
  -> partial/state 跨核合并时 reduction_state 显式化
  -> movement 进入 DDF collective / event / pipeline
  -> 硬化 NoC collective 要求 CollectiveDescriptor / MovementPlan
  -> verifier / cost model 判断合法性与收益
```

但后续章节遇到相同解释时，不再完整复述，只写：

```text
这正是结论先行中“local memory -> 显式分布式数据流”的展开。
```

或链接到对应支撑文档。

### 6.2 压缩 1.1 / 1.2 / 1.3

建议将 `1.1 与 GPU / NPU / Groq 的关键差异`、`1.2 与 CUDA / Ascend C 编程模型的关键差异`、`1.3 直接编程后果` 轻度合并或压缩。

保留：

- WSE 硬件事实列表；
- CUDA / Ascend C / WSE 的关键对照表；
- 一段总结。

删除或缩短重复段落：

- CUDA / Ascend C 的长解释可以缩短；
- 详细架构对照放到 appendix；
- 主文档只保留“为什么 WSE 不同”的必要最小表达。

建议加一句：

```text
更完整的 CUDA / Ascend C / Groq / Cerebras / Voxel 对照见附录。
```

### 6.3 压缩第 3 章和第 5 章的重叠

第 3 章“核间通信双重一等性”可以保留，但应更短：

- 第 3 章只说明原则：DDF 语义一等，HW 硬件一等；
- 不要重复第 5 章三层分工的完整职责；
- 不要重复第 9 章 IR 文档的 CollectiveDescriptor 细节。

第 5 章“三层分工”保留为主要分层表。

如果第 3 章与第 5 章有重复句子，优先删第 3 章的细节，保留第 5 章表格。

### 6.4 压缩 4.2 中 lowerability 细节

`4.2 挑战二：硬化 collective 要求规则地址` 只保留挑战本身：

```text
硬化 collective 需要规则地址、规则 core group、规则 payload，因此通信必须由编译器从 placement/layout/consumer demand 推导，而不能主要靠用户手写 send/recv。
```

不要在主文档中完整列太多字段。  
完整字段留给 `wse_ir_and_hardware_mapping.md`。

### 6.5 压缩第 6 章代表场景

第 6 章保留总表和每个场景 2~3 个关键点即可。

原则：

```text
主文档：说明这个场景证明了什么语言要求；
examples：给出具体 Case 推导和 IR。
```

如果第 6 章出现具体 DDF lowering 细节，可删掉或改成“见 examples”。

### 6.6 增加“图示口径”小节或段落

主文档可在结尾或第 5 章后加入一个很短的图示建议：

```text
后续画图时建议使用三张图：
1. Spec / Alg / DDF / HW 分层图；
2. local DRAM -> L1、L1 -> remote L1 / NoC、event/notify 的数据路径图；
3. CollectiveDescriptor / MovementPlan 经 verifier / cost model 到 HW collective / fallback 的决策图。
```

如果 README 已加入，可主文档不加，避免重复。二选一即可。

---

# Phase 3：IR 文档 wse_ir_and_hardware_mapping.md 一致性修正

目标文件：

```text
docs/wse_ir_and_hardware_mapping.md
```

## 7. IR 文档当前问题

第二文档总体质量较高，不要大改。  
但有一个需要修正的小不一致：

### 7.1 CollectiveDescriptor 字段分组与 verifier completeness 不完全一致

当前 `CollectiveDescriptor` 分为：

```text
必需字段
lowering 扩展字段
```

但 verifier rule 11 写道：

```text
每个 cc.* op 必须能生成完整 CollectiveDescriptor。若无法确定 group、core_order、src/dst owner mapping、src/dst slice pattern、payload、alignment、semantic_tier、lowering_policy 或 fallback_policy，则不能进入 HW collective lowering。
```

这里有一个轻微不一致：

- `core_order` 在 schema 中属于 lowering 扩展字段；
- `alignment` 在 schema 中属于 lowering 扩展字段；
- 但 verifier 中又把它们当成必须项。

这会让读者不清楚：到底哪些字段是所有 `cc.*` 都必须有，哪些字段是尝试 HW collective lowering 前必须 resolve。

## 8. IR 文档修改要求

### 8.1 将字段分组改为三组

建议把 `CollectiveDescriptor` 字段分为三组：

#### A. 语义必需字段

用于表达 collective 基本语义，所有 `cc.*` 都应有：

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

#### B. HW 可映射性字段

当 `lowering_policy = require_hw_collective / prefer_hw_collective`，进入 HW collective lowering 前必须 resolve：

```text
core_order
src_layout / dst_layout
src_stride / dst_stride
alignment
padding
topology
```

#### C. 可由后端补全或 cost model 选择的字段

可先是 symbolic / implementation_chosen，但在最终 HW lowering 前必须确定：

```text
topology = implementation_chosen
padding = tail_split / padded
core_order = derived_from_group
```

### 8.2 修正 verifier rule 11

将当前 rule 11 改成类似：

```text
CollectiveDescriptor completeness：每个 `cc.*` op 必须能形成语义必需字段。若该 op 进入 HW collective lowering，则必须进一步 resolve HW 可映射性字段，例如 core_order、src/dst layout、stride、alignment、padding 和 topology。若无法 resolve，则不能使用硬化 collective，必须按 lowering_policy 选择 fallback 或报错。
```

这样能同时保证：

- DDF 不退化成纯抽象通信名；
- 也不强迫所有 fallback 形式一开始就有完整硬化 collective 字段。

### 8.3 修正 Rule 12 / Rule 13 的关系

Rule 12 是 `require_hw_collective` 的硬化要求。  
Rule 13 是 fallback 显式化。

建议写清：

```text
require_hw_collective：
  HW 可映射性字段不能 resolve 或 legality 不满足 -> verifier error。

prefer_hw_collective：
  HW 可映射性字段不能 resolve 或 legality 不满足 -> 进入 fallback_policy。

allow_fallback：
  可以不尝试硬化 collective，但仍需有足够信息生成 fallback dataflow。
```

### 8.4 cost model 增加一句输入/输出边界

当前 cost model 较薄。只需加一句，不要扩写：

```text
Cost model 的输入是 verifier 已确认合法的 placement、CollectiveDescriptor、MovementPlan、buffer/prefetch 约束；输出是 lowering 选择，例如硬化 collective、pack/unpack + collective、regular body + tail、write_notify fallback 或改变 consumer 为 shard-aware。Cost model 不改变 Alg 语义，也不绕过 verifier。
```

### 8.5 不要大幅扩写 IR 文档

除了以上一致性修正，不要新增大段内容。

---

# Phase 4：examples 文档 wse_operator_examples.md 去重复

目标文件：

```text
docs/wse_operator_examples.md
```

## 9. examples 当前问题

`wse_operator_examples.md` 已经是 casebook，但有局部重复：

1. `Case 2.5 owner-changing transpose` 与 `Case 2.13 owner-changing transpose 的 MovementPlan` 重复；
2. `Case 2.11 规则 allgather`、`Case 2.12 不规则 shard fallback`、`Case 2.14 regular body + tail split` 都在讲 lowerability，可归为一组；
3. 综合 case 已经压缩过，但仍可再减少少量重复解释。

## 10. examples 修改要求

### 10.1 合并 Case 2.5 与 Case 2.13

推荐做法：

- 保留 `Case 2.5：owner-changing transpose`；
- 在 Case 2.5 内加入 MovementPlan 小段；
- 删除独立 `Case 2.13`，或把它改成 5 行以内的“MovementPlan recap”。

建议不要让同一个 transpose 例子出现两遍。

### 10.2 将 2.11 / 2.12 / 2.14 组织为一个 lowerability 小组

可以改成：

```text
### Case 2.11：collective lowerability 三种路径

#### 2.11.a 规则 allgather -> hw.noc.allgather
#### 2.11.b 不规则 shard -> pack/unpack 或 fallback
#### 2.11.c regular body + irregular tail split
```

这样保留内容，但减少重复标题和模板。

### 10.3 基础 case 保留完整，综合 case 继续轻度压缩

基础 case 不要删太多。  
综合 case 的原则：

```text
只说明复用了哪些基础 case + 关键 DDF/HW 机制。
```

尤其 FFN / KV shard 不必反复完整解释已在基础 case 讲过的 partial / allgather / lowerability。

### 10.4 覆盖表同步

如果删除或合并 case 编号，文末覆盖表要同步更新。

---

# Phase 5：附录 wse_appendix_and_open_issues.md 最终附录化

目标文件：

```text
docs/wse_appendix_and_open_issues.md
```

## 11. 附录当前问题

附录整体已经可用，但仍有部分内容与主文档和 IR 文档重复。

尤其是：

```text
2.1 CUDA / GPU
2.2 Ascend C
2.3 对照表
2.4 layout transform
2.5 collective lowerability
```

这些与主文档 1.2 / 4.2 / IR 9 有交叉。

## 12. 附录修改要求

### 12.1 保留附录的“长对照”职责

不要删除架构对照。  
主文档应短，附录负责长对照。

### 12.2 压缩重复解释

如果附录中重复出现：

```text
local DRAM 是私有的
不能依赖 global workspace
movement 必须显式
```

保留第一次，后面尽量改为“因此 / 对应地”，不要完整复述。

### 12.3 2.4 与 2.5 可更短

`2.4 CUDA / Ascend C 中的全局 layout transform 与 WSE 的差异` 和 `2.5 Collective lowerability 与地址规律` 可以各压缩 20% 左右。

保留结论：

```text
CUDA / Ascend C 中地址不规则多是访存效率问题；
WSE 中地址不规则还可能成为 collective 可映射性问题。
```

细节留给 IR 文档。

### 12.4 Open Issues 保留

Open Issues 很适合为后续设计留下边界，不要删。  
如果新增设计图后发现某些图依赖尚未确定，可在 Open Issues 中补一句：

```text
- 最终硬件 collective 指令集合确定后，需要回填 CollectiveDescriptor 的最小字段集和 legality 规则。
```

---

# Phase 6：跨文档一致性检查

## 13. 术语检查

执行：

```bash
grep -R "合同" docs/ || true
grep -R "contract" docs/ || true
grep -R "L1 算子" docs/ || true
grep -R "L1 语义" docs/ || true
grep -R "online_softmax" docs/ || true
grep -R "ddf.softmax" docs/ || true
grep -R "ddf.attention" docs/ || true
```

期望：

- 不应出现“合同”作为核心术语；
- 不应使用 `L1` 指代语义层，避免与硬件 L1 混淆；
- 不应出现 opaque `online_softmax`、`ddf.softmax`、`ddf.attention`。

## 14. case 编号检查

如果合并了 examples case，检查：

```text
目录
正文标题
覆盖表
交叉引用
```

确保 case 编号一致。

## 15. descriptor/verifier 一致性检查

检查 `CollectiveDescriptor` 字段分组与 verifier 规则是否一致：

- 语义必需字段；
- HW 可映射性字段；
- fallback 情况；
- require / prefer / allow_fallback 的行为。

不要再出现“字段被列为 optional，但 verifier 无条件要求它”的表述。

---

## 16. 不要做的事

Codex 执行本计划时不要：

1. 不要新增核心文档；
2. 不要大幅扩写 IR 文档；
3. 不要删除当前主线；
4. 不要删除基础 case；
5. 不要把 examples 改回算法教程；
6. 不要把 appendix 改成第二个 IR spec；
7. 不要把 DDF 写成硬件寄存器级；
8. 不要把 HW 可映射性约束上推污染 Alg 层数学语义；
9. 不要重新引入“合同”作为核心术语；
10. 不要使用 L1 指代语义层。

---

## 17. 验收标准

完成后应满足：

1. README 删除过程性表述，并提供 3 张建议图的画图入口；
2. 主文档更短、更像总论入口；
3. 主文档重复解释减少；
4. 主文档只保留必要 CUDA / Ascend C 对照，长对照留给附录；
5. 第 3 章与第 5 章重叠减少；
6. 第 4.2 章不重复 IR 文档的完整 CollectiveDescriptor 细节；
7. IR 文档中 CollectiveDescriptor 字段分组与 verifier 规则一致；
8. cost model 明确输入 / 输出边界；
9. examples 中 owner-changing transpose 不重复出现两次；
10. examples 中 lowerability 三个 mini case 组织更紧凑；
11. appendix 更像附录，减少与主文档和 IR 文档重复；
12. 全文没有 opaque softmax / attention IR；
13. 全文没有 L1 语义层歧义；
14. 整套文档能作为后续设计与画图基础。

---

## 18. Codex 输出要求

修改完成后，请 Codex 输出：

```text
1. 修改了哪些文件；
2. 主文档删减 / 压缩了哪些重复内容；
3. README 增加了哪些画图入口；
4. CollectiveDescriptor 字段分组如何调整；
5. verifier rule 11 / 12 / 13 如何修正；
6. examples 中哪些 case 被合并或压缩；
7. appendix 中哪些重复内容被压缩；
8. grep 检查结果；
9. 是否还有需要人工确认的技术判断；
10. 提供 diff。
```

---

## 19. 给 Codex 的简短启动指令

可以直接对 Codex 说：

```text
请根据 `wse_docs_final_polish_plan.md` 对 docs 做最后一轮设计前打磨。

目标不是扩写，而是：
1. 主线收束；
2. 去除重复；
3. 修正 CollectiveDescriptor 字段分组与 verifier completeness 的不一致；
4. 合并 examples 中重复的 owner-changing transpose / lowerability case；
5. 让 appendix 更像附录；
6. 增加 README 的三张推荐画图视角。

不要改变四文档结构，不新增文档，不重新引入“合同”术语，不使用 L1 指代语义层。完成后输出修改说明、grep 检查结果和 diff。
```
