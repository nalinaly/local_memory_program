# WSE 文档重构精简计划

## 0. 本计划目的

本计划用于替代此前“拆分为 8 个文档”的重构方案。

此前 Codex 计划拆分出如下文档：

```text
docs/wse_operator_language_requirements.md
docs/ddf_ir_spec.md
docs/hardware_tile_ir_mapping.md
docs/wse_operator_examples_ffn_flash_ring.md
docs/reduction_state_appendix.md
docs/architecture_comparison_appendix.md
docs/deepseek_decode_mapping.md
docs/roadmap_and_open_issues.md
```

这个拆法虽然覆盖面完整，但文件数量过多，容易从“原来两个文档太臃肿”走向另一个问题：

> **文档体系过度碎片化，读者需要频繁跳转，主线反而不清晰。**

因此，本计划建议将文档体系精简为：

> **一个主文档 + 三个核心支撑文档，必要时加一个 README 导航。**

目标是同时达成：

1. 主文档条理清晰、不冗余；
2. IR、硬件映射、示例、附录仍能支撑设计完备性；
3. 读者不需要在过多文件之间跳转；
4. Codex 后续执行时有清晰的文件目标和合并规则。

---

## 1. 推荐最终文档结构

推荐采用以下结构：

```text
docs/
  README.md                                      # 可选：文档导航
  wse_operator_language_requirements.md          # 主文档
  wse_ir_and_hardware_mapping.md                 # IR + 硬件 lowering 规范
  wse_operator_examples.md                       # FFN / Flash / Ring / DeepSeek 示例
  wse_appendix_and_open_issues.md                # 形式化、架构对照、roadmap
```

其中真正核心文档是 4 个：

```text
docs/wse_operator_language_requirements.md
docs/wse_ir_and_hardware_mapping.md
docs/wse_operator_examples.md
docs/wse_appendix_and_open_issues.md
```

`README.md` 只是导航，可选。

---

## 2. 为什么改成 4 个文档

当前任务不是建设一个“资料库”，而是形成一套可阅读、可讨论、可维护的设计文档体系。

4 个文档刚好对应 4 种阅读诉求：

| 文档 | 读者想解决的问题 |
|---|---|
| `wse_operator_language_requirements.md` | WSE 到底对算子语言提出了什么新要求？ |
| `wse_ir_and_hardware_mapping.md` | 第二层 ddf IR 和第三层硬件 IR 怎么分工？ |
| `wse_operator_examples.md` | FFN / Flash / Ring / DeepSeek 如何证明这套设计够用？ |
| `wse_appendix_and_open_issues.md` | reduction_state 形式化、架构对照、prefill/MoE 等边界问题在哪里？ |

这样既能避免当前两个大文档过度臃肿，也能避免 8 个文件带来的跳转成本。

---

## 3. 原 8 个文件的合并规则

| Codex 原计划文件 | 精简后处理方式 |
|---|---|
| `wse_operator_language_requirements.md` | 保留，作为唯一主文档 |
| `ddf_ir_spec.md` | 合并进 `wse_ir_and_hardware_mapping.md` |
| `hardware_tile_ir_mapping.md` | 合并进 `wse_ir_and_hardware_mapping.md` |
| `wse_operator_examples_ffn_flash_ring.md` | 改名并扩展为 `wse_operator_examples.md` |
| `deepseek_decode_mapping.md` | 合并进 `wse_operator_examples.md`，作为真实模型映射章节 |
| `reduction_state_appendix.md` | 合并进 `wse_appendix_and_open_issues.md` |
| `architecture_comparison_appendix.md` | 合并进 `wse_appendix_and_open_issues.md` |
| `roadmap_and_open_issues.md` | 合并进 `wse_appendix_and_open_issues.md` |

---

## 4. 文件一：主文档

```text
docs/wse_operator_language_requirements.md
```

### 4.1 文档定位

这是唯一主文档。

它回答：

> **WSE Local Memory + NoC + event/notify 架构，为什么要求新的算子编程语言？**

它应该让读者在不阅读其他文件的情况下，清楚理解：

1. WSE 和 GPU / NPU / Groq 的关键区别；
2. 为什么没有 global memory workspace 会改变算子语言；
3. 为什么 `placement` 是一等概念；
4. 为什么 `movement` 是一等概念；
5. 为什么 `allgather / broadcast / multicast / reduce` 是第二层语义一等、第三层硬件一等；
6. 为什么 `reduction_state` 需要结合律 / 交换律声明；
7. 为什么需要 `on_arrive / notify`；
8. 为什么 DRAM 波动导致全局 cycle 对齐编译不可行；
9. 为什么需要 elastic prefetch / multibuffer；
10. FFN / Flash / Ring 分别证明了哪些语言要求。

### 4.2 建议目录

```text
# WSE Local Memory 架构下的算子语言新诉求

0. 结论先行
1. 硬件事实与编程后果
2. 语言新要求
3. 核间通信的双重一等性
4. WSE 编程语言的真实挑战
5. 三层分工
6. 三个代表场景摘要
7. Verifier 与 Cost Model 摘要
8. 一期范围与后续扩展
```

### 4.3 主文档必须保留的核心观点

主文档开头应明确给出核心公式：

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

不要再把全文总公式压缩成：

```text
一切算子 = map + reduction_state
```

`map + reduction_state` 是语义核心之一，但不是 WSE 编程语言新诉求的完整表达。

### 4.4 主文档必须强化的新增信息

主文档必须重点体现：

1. **`allgather` 是第二层语义一等公民**  
   它不是用户手写 `send/recv`，而是由 placement propagation、consumer demand 和 layout 推导出来的二层 collective。

2. **`allgather / broadcast / multicast / reduce` 是第三层硬件一等公民**  
   如果硬件支持 NoC broadcast / multicast / allgather / reduce，就不应默认 lowering 成普通 load/store 或点对点 send/recv 拼装。

3. **结合律约束决定通信拓扑自由度**  
   带 `sum` 的 reduction 需要能表达固定顺序相加、两两树形相加、k-ary tree、乱序相加等不同语义档位。

4. **硬化 collective 要求规则地址**  
   因为硬件 collective 往往要求规律的多核地址表达，所以核间通信需要由编译器从 placement、layout、consumer demand 中推导生成。

5. **跨核流水需要前同步与后并发**  
   高效流水需要提前准备 slot、counter、epoch、source tag；数据到达后必须支持 `on_arrive / notify` 触发消费，否则无法与 compute 和 `load_dram` 掩盖。

6. **DRAM 波动使全局 cycle 对齐编译不可行**  
   local DRAM load 波动、大颗粒连续访存和 prefetch 诉求意味着 WSE 不适合全局 Groq 式 cycle-exact 编译模型，而应采用 async prefetch + multibuffer + event-driven pipeline + slack window。

---

## 5. 文件二：IR 与硬件映射文档

```text
docs/wse_ir_and_hardware_mapping.md
```

### 5.1 文档定位

该文档合并原计划中的：

```text
docs/ddf_ir_spec.md
docs/hardware_tile_ir_mapping.md
```

合并原因：

> 第二层 ddf IR 和第三层 hardware / tile IR 不能完全割裂。  
> 当前讨论的重点正是：第二层通信语义如何 lowering 到第三层 NoC / DMA / tile 指令。

如果拆成两个文件，读者容易看不清：

```text
cc.allgather → hw.noc.allgather
cc.broadcast → hw.noc.broadcast
cc.reduce → hw.noc.reduce
ddf.prefetch → hw.load_dram / prefetch
```

这条链路。

### 5.2 建议目录

```text
# WSE ddf IR 与 Hardware Mapping

1. 文档定位
2. Memory Space
3. Placement Type
4. Tensor / Partial / State Type
5. reduction_state Declaration
6. Movement Ops
   6.1 ddf.stream
   6.2 cc.allgather
   6.3 cc.broadcast / cc.multicast
   6.4 cc.reduce
   6.5 ddf.ring
   6.6 write_notify fallback
7. Event and Sync Ops
   7.1 on_arrive
   7.2 notify
   7.3 counter
   7.4 epoch
   7.5 slot lifecycle
8. Prefetch and Buffering
9. Hardware Tile IR
   9.1 tile compute
   9.2 load_dram / prefetch
   9.3 hw.noc.broadcast
   9.4 hw.noc.multicast
   9.5 hw.noc.allgather
   9.6 hw.noc.reduce
10. Lowering Rules
11. Verifier Rules
12. Cost Model Hooks
```

### 5.3 该文档必须说清楚的事

1. 第二层 ddf IR 表达语义：
   - placement；
   - partial；
   - state；
   - movement；
   - collective；
   - event；
   - dependency；
   - verifier contract。

2. 第三层 hardware / tile IR 表达硬件执行：
   - tile compute；
   - local DRAM → L1；
   - async prefetch；
   - multibuffer；
   - NoC broadcast；
   - NoC multicast；
   - NoC allgather；
   - NoC reduce；
   - event wait；
   - fallback write_notify。

3. 第三层不是“没有通信”的单核 compute IR。  
   更准确的表述是：

```text
第三层仍然以每个 core 的本地程序为视角，但这个本地程序可以发起 DMA、prefetch 和 NoC collective 指令。第三层不重新推导 collective 的语义，但必须保留承接硬件 collective 的表达面。
```

4. 必须保留错误 / 正确对比：

```text
错误分层：
第二层 allgather → 第三层 load/store 循环

正确分层：
第二层 cc.allgather 表达语义与依赖
    → cost model 选择 bulk-HW / ring / tiled multicast / fallback p2p
    → 第三层映射到 NoC broadcast / multicast / collective DMA / runtime hook
```

---

## 6. 文件三：示例文档

```text
docs/wse_operator_examples.md
```

### 6.1 文档定位

该文档合并原计划中的：

```text
docs/wse_operator_examples_ffn_flash_ring.md
docs/deepseek_decode_mapping.md
```

合并原因：

> DeepSeek decode mapping 本质上不是独立理论，而是 FFN / Flash / Ring 抽象在真实模型上的汇总映射。  
> 单独拆出一个文件容易变成很薄的映射表，也增加跳转成本。

### 6.2 建议目录

```text
# WSE 算子示例：FFN / Flash / Ring / DeepSeek

1. 示例文档定位
2. 统一分析模板
3. FFN：权重过大
4. FlashAttention：中间值过大
5. Ring / KV shard：输入或 KV cache 过大
6. DeepSeek decode 一层映射
7. 三个场景覆盖了哪些语言要求
```

### 6.3 每个场景统一模板

每个场景按以下模板写：

```text
1. 放不下什么？
2. 切哪根轴？
3. placement 如何表达？
4. 是否产生 partial？
5. 使用什么 reduction_state？
6. 使用什么 movement？
7. 第二层 ddf IR 如何表达？
8. 第三层如何 lowering？
9. verifier 检查什么？
10. cost model 关注什么？
11. 该场景证明了哪条语言要求？
```

### 6.4 FFN 场景必须体现

1. 权重过大；
2. split-k / split-n；
3. split-k 产生 partial，需要 `sum` reduction；
4. split-n 可能推导出 `allgather`；
5. `allgather` 不是用户手写通信；
6. `allgather` 是由 placement propagation 推导；
7. 第二层出现 `cc.allgather`；
8. 第三层可以 lowering 到硬件 broadcast / multicast / allgather；
9. fallback 才是点对点 `write_notify`。

### 6.5 Flash 场景必须体现

1. 中间值 `S=QK^T` 放不下 L1；
2. 不 materialize 完整 score matrix；
3. 使用 online softmax state；
4. `update / merge / finalize` 的区别；
5. 这是容量 streaming 轴的代表；
6. 不要在 Flash 场景里重复完整硬件架构总论。

### 6.6 Ring / KV shard 场景必须体现

1. 输入或 KV cache 过大；
2. 需要跨核切 seqlen；
3. movement 是一等语义；
4. ring 是 movement 的一种，不是 reduction_state 本身；
5. reduce_tree 与 ring 的区别；
6. 是否允许乱序 merge 取决于 `reduction_state` 的语义档位；
7. `on_arrive / notify` 是跨核流水核心。

### 6.7 DeepSeek decode 映射

DeepSeek 章节建议只做映射表，不要写成长篇主论证：

```text
1. Scope
2. Tensor / Weight Residency Assumption
3. FFN Mapping
4. Attention / KV Mapping
5. QKV / Output Projection
6. Which Scenario Each Operator Belongs To
7. Open Issues
```

---

## 7. 文件四：附录与开放问题

```text
docs/wse_appendix_and_open_issues.md
```

### 7.1 文档定位

该文档合并原计划中的：

```text
docs/reduction_state_appendix.md
docs/architecture_comparison_appendix.md
docs/roadmap_and_open_issues.md
```

合并原因：

> reduction_state 形式化、架构对照、roadmap/open issues 都是主线外的支撑材料。  
> 单独拆成三个文件会导致文档体系显得过度工程化。

### 7.2 建议目录

```text
# WSE 附录与开放问题

1. reduction_state 形式化
   1.1 online reduction monoid
   1.2 init / update / merge / finalize
   1.3 sum 退化态
   1.4 online_softmax 满配态
   1.5 结合律 / 交换律 / deterministic mode

2. 架构对照
   2.1 GPU / NPU
   2.2 Groq
   2.3 Cerebras
   2.4 Voxel
   2.5 WSE 的独特位置

3. Roadmap
   3.1 prefill
   3.2 MoE top-k routing
   3.3 token-level dynamic dispatch
   3.4 sampling
   3.5 mesh-aware scheduling

4. Open Issues
```

### 7.3 主文档和附录的边界

主文档只保留必要对照：

```text
GPU/NPU 有 global memory，因此 partial 可以落 workspace 后由后续 kernel combine。
Groq 纯 SRAM，cycle-exact 静态调度更可行。
WSE 多了 local DRAM，容量更大，但 DRAM 波动使全局 cycle-exact 不可行，需要 event-driven + prefetch 的弹性流水。
```

详细对照全部放到附录。

---

## 8. README 可选导航

如果需要，可以创建：

```text
docs/README.md
```

内容保持很短：

```text
# WSE 文档导航

1. `wse_operator_language_requirements.md`
   主文档，回答 WSE 架构对算子语言的新诉求。

2. `wse_ir_and_hardware_mapping.md`
   第二层 ddf IR 与第三层 hardware / tile IR 的语义和 lowering 规范。

3. `wse_operator_examples.md`
   FFN / FlashAttention / Ring / DeepSeek decode 示例。

4. `wse_appendix_and_open_issues.md`
   reduction_state 形式化、架构对照、roadmap 与开放问题。
```

README 不要写长。

---

## 9. 给 Codex 的执行指令

可直接给 Codex 使用以下指令。

```text
请调整文档重构计划。当前计划拆成 8 个文档，文件数过多，容易导致读者跳转成本过高。请改为“一主三辅”的 4 个核心文档结构：

docs/
  README.md                                      # 可选
  wse_operator_language_requirements.md          # 主文档
  wse_ir_and_hardware_mapping.md                 # 合并 ddf IR spec 与 hardware tile IR mapping
  wse_operator_examples.md                       # 合并 FFN / Flash / Ring 示例与 DeepSeek decode mapping
  wse_appendix_and_open_issues.md                # 合并 reduction_state、架构对照、roadmap/open issues

请按以下规则调整：
1. `wse_operator_language_requirements.md` 作为唯一主文档，回答 WSE 架构对算子语言的新诉求。
2. 将 `ddf_ir_spec.md` 与 `hardware_tile_ir_mapping.md` 合并为 `wse_ir_and_hardware_mapping.md`，重点呈现第二层 ddf IR 到第三层 NoC / DMA / tile IR 的 lowering 关系。
3. 将 `wse_operator_examples_ffn_flash_ring.md` 与 `deepseek_decode_mapping.md` 合并为 `wse_operator_examples.md`，DeepSeek 作为真实模型映射章节。
4. 将 `reduction_state_appendix.md`、`architecture_comparison_appendix.md`、`roadmap_and_open_issues.md` 合并为 `wse_appendix_and_open_issues.md`。
5. 不要拆出过多独立附录，避免文档体系碎片化。
6. 保留“核间通信双重一等性”和“四个真实挑战”为主文档核心章节。
7. `allgather / broadcast / multicast / reduce` 必须在第二层作为语义一等公民，在第三层作为硬件一等公民表达。
8. 不要把第三层写成只做单核 tile compute；第三层应能承接 NoC collective 指令。
9. 示例文档只做证明和落地，不要重复主文档总论。
10. 附录文档只放形式化、架构对照和开放问题，不要抢主文档职责。
```

---

## 10. 精简后的阶段计划

### Phase 0：调整文件结构

目标：

```text
docs/
  README.md
  wse_operator_language_requirements.md
  wse_ir_and_hardware_mapping.md
  wse_operator_examples.md
  wse_appendix_and_open_issues.md
```

动作：

1. 不再创建 8 个目标文档；
2. 创建 4 个核心文档和可选 README；
3. 为每个文件写入定位和目录；
4. 暂不大规模迁移正文。

验收：

- 文件数量控制在 4～5 个；
- 每个文件定位清楚；
- README 简短。

### Phase 1：重构主文档

目标文件：

```text
docs/wse_operator_language_requirements.md
```

动作：

1. 写完整主文档骨架；
2. 完成以下核心章节：
   - 结论先行；
   - 硬件事实与编程后果；
   - 语言新要求；
   - 核间通信双重一等性；
   - WSE 编程语言真实挑战；
   - 三层分工；
3. 删除长代码、长 spec、长架构对照；
4. 添加到其他文档的引用占位。

验收：

- 主文档不依赖其他文件也能说明核心观点；
- 不再把 `map + reduction_state` 作为唯一公式；
- 明确二层/三层通信一等性；
- 明确四个真实挑战。

### Phase 2：合并 IR 与硬件映射

目标文件：

```text
docs/wse_ir_and_hardware_mapping.md
```

动作：

1. 从原 `ddf_ir_spec.md` 与 `hardware_tile_ir_mapping.md` 计划中合并内容；
2. 写清 ddf IR 到 hardware IR 的 lowering；
3. 补充 `cc.allgather → hw.noc.allgather` 等链路；
4. 明确 fallback 与硬件 collective 的区别。

验收：

- 第二层 IR 和第三层硬件映射在一个文件中连贯表达；
- `allgather / broadcast / multicast / reduce` 二层和三层都有表达；
- 第三层不再被描述为纯单核 compute。

### Phase 3：合并示例与 DeepSeek 映射

目标文件：

```text
docs/wse_operator_examples.md
```

动作：

1. 按统一模板整理 FFN / Flash / Ring；
2. 将 DeepSeek decode mapping 作为真实模型映射章节；
3. 删除重复主论证；
4. 保留必要代码和 IR 示例。

验收：

- 三个场景模板一致；
- 每个场景说明证明了哪条语言要求；
- DeepSeek 章节是映射表，而不是第二篇主文档。

### Phase 4：合并附录与开放问题

目标文件：

```text
docs/wse_appendix_and_open_issues.md
```

动作：

1. 合并 reduction_state 形式化；
2. 合并架构对照；
3. 合并 roadmap/open issues；
4. 去掉与主文档重复的主线叙述。

验收：

- 附录不抢主文档职责；
- 主文档可引用附录；
- 形式化、对照、roadmap 都有地方承接。

### Phase 5：全局降重和引用整理

动作：

1. 检查四个文档之间重复定义；
2. 统一术语；
3. 添加交叉引用；
4. 删除“本文与某某文档分工”的反复说明；
5. 检查主文档是否仍然啰嗦。

验收：

- 同一概念不在多个文件重复长篇定义；
- 文档之间职责清楚；
- 主文档清晰，支撑文档完备；
- 文件数量精简。

---

## 11. 禁止事项

Codex 执行精简计划时，不要做以下事情：

1. 不要继续拆成 8 个文件；
2. 不要把所有内容合并成一个超长文件；
3. 不要让示例文档重复主文档总论；
4. 不要让附录文档抢主文档职责；
5. 不要把 `ddf_ir_spec` 和 `hardware_tile_ir_mapping` 完全割裂；
6. 不要把 DeepSeek decode mapping 单独拆成很薄的文件；
7. 不要把第三层写成只做单核 tile compute；
8. 不要把 `allgather` 默认写成 load/store 组合；
9. 不要把 `map + reduction_state` 写成唯一核心公式；
10. 不要引入未经原文支持的新硬件事实。

---

## 12. 最终验收标准

最终文档体系应满足：

1. 文件数量控制在 4 个核心文档，最多加一个 README；
2. 主文档能独立回答 WSE 算子语言新诉求；
3. IR 与硬件映射在一个文件中连贯呈现；
4. 示例文档证明主文档抽象，而不是重复主文档；
5. 附录承接形式化、架构对照和开放问题；
6. `allgather / broadcast / multicast / reduce` 的二层语义地位和三层硬件地位都被清晰表达；
7. 四个真实挑战被放在主文档核心位置；
8. 全文不冗余、不碎片化，又能通过支撑文档形成多方参考印证。

---

## 13. 最终建议摘要

本次重构建议采用：

```text
1 个主文档
+ 1 个 IR/硬件映射文档
+ 1 个示例文档
+ 1 个附录/开放问题文档
```

也就是：

```text
docs/wse_operator_language_requirements.md
docs/wse_ir_and_hardware_mapping.md
docs/wse_operator_examples.md
docs/wse_appendix_and_open_issues.md
```

这套结构比 8 个文件更适合当前项目阶段：既避免当前两个文档过度臃肿，又避免文档体系被拆得过碎；既能保持主线清晰，又能保留设计完备性和多方参考印证能力。
