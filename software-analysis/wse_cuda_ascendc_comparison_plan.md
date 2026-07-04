# WSE 文档补充计划：加入 CUDA / Ascend C 对照

## 0. 本计划目的

本计划用于指导 Codex 在现有 WSE 文档重构方案中，补充一节与 CUDA / Ascend C 编程模型的对照说明。

补充该对照的目的不是写 CUDA 或 Ascend C 教程，而是增强主文档的说服力，回答一个读者很自然会提出的问题：

> WSE 的这些语言诉求，为什么不是 CUDA / Ascend C / 传统算子 DSL 小改一下就能覆盖？

因此，本计划要求在主文档中加入**短对照**，在附录中可加入**较详细对照**，但不要让 CUDA / Ascend C 对照喧宾夺主。

---

## 1. 总体原则

### 1.1 应该加入对照

应该加入一点与 CUDA / Ascend C 编程模型的区别说明。

原因：

1. WSE 属于昇腾新芯片方向，读者很可能熟悉 Ascend C；
2. 算子开发者也很容易类比 CUDA / Triton / Ascend C；
3. 如果不解释差异，读者可能会误以为：
   - WSE 只是多了一层 local DRAM；
   - 原有 CUDA / Ascend C 的 tiling、copy、pipeline 思路可以平移；
   - `allgather / reduce / broadcast` 可以继续被后端用 load/store 拼出来；
4. 这会削弱文档对“为什么需要新的语言抽象”的论证。

### 1.2 对照要短，不要写成长篇教程

主文档中的 CUDA / Ascend C 对照应控制在一小节内，建议不超过 1 页。

主文档只回答：

> CUDA / Ascend C 与 WSE 在 global memory 假设、跨核通信表达、同步模型和编译目标上有什么根本差异？

更详细的架构对照可以放入：

```text
docs/wse_appendix_and_open_issues.md
```

### 1.3 不要贬低 CUDA / Ascend C

不要写成：

```text
CUDA 不行，Ascend C 不行，所以要新语言。
```

更准确的表达应是：

```text
CUDA / Ascend C 解决的是有 global memory / GM 背景下的单核、单 block、单 AI Core tile 编程与内存层次管理问题；WSE 进一步把跨核 NoC movement、partial 合并、event-driven pipeline 和 local DRAM 波动暴露为算子编译的一等问题。
```

---

## 2. 需要修改的文件

### 2.1 主文档

需要修改：

```text
docs/wse_operator_language_requirements.md
```

在第 1 章“硬件事实与编程后果”中增加一节：

```text
1.x 与 CUDA / Ascend C 编程模型的关键差异
```

建议放在：

```text
1. 硬件事实与编程后果
   1.1 GPU / NPU / Groq / WSE 的内存层次差异
   1.2 与 CUDA / Ascend C 编程模型的关键差异
   1.3 没有 global memory workspace 后的编程后果
```

如果当前目录编号不同，Codex 可根据实际章节顺序调整。

### 2.2 附录文档

可选修改：

```text
docs/wse_appendix_and_open_issues.md
```

在“架构对照”章节中增加：

```text
CUDA / Ascend C / WSE 编程模型对照
```

主文档只放短对照；如果需要更详细说明，放附录。

---

## 3. 主文档新增小节的写作要求

### 3.1 小节标题

建议标题：

```text
## 与 CUDA / Ascend C 编程模型的关键差异
```

如果主文档章节为三级标题，则使用：

```text
### 与 CUDA / Ascend C 编程模型的关键差异
```

### 3.2 必须表达的核心观点

该小节必须表达以下观点。

#### 观点一：CUDA / Ascend C 通常仍有 global memory / GM 作为兜底 workspace

需要说明：

- CUDA / GPU 通常有 HBM / global memory；
- Ascend C / 传统昇腾 NPU 通常有 GM / HBM 类全局内存；
- partial result、临时 workspace、跨 block combine、split-KV attention 的中间结果，可以先写入 global memory / GM；
- 后续 kernel、runtime 或调度阶段可以再读取这些 partial 做 combine。

示例表述：

```text
CUDA 与 Ascend C 虽然也要求显式管理片上存储、tiling、搬运与计算流水，但它们通常仍然建立在一个重要前提上：存在核间可共享的 global memory / GM 作为跨 block、跨 kernel、跨阶段的数据落点。
```

#### 观点二：WSE 的 local DRAM 不是核间共享 workspace

需要说明：

- WSE 的 local DRAM 是每核私有；
- local DRAM 只能与本核 L1 互通；
- 不能作为所有核共享的 global workspace；
- 计算只能直接写本核 L1；
- 跨核数据交换必须通过 NoC 写远端 L1、硬化 collective 或 event/notify 机制完成。

示例表述：

```text
WSE 的关键差异在于：local DRAM 是每核私有的，不能作为核间共享 workspace；计算只能直接写本核 L1；跨核数据交换必须通过 NoC 写远端 L1、硬化 collective 或 event/notify 机制完成。
```

#### 观点三：WSE 的 partial / combine 不能隐藏在 global memory + 后续 kernel 中

需要说明：

- 在 CUDA / Ascend C 中，复杂跨 block / 跨核 combine 可以通过 global memory / GM 作为中转；
- 在 WSE 中，partial 的产生、搬运、到达、合并和消费必须进入算子语言和 IR；
- 这正是 `placement / movement / reduction_state / on_arrive / prefetch` 需要成为语言一等概念的原因。

示例表述：

```text
因此，跨核 partial 的产生、搬运、到达、合并和消费，不能再隐藏在 global memory + 后续 kernel 的组合里，而必须进入算子语言和 IR 本身。
```

#### 观点四：WSE 的 movement 不是普通 memory copy

需要说明：

CUDA 主要关注：

```text
global memory → shared memory / register → compute
```

Ascend C 主要关注：

```text
GM → L1 / UB / LocalTensor → compute → GM
```

WSE 同时关注两条路径：

```text
local DRAM → 本核 L1
本核 L1 → 远端 L1 / NoC collective
```

第二条路径会把 `movement` 从普通 memory copy 提升为分布式数据流问题。

#### 观点五：WSE 的 NoC collective 不能退化成 load/store 拼装

必须强调：

- WSE 可能提供硬件 broadcast / multicast / allgather / reduce；
- 因此 `cc.allgather` 在第二层 ddf IR 中应是语义一等公民；
- 在第三层 hardware / tile IR 中应能 lowering 到 `hw.noc.allgather / hw.noc.broadcast / hw.noc.multicast / hw.noc.reduce`；
- 不应默认展开为普通 load/store 或点对点 send/recv 循环。

示例表述：

```text
与 CUDA / Ascend C 中常见的 load/store + memory hierarchy 优化不同，WSE 的 NoC 可能直接提供 broadcast、multicast、allgather、reduce 等硬化通信能力。因此，`cc.allgather` 在第二层 ddf IR 中应是语义一等公民；在第三层 hardware / tile IR 中也应能 lowering 到 `hw.noc.allgather`、`hw.noc.broadcast`、`hw.noc.multicast` 等硬件指令，而不是默认展开为普通 load/store 或点对点 send/recv 循环。
```

---

## 4. 主文档建议直接加入的正文

Codex 可参考以下正文，结合现有主文档语言风格适当改写。

```text
### 与 CUDA / Ascend C 编程模型的关键差异

WSE 的新诉求不能简单理解为“把 CUDA 或 Ascend C 的算子编程模型搬到新的内存层次上”。CUDA 与 Ascend C 虽然也要求显式管理片上存储、tiling、搬运与计算流水，但它们通常仍然建立在一个重要前提上：存在核间可共享的 global memory / GM 作为跨 block、跨 kernel、跨阶段的数据落点。partial result、临时 workspace、跨 block combine、split-KV attention 的中间结果，都可以先写入 global memory / GM，再由后续 kernel 或 runtime 进行归并。

WSE 的关键差异在于：local DRAM 是每核私有的，不能作为核间共享 workspace；计算只能直接写本核 L1；跨核数据交换必须通过 NoC 写远端 L1、硬化 collective 或 event/notify 机制完成。因此，跨核 partial 的产生、搬运、到达、合并和消费，不能再隐藏在 global memory + 后续 kernel 的组合里，而必须进入算子语言和 IR 本身。

从数据搬运视角看，CUDA 主要围绕 global memory → shared memory / register → compute 组织优化；Ascend C 主要围绕 GM → L1 / UB / LocalTensor → compute → GM 组织 tiling 与 copy/compute pipeline。WSE 则同时面对两条路径：local DRAM → 本核 L1，以及本核 L1 → 远端 L1 / NoC collective。后一条路径使 movement 不再只是普通 memory copy，而是分布式数据流与跨核同步问题。

与 CUDA / Ascend C 中常见的 load/store + memory hierarchy 优化不同，WSE 的 NoC 可能直接提供 broadcast、multicast、allgather、reduce 等硬化通信能力。因此，`cc.allgather` 在第二层 ddf IR 中应是语义一等公民；在第三层 hardware / tile IR 中也应能 lowering 到 `hw.noc.allgather`、`hw.noc.broadcast`、`hw.noc.multicast`、`hw.noc.reduce` 等硬件指令，而不是默认展开为普通 load/store 或点对点 send/recv 循环。
```

---

## 5. 主文档建议加入的对照表

Codex 可在上述正文后加入以下表格。

```markdown
| 维度 | CUDA / GPU | Ascend C / 传统昇腾 NPU | WSE |
|---|---|---|---|
| 核间共享内存假设 | 有 HBM / global memory | 有 GM / HBM 类全局内存 | 无核间共享 local DRAM |
| 临时 workspace | 可写 global memory | 可写 GM | 不能依赖核间共享 workspace |
| 跨 block / 跨核 partial combine | 常通过 global workspace + 后续 kernel | 常通过 GM / runtime / 多 kernel | 必须在算子内部通过 NoC / collective / reduction_state 表达 |
| 数据搬运重点 | global memory ↔ shared memory / register | GM ↔ L1 / UB / LocalTensor | local DRAM ↔ L1，以及 L1 ↔ remote L1 |
| 通信表达 | 多数 kernel 内不显式表达跨 block 通信；跨 GPU 用 NCCL 等 | 主要是核内流水和 GM 访问，跨核集合通信不是普通算子 DSL 的核心语义 | NoC collective / write_notify / on_arrive 必须是一等语义 |
| 同步模型 | block 内同步强，block 间依赖 global memory / kernel boundary | 核内 pipeline 同步强，跨核通常依赖 GM / runtime 边界 | 需要 event-driven 跨核流水：counter、epoch、slot、on_arrive |
| 编译目标 | tile compute + memory coalescing + occupancy | tiling + copy/compute pipeline + local memory 管理 | placement + movement + reduction_state + NoC lowering + elastic prefetch |
```

注意：如果当前文档中已经有类似硬件对照表，则不要重复放两个表。可以将该表合并到已有对照表中，或者将已有表压缩后替换为该表。

---

## 6. 附录中的可选扩展

如果需要在附录中扩展，请修改：

```text
docs/wse_appendix_and_open_issues.md
```

在“架构对照”章节加入：

```text
## CUDA / Ascend C / WSE 编程模型对照
```

附录可扩展以下内容：

1. CUDA 的 global memory + kernel boundary 如何支持 split-K / split-KV combine；
2. Ascend C 的 GM / L1 / UB / LocalTensor 编程习惯；
3. WSE 为什么不能把 local DRAM 当 GM；
4. WSE 的 NoC collective 为什么应该进入 IR；
5. 为什么 WSE 不是 CUDA / Ascend C 的简单内存层次替换；
6. 为什么 WSE 需要 event-driven pipeline，而不是只靠 kernel boundary 或核内 pipeline。

但附录不要抢主文档职责。主文档中仍应保留短对照。

---

## 7. 对现有精简计划的修改点

请在 `wse_refactor_simplified_plan.md` 或 Codex 当前执行计划中加入以下条目。

### 7.1 在主文档章节结构中加入 CUDA / Ascend C 对照

将主文档目录从：

```text
1. 硬件事实与编程后果
```

细化为：

```text
1. 硬件事实与编程后果
   1.1 WSE 与 GPU / NPU / Groq 的内存层次差异
   1.2 与 CUDA / Ascend C 编程模型的关键差异
   1.3 没有 global memory workspace 后的编程后果
```

### 7.2 在附录文档结构中加入 CUDA / Ascend C

将附录中的架构对照调整为：

```text
2. 架构与编程模型对照
   2.1 CUDA / GPU
   2.2 Ascend C / 传统昇腾 NPU
   2.3 Groq
   2.4 Cerebras
   2.5 Voxel
   2.6 WSE 的独特位置
```

### 7.3 在最终验收标准中加入

增加以下验收项：

```text
主文档必须能回答：为什么 WSE 不是 CUDA / Ascend C 编程模型的小改？
```

以及：

```text
主文档必须明确说明：CUDA / Ascend C 通常有 global memory / GM 作为跨 block、跨 kernel 或跨阶段 workspace，而 WSE 的 local DRAM 是每核私有，不能作为核间共享 workspace。
```

---

## 8. 给 Codex 的执行指令

可以直接将以下指令给 Codex。

```text
请在当前 WSE 文档重构计划中加入 CUDA / Ascend C 对照说明，要求如下：

1. 修改主文档 `docs/wse_operator_language_requirements.md`：
   - 在第 1 章“硬件事实与编程后果”中增加一节：
     “与 CUDA / Ascend C 编程模型的关键差异”。
   - 该节只做短对照，不要写成 CUDA / Ascend C 教程。
   - 重点说明 CUDA / Ascend C 通常仍然有 global memory / GM 作为跨 block、跨 kernel、跨阶段 workspace。
   - 重点说明 WSE 的 local DRAM 是每核私有，不能作为核间共享 workspace。
   - 重点说明 WSE 的跨核 partial 产生、搬运、到达、合并和消费必须进入算子语言和 IR。
   - 重点说明 WSE 的 movement 包含 local DRAM → L1，以及 L1 → remote L1 / NoC collective 两条路径。
   - 重点说明 `allgather / broadcast / multicast / reduce` 在第二层是语义一等公民，在第三层是硬件一等公民，不应默认 lowering 成普通 load/store 或点对点 send/recv 循环。

2. 可选修改 `docs/wse_appendix_and_open_issues.md`：
   - 在“架构对照”中加入 CUDA / Ascend C / WSE 的较详细对照。
   - 附录可以展开，但不要让主文档变长。

3. 不要写成“CUDA 不行，Ascend C 不行”。
   应写成：CUDA / Ascend C 解决的是有 global memory / GM 背景下的 tile 编程与内存层次管理问题；WSE 进一步把跨核 NoC movement、partial 合并、event-driven pipeline 和 local DRAM 波动暴露为算子编译的一等问题。

4. 如已有硬件对照表，请整合，不要重复制造多个类似表格。

5. 修改完成后输出：
   - 修改了哪些文件；
   - 新增了哪些章节；
   - 是否合并或替换了已有表格；
   - 该补充如何支撑“WSE 需要新的算子语言诉求”这一主结论。
```

---

## 9. 禁止事项

Codex 执行时不要：

1. 不要把该节写成 CUDA 教程；
2. 不要把该节写成 Ascend C 教程；
3. 不要展开到过多 API 细节；
4. 不要贬低 CUDA / Ascend C；
5. 不要声称 CUDA / Ascend C 完全不能做类似事情；
6. 不要忽略 global memory / GM 这个核心区别；
7. 不要忽略 WSE local DRAM 每核私有；
8. 不要把 `allgather` 写成普通 load/store 组合；
9. 不要把第三层写成只做单核 tile compute；
10. 不要重复已有硬件对照表造成冗余。

---

## 10. 最终验收标准

完成该补充后，应满足：

1. 主文档中有一节短小清晰的 CUDA / Ascend C 对照；
2. 该对照能自然引出 WSE 的语言新诉求；
3. 读者能理解：
   - CUDA / Ascend C 通常依赖 global memory / GM 作为 workspace；
   - WSE local DRAM 每核私有，不能作为共享 workspace；
   - WSE 跨核通信必须进入语言和 IR；
   - WSE NoC collective 是二层语义一等、三层硬件一等；
   - WSE 不适合简单照搬 CUDA / Ascend C 的全局内存 + kernel boundary 思路；
4. 文档没有因此变得冗长；
5. 主文档仍然围绕 WSE 算子语言新诉求展开。
