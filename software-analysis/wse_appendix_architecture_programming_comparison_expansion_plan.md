# WSE 附录第 2 章扩写执行计划：架构与编程模型对照补强

## 0. 本计划目的

本计划用于指导 Codex CLI 对当前文档：

```text
docs/wse_appendix_and_open_issues.md
```

进行一次**定点扩写**，重点是补强：

```text
## 2. 架构与编程模型对照
```

本轮修改的核心判断：

> 附录第 2 章是“补充说明”和“横向参照”，不需要像主文档那样高度精简。它应该详细解释 CUDA / Ascend C / Groq / Cerebras / Voxel / WSE 在硬件内存层次、编程入口、软件栈边界、算子开发能力上的差异。

尤其需要恢复并强化原始 `wse_local_memory_programming_model.md` 中关于 Groq / Cerebras 的关键内容：

```text
Groq / Cerebras 的高层入口本质上都是“导入已有算子图，然后 AOT 编译到硬件”；
GroqAPI / CSL 这类底层接口更像专家旁路；
它们并没有为普通 AI 算子开发者提供一个带内定义新 distributed operator 的方式；
WSE 的 Alg / DDF / HW 分层正是为了补这个中间空位。
```

---

## 1. 输入文件

Codex 执行时需要参考两个文件：

```text
docs/wse_appendix_and_open_issues.md
wse_local_memory_programming_model.md
```

如果仓库中原始文件路径不同，请以当前工作区里用户提供的原始 `wse_local_memory_programming_model.md` 为准。

### 1.1 主要修改目标

只主要修改：

```text
docs/wse_appendix_and_open_issues.md
```

### 1.2 可选同步

如果 README 或主文档中有对附录第 2 章的描述，可轻微同步一句：

```text
附录第 2 章提供 CUDA / Ascend C / Groq / Cerebras / Voxel / WSE 的硬件与编程模型对照。
```

但不要大改其他文档。

---

## 2. 本轮修改原则

### 2.1 这次不是继续精简

之前附录为了减少重复，压缩了第 2 章。但现在判断是：

```text
reduction_state 形式化部分可以简；
架构与编程模型对照部分应该详细。
```

因此本轮允许第 2 章扩写。

### 2.2 不要把附录改成主文档

第 2 章可以详细，但不要重复主文档的完整主线：

```text
local memory -> owner / placement -> movement / reduction_state -> DDF -> HW lowerability
```

这条主线在主文档已经讲过。附录第 2 章要回答的是另一个问题：

```text
为什么 CUDA / Ascend C / Groq / Cerebras / Voxel 已经存在，
WSE 仍然需要 Alg / DDF / HW 这种算子级分层？
```

### 2.3 对照维度必须包含“编程入口”

不要只写硬件差异。必须补充：

```text
高层入口
低层入口
普通 AI 开发者能否写新算子
placement / communication 由谁决定
调度模型
是否依赖已有算子集
```

### 2.4 保持术语一致

继续使用：

```text
Spec 数学规格层
Alg 算子算法语义层
DDF 分布式数据流层
HW 硬件映射层
```

继续避免使用“合同”作为核心术语。

推荐用：

```text
语义定义
数据流描述
可映射性约束
集合通信描述符
跨核数据移动计划
```

---

# Phase 1：重构第 2 章目录

## 3. 当前问题

当前第 2 章大致包含：

```text
2.1 CUDA / GPU
2.2 Ascend C / 传统昇腾 NPU
2.3 CUDA / Ascend C / WSE 对照表
2.4 CUDA / Ascend C 中的全局 layout transform 与 WSE 的差异
2.5 Collective lowerability 与地址规律
2.6 Groq
2.7 Cerebras
2.8 Voxel
2.9 WSE 的独特位置
```

问题是：

1. Groq / Cerebras 内容过短；
2. 高层图编译入口没有写清楚；
3. GroqAPI / CSL 专家旁路没有写清楚；
4. Voxel 的模拟器定位和对 WSE 的设计启发不够；
5. 缺少一张“编程入口”汇总表。

## 4. 建议新目录

请将第 2 章调整为：

```text
## 2. 架构与编程模型对照

### 2.0 对照维度：硬件内存层次 + 编程入口

### 2.1 CUDA / GPU：global memory 背景下的 kernel 编程

### 2.2 Ascend C / 传统昇腾 NPU：GM + 显式 copy/compute pipeline

### 2.3 Groq：纯 SRAM、全静态调度与 GroqFlow 图编译
#### 2.3.1 硬件与瓶颈
#### 2.3.2 高层入口：GroqFlow / groqit / ONNX 图编译
#### 2.3.3 低层入口：GroqAPI 专家旁路
#### 2.3.4 对 WSE 的启发与边界

### 2.4 Cerebras：wafer-scale dataflow、PyTorch/XLA appliance 与 CSL
#### 2.4.1 硬件与瓶颈
#### 2.4.2 高层入口：PyTorch / appliance mode / LazyTensor / CIRH / AOT
#### 2.4.3 低层入口：CSL 专家旁路
#### 2.4.4 对 WSE 的启发与边界

### 2.5 Groq / Cerebras 的共同点：导图编译，不在带内写新算子

### 2.6 Voxel：编译器感知模拟器与 per-core DRAM 设计空间

### 2.7 WSE 的独特位置：算子级语义定义 + DDF 派生分布式数据流

### 2.8 汇总对照表
```

如果觉得小标题过多，也可以保留二级标题，但内容必须覆盖上述点。

---

# Phase 2：新增 2.0 对照维度

## 5. 新增 2.0

在第 2 章开头新增：

```markdown
### 2.0 对照维度：硬件内存层次 + 编程入口

本节不只比较硬件内存层次，也比较“开发者如何编程”。原因是：同样是无全局 HBM 或强片上 dataflow 的架构，不同系统给 AI 开发者暴露的入口完全不同。

本节按两个维度对照：

1. **硬件维度**：是否有 global memory / GM / HBM，是否有 per-core local DRAM，跨核数据移动依赖什么路径，瓶颈是带宽、容量、NoC 还是静态调度；
2. **编程维度**：开发者是写 kernel、导入模型图、写专家级底层程序，还是在算子层声明 placement、stream axis、reduction_state 语义定义并由编译器派生分布式数据流。

这个对照用于说明 WSE 的位置：它既不是 CUDA / Ascend C 那种以 global memory 为兜底的 kernel 编程，也不是 Groq / Cerebras 那种高层主要导图编译的 appliance 模式；它需要一个面向新算子表达的中间层，让算子开发者定义 Alg 语义，由 DDF 派生 movement / collective / event / fallback。
```

---

# Phase 3：补强 CUDA / Ascend C

## 6. CUDA / GPU

保留当前内容，但可以补一句“能写新算子”的特点：

```markdown
CUDA 的优势是普通开发者可以直接写 kernel，从 thread/block、shared memory、register、global memory 出发定义新算子实现。其代价是跨 block / 跨 kernel 的中间状态通常依赖 global memory 或 kernel boundary 组织；编程模型并不需要在同一个算子 IR 中显式表达跨核 owner、remote L1 movement 或 event-driven merge。
```

## 7. Ascend C

保留当前内容，但补一句：

```markdown
Ascend C 与 WSE 在“显式搬运 + 本地 buffer + copy/compute pipeline”上有相似经验，但 Ascend C 的 GM / HBM 仍可作为跨阶段 workspace。WSE 则不能把 owner-changing layout transform 或 partial combine 隐式退回 GM，因此需要在 DDF 层显式表达 movement、collective 和 event。
```

不要扩写过长，CUDA / Ascend C 不是本轮重点。

---

# Phase 4：重点补强 Groq

## 8. 2.3 Groq：纯 SRAM、全静态调度与 GroqFlow 图编译

请从原始 `wse_local_memory_programming_model.md` 中恢复 Groq 对照的核心内容，但重写为附录语气。

### 8.1 2.3.1 硬件与瓶颈

应表达：

```text
Groq 与 WSE 同属无传统 HBM / global memory 的片上数据流机器；
但 Groq 是纯 SRAM 取舍，没有 WSE 这种每核私有 local DRAM S0 路径；
因此 Groq 的核心压力更多来自 SRAM 容量、片间 scale-out 和全静态调度，而不是 local DRAM -> L1 的流式带宽。
```

可写：

```markdown
Groq 的关键对照点不是“有没有 NoC”，而是“没有 WSE 这种 per-core local DRAM S0”。纯 SRAM 使访问延迟和带宽更确定，编译器更容易做全静态时间表；但容量成为硬墙，模型往往依赖 scale-out 和片间 fabric。
```

### 8.2 2.3.2 高层入口：GroqFlow / groqit / ONNX 图编译

必须补回高层入口细节。

建议写：

```markdown
Groq 面向 AI 开发者的高层入口是 GroqFlow / `groqit` 一类图编译方式。用户通常提供 PyTorch / ONNX / Keras / sklearn / XGBoost 等模型或图，给定示例输入和 shape 上界，由编译器完成图捕获、ONNX 转换、算子支持检查、优化、编译、assemble，并产出可调用的 GroqModel / IOP。

这一路径的关键特征是：用户导入的是由已支持算子组成的模型图，而不是在带内定义一个新的 distributed operator。placement、静态时序、数据搬运和资源排布主要由编译器完成。
```

如果原始文档中有 `groqit(model, inputs)`、ONNX、compile、assemble、IOP 等细节，请适量恢复，但不要粘贴过多命令细节。

### 8.3 2.3.3 低层入口：GroqAPI 专家旁路

应表达：

```markdown
Groq 也提供更低层的 GroqAPI / 类汇编式接口，允许专家手动组织静态调度、资源、数据路径和 op 排布。这一路径更接近硬件专家手排，而不是普通 AI 开发者在模型代码中自然定义新算子的主路径。
```

如果原始文档提到 VXM / MXM / MEM 资源、手动 static schedule，可简要恢复：

```text
手分 VXM / MXM / MEM 等资源，手动安排 op 和数据流。
```

### 8.4 2.3.4 对 WSE 的启发与边界

应表达：

```markdown
Groq 对 WSE 的启发是：当存储层次高度确定、SRAM 延迟可预测时，空间编译和静态调度可以非常强。但 WSE 多出 per-core local DRAM 后，容量更大，同时引入 DRAM load 波动、bank/layout、prefetch 深度和 slack window。WSE 不适合直接照搬 Groq 式全局 cycle-exact 模型，而需要 async prefetch、multibuffer、event-driven pipeline 和 DDF/HW 可映射性检查。
```

必须点出：

```text
Groq 高层导图编译；
WSE 目标是算子级语义定义 + DDF 派生分布式数据流。
```

---

# Phase 5：重点补强 Cerebras

## 9. 2.4 Cerebras：wafer-scale dataflow、PyTorch/XLA appliance 与 CSL

请从原始文档中恢复 Cerebras 对照的核心内容。

### 9.1 2.4.1 硬件与瓶颈

应表达：

```markdown
Cerebras 的对照点是 wafer-scale dataflow、巨量片上 SRAM / PE mesh，以及 weight streaming / MemoryX 等系统级方案。它的规模远大于本文假设的约 256 核 WSE，因此 topology、routing、placement 和 fabric pressure 是一阶问题。
```

不要写成和 WSE 同规模。

### 9.2 2.4.2 高层入口：PyTorch / appliance mode / LazyTensor / CIRH / AOT

必须补回高层入口细节。

建议写：

```markdown
Cerebras 面向 AI 用户的高层入口更接近 appliance mode：用户使用 PyTorch 或兼容框架表达模型，系统通过类似 XLA / LazyTensor 的方式捕获计算图，经过中间表示、优化和 AOT 编译后部署到 wafer-scale fabric。用户通常不直接控制每个 PE 的 placement、routing 或同步细节。
```

如果原始文档中提到：

```text
PyTorch-XLA
LazyTensor trace
CIRH
AOT compile
```

请适量恢复。

### 9.3 2.4.3 低层入口：CSL 专家旁路

应表达：

```markdown
Cerebras 也提供 CSL 这样的低层语言，可手写 per-PE / rectangular region / dataflow / color routing 等细节。CSL 更像专家级 HPC / kernel 旁路，不是普通 AI 开发者在 PyTorch 模型中自然定义新算子的主路径。
```

### 9.4 2.4.4 对 WSE 的启发与边界

应表达：

```markdown
Cerebras 对 WSE 的启发是 dataflow、placement 和 routing 需要由编译器统一管理；但 WSE 目标不是 wafer-scale appliance 图编译，也不要求用户手写每个 core 的 dataflow。WSE 更需要在算子层暴露 placement intent、stream axis、reduction_state 和 semantic tier，让 DDF 派生 movement / collective / event / fallback。
```

---

# Phase 6：新增 Groq / Cerebras 共同点

## 10. 2.5 Groq / Cerebras 的共同点：导图编译，不在带内写新算子

这是本轮最关键的一节。请新增或强化。

建议正文：

```markdown
### 2.5 Groq / Cerebras 的共同点：导图编译，不在带内写新算子

Groq 和 Cerebras 都提供高层 ML 框架入口，但这类入口本质上是“导入由已支持算子组成的计算图，然后由编译器 AOT 映射到硬件”。

- Groq 高层以 GroqFlow / `groqit` / ONNX 图编译为中心；
- Cerebras 高层以 PyTorch appliance / XLA-like trace / CIRH / AOT 编译为中心。

这类模式适合部署已有模型图，尤其适合编译器拥有完整硬件与图级调度控制权的场景。但它并不是一个面向普通 AI 算子开发者的“带内新算子定义语言”。

真正能够手写底层程序的 GroqAPI / CSL 更接近专家旁路：开发者需要理解硬件资源、PE / core 布局、数据流和同步细节。这与普通模型作者或算子作者希望表达的层次仍有距离。

因此，Groq / Cerebras 留出的空位是：

```text
高层图编译：
  用户导入已支持算子组成的模型图；
  编译器全权负责 placement / routing / scheduling。

低层专家旁路：
  用户直接手写接近硬件的数据流或静态调度。

缺少的中间层：
  用户在算子层定义 placement intent、stream axis、reduction_state 和 semantic tier；
  编译器从这些语义派生 DDF movement、collective、event pipeline 和 HW lowering。
```

WSE 的 Alg / DDF / HW 分层正是面向这个中间层：它既不要求用户手写每核通信脚本，也不假设所有新算子都能被已有图编译器自动识别。
```

这节要写得清楚，不要太短。

---

# Phase 7：补强 Voxel

## 11. 2.6 Voxel：编译器感知模拟器与 per-core DRAM 设计空间

当前 Voxel 可以适度扩写。重点不是产品编程入口，而是模拟器意义。

建议正文：

```markdown
### 2.6 Voxel：编译器感知模拟器与 per-core DRAM 设计空间

Voxel 与 Groq / Cerebras 不同，它不是已量产芯片或成熟产品软件栈，而是用于探索 3D-stacked AI chip 的编译器感知模拟器。它的价值在于把 per-core DRAM、NoC、bank mapping、row-buffer、tensor-to-bank mapping 和 core-group 协调作为可扫描变量，评估不同硬件设计点和映射策略。

从 WSE 视角看，Voxel 的重要性在于：它验证了 per-core DRAM + NoC 这类架构中，瓶颈往往不只是“总带宽”一个数字。row-buffer 冲突、tensor-to-bank 映射、NoC 争用、core-group 协调都会影响实际 performance。decode 可能主要受 DRAM 带宽限制，prefill 则更容易受到算力、NoC 和数据布局共同限制。

因此，Voxel 不应被当作一个与 Groq / Cerebras 同类的产品编程模型，而应被看作 WSE 后续设计空间探索的参照：哪些 layout / bank / prefetch / core grouping 选择会改变 DDF/HW lowering 的实际收益。
```

如果原始文档里有 Graphcore IPU 校准、prefill/decode、row-buffer/tensor-to-bank/NoC 争用等信息，可以适度恢复。

---

# Phase 8：新增 WSE 独特位置

## 12. 2.7 WSE 的独特位置

建议新增或重写：

```markdown
### 2.7 WSE 的独特位置：算子级语义定义 + DDF 派生分布式数据流

把 WSE 放在上述系统之间看，它的位置是：

```text
CUDA / Ascend C：
  用户可写 kernel，但有 GM / global memory 兜底；
  跨 block / 跨阶段 partial 与 layout transform 可依赖 global workspace。

Groq / Cerebras 高层：
  用户导入模型图；
  编译器对已支持算子做 AOT 图编译；
  新算子通常不在带内自然表达。

GroqAPI / CSL 低层：
  专家可手写接近硬件的数据流；
  但开发门槛高，不适合作为普通算子 DSL。

WSE 目标：
  在算子层允许用户定义 placement intent、stream axis、reduction_state 和 semantic tier；
  DDF 层派生 movement、collective、redistribute、event pipeline；
  HW 层根据 NoC collective、prefetch、buffer 和 fallback 完成映射。
```

因此，WSE 需要的不是又一个普通 kernel API，也不是完全托管的图编译 appliance，而是介于二者之间的算子级分布式语义表达。
```

---

# Phase 9：新增或扩写汇总对照表

## 13. 2.8 汇总对照表

请新增一张更完整的表，重点比较“编程入口”。

建议表格：

```markdown
### 2.8 汇总对照表

| 系统 | 硬件内存 / 数据流特征 | 高层入口 | 能否自然写新算子 | 低层入口 | placement / communication 由谁决定 | 调度模型 |
|---|---|---|---|---|---|---|
| CUDA / GPU | HBM / global memory + shared memory | CUDA kernel / library / framework op | 能，kernel 级 | PTX / SASS | 程序员 + 编译器 + runtime | 动态硬件调度 + kernel boundary |
| Ascend C / 传统昇腾 NPU | GM / HBM + L1 / UB / LocalTensor | Ascend C kernel / 框架 op | 能，kernel 级 | TIK / CCE / 后端 IR | 程序员 + 编译器 | 显式 copy/compute pipeline |
| Groq | 纯 SRAM，无 WSE 式 local DRAM S0 | GroqFlow / groqit / ONNX 图编译 | 高层基本依赖支持算子集 | GroqAPI | 高层由编译器；低层由专家 | cycle-exact static schedule |
| Cerebras | wafer-scale dataflow + SRAM / MemoryX | PyTorch appliance / XLA-like trace / AOT | 高层基本依赖支持算子集 | CSL | 高层由 appliance 编译器；低层由专家 | dataflow / AOT placement + routing |
| Voxel | per-core DRAM / NoC 的模拟器模型 | execution plan / simulator | 不是产品级算子入口 | 模拟器配置 | 研究者指定 mapping / compiler policy | 模拟执行与设计空间搜索 |
| WSE | per-core local DRAM + L1 + NoC collective | Alg DSL + DDF IR + HW lowering | 目标是能表达 distributed operator 语义 | HW / tile IR | 用户给语义与 placement intent，DDF 派生 movement，HW 完成映射 | event-driven pipeline + verifier / cost model |
```

这张表非常重要，请保留。

---

# Phase 10：与现有 2.3 / 2.4 / 2.5 内容的处理

## 14. 旧内容不要全部删除

当前第 2 章已有 CUDA / Ascend C / WSE 对照、layout transform、collective lowerability。这些内容可以保留，但要重新放置。

建议：

- CUDA / Ascend C 内容保留在 2.1 / 2.2；
- layout transform 与 collective lowerability 融入 CUDA / Ascend C / WSE 差异，或放入 2.7 WSE 独特位置；
- 不要让这些内容压过 Groq / Cerebras；
- 不要重复 IR 文档里的 CollectiveDescriptor 字段。

## 15. 避免重复主文档

如果第 2 章多次重复：

```text
local memory 私有化 -> owner / placement -> movement
```

只保留一次简短说明。附录第 2 章重点不是重讲主线，而是横向比较。

---

# Phase 11：一致性检查

## 16. grep 检查

执行：

```bash
grep -n "GroqFlow" docs/wse_appendix_and_open_issues.md || true
grep -n "groqit" docs/wse_appendix_and_open_issues.md || true
grep -n "ONNX" docs/wse_appendix_and_open_issues.md || true
grep -n "GroqAPI" docs/wse_appendix_and_open_issues.md || true
grep -n "PyTorch" docs/wse_appendix_and_open_issues.md || true
grep -n "XLA" docs/wse_appendix_and_open_issues.md || true
grep -n "LazyTensor" docs/wse_appendix_and_open_issues.md || true
grep -n "CIRH" docs/wse_appendix_and_open_issues.md || true
grep -n "CSL" docs/wse_appendix_and_open_issues.md || true
grep -n "Voxel" docs/wse_appendix_and_open_issues.md || true
```

这些关键词不需要全部大量出现，但 Groq / Cerebras / Voxel 的核心编程模型关键词应能搜到。

## 17. 术语检查

继续执行：

```bash
grep -n "合同" docs/wse_appendix_and_open_issues.md || true
grep -n "L1 语义" docs/wse_appendix_and_open_issues.md || true
grep -n "online_softmax" docs/wse_appendix_and_open_issues.md || true
```

期望：

- 不重新引入“合同”作为核心术语；
- 不使用 L1 指代语义层；
- 不把 online_softmax 当成 opaque DDF op。

## 18. 边界检查

人工检查：

1. Groq 是否写清高层 GroqFlow / groqit / ONNX 图编译；
2. GroqAPI 是否写成专家旁路，而不是普通带内算子 DSL；
3. Cerebras 是否写清 PyTorch / XLA-like / LazyTensor / CIRH / AOT；
4. CSL 是否写成专家旁路；
5. 是否写清 Groq / Cerebras 共同点：导图编译，不在带内写新算子；
6. 是否写清 WSE 的中间位置；
7. Voxel 是否写清“模拟器 / 设计空间探索”定位；
8. 是否避免把附录写成第二个主文档。

---

## 19. 不要做的事

Codex 执行时不要：

1. 不要大改主文档；
2. 不要改 IR 规范；
3. 不要把第 2 章继续压缩；
4. 不要只写硬件，不写编程入口；
5. 不要把 Groq / Cerebras 写成 WSE 的同类算子 DSL；
6. 不要把 GroqAPI / CSL 写成普通 AI 用户入口；
7. 不要把 Voxel 写成已量产芯片；
8. 不要复制原始文档中过长的 DeepSeek / FFN / Flash / ddf 细节；
9. 不要重复 CollectiveDescriptor 字段大全；
10. 不要重新引入“合同”术语；
11. 不要使用 L1 指代语义层。

---

## 20. 验收标准

完成后应满足：

1. `wse_appendix_and_open_issues.md` 第 2 章明显比当前版本更完整；
2. Groq 部分包含硬件瓶颈、高层 GroqFlow / groqit / ONNX 图编译、低层 GroqAPI、对 WSE 的启发；
3. Cerebras 部分包含硬件瓶颈、高层 PyTorch / XLA-like / LazyTensor / CIRH / AOT、低层 CSL、对 WSE 的启发；
4. 新增或强化 Groq / Cerebras 共同点：高层导图编译，不在带内写新算子；
5. Voxel 部分说明它是编译器感知模拟器，而不是产品级编程模型；
6. WSE 独特位置写清：算子级语义定义 + DDF 派生分布式数据流；
7. 新增汇总对照表，包含“高层入口 / 能否自然写新算子 / 低层入口 / placement communication 由谁决定 / 调度模型”等维度；
8. 没有把 appendix 变成第二个主文档；
9. 没有复制过多原始文档的实现细节；
10. 目录编号、交叉引用、表格格式正确。

---

## 21. Codex 输出要求

修改完成后，请 Codex 输出：

```text
1. 修改了哪些章节；
2. 第 2 章新目录；
3. 从原始 wse_local_memory_programming_model.md 恢复了哪些 Groq 内容；
4. 恢复了哪些 Cerebras 内容；
5. Voxel 部分如何补强；
6. WSE 独特位置如何说明；
7. 汇总表是否已加入；
8. grep 检查结果；
9. 是否还有不确定或需要人工核实的硬件 / 软件栈判断；
10. 提供 diff。
```

---

## 22. 给 Codex 的简短启动指令

可以直接对 Codex 说：

```text
请根据 `wse_appendix_architecture_programming_comparison_expansion_plan.md` 定点扩写 `docs/wse_appendix_and_open_issues.md` 的第 2 章。

核心目标：
1. 不再过度精简第 2 章；
2. 从原始 `wse_local_memory_programming_model.md` 恢复 Groq / Cerebras / Voxel 的架构与编程模型对照；
3. 写清 Groq 高层 GroqFlow / groqit / ONNX 图编译，低层 GroqAPI 是专家旁路；
4. 写清 Cerebras 高层 PyTorch / XLA-like / LazyTensor / CIRH / AOT，低层 CSL 是专家旁路；
5. 新增 Groq / Cerebras 共同点：高层导图编译，不在带内写新算子；
6. 写清 WSE 的中间位置：Alg 语义定义 + DDF 派生 movement / collective / event / fallback；
7. 新增一张包含高层入口、能否自然写新算子、低层入口、placement/communication 决策者、调度模型的汇总表。

不要大改其他文档，不要复制 DeepSeek / FFN / Flash / ddf 细节，不要把 appendix 写成第二个主文档。完成后输出修改说明、grep 检查结果和 diff。
```
