# WSE 附录与开放问题

## 定位

本文承接主文档之外的支撑材料：`reduction_state` 形式化、架构与编程模型对照、roadmap 和开放问题。它不作为理解 [wse_operator_language_requirements.md](./wse_operator_language_requirements.md) 的前置阅读，也不重复“WSE 算子语言为什么需要 placement / movement / reduction_state / event / prefetch”的主线论证。

附录的职责是回答四类问题：

1. `reduction_state` 为什么能同时表达在线归约、跨核 merge 和 reduce tree 拓扑自由；
2. CUDA / Ascend C / Groq / Cerebras / Voxel 与 WSE 的关键差异在哪里；
3. prefill、MoE routing、dynamic dispatch 等后续扩展应放在哪个边界内；
4. 当前设计还有哪些需要继续验证的开放问题。

## 1. `reduction_state` 形式化补充

本节是形式化补充；主文档只使用其结论，不要求读者先读本节。`reduction_state` 的完整 schema、FlashAttention 的 `@attn_online_state` 语义定义和 verifier 规则见 [wse_ir_and_hardware_mapping.md](./wse_ir_and_hardware_mapping.md)。附录只保留它为什么成立、为什么能支撑 topology 选择，以及哪些边界不能越过。

### 1.1 online reduction monoid

`reduction_state` 可以理解为 online reduction monoid：它用恒定大小的 state 增量消费归约轴，并用可结合的 `merge` 支持树形、环形或事件驱动合并。

两个约束最关键：

- **online**：state 大小不随归约轴长度增长，不能 materialize 完整归约轴。
- **monoid**：`merge` 至少满足结合律，并有单位元；若声明可交换，编译器可进一步利用乱序到达。

它不是 attention 专用机制。`sum`、`@attn_online_state`、RMSNorm 的平方和都可以落在同一接口上，只是 state 字段、`merge` 和 `finalize` 不同。

### 1.2 `update / merge / finalize` 的形式化边界

`reduction_state` 至少包含 `init / update / merge / finalize` 四类 operation：

| operation | 语义角色 | 关键边界 |
|---|---|---|
| `init` | 生成单位元 state | 只定义数学初值 |
| `update` | 吃原始 tile，推进 state | 数学定义在 Alg 层；常被 DDF 层实例化为本核 stream update |
| `merge` | 合并两个已成形 state | 数学定义在 Alg 层；可被 DDF 层实例化为核内 tree、跨核 `cc.reduce`、ring 或 `on_arrive` merge |
| `finalize` | 产生最终结果 | 必须在完整 state 完成后执行，不能提前进入 partial merge |

`update / merge` 的区别是输入类型，不是“核内 / 核间”的硬绑定：`update` 吃原始 tile，`merge` 合并两个 state。核内和核间只是 lowering 位置。

### 1.3 `sum` 退化态与 `@attn_online_state` 满配态

`sum` 是最简单的退化态：

```text
state    = (sum)
init     = 0
update   = sum + tile_partial
merge    = sum_a + sum_b
finalize = identity
```

FFN split-k 的输出是 `partial<k,sum>`，dense 消费前必须经 `cc.reduce @sum` 解析。

`@attn_online_state` 是满配态，state 为 `(m, l, acc)`：`m` 是 running max，`l` 是 running sum，`acc` 是未归一化的 weighted output accumulator。它的完整 `update / merge / finalize` 语义定义见 IR/硬件映射文档。附录只强调两点：

1. `merge` 必须对两个 state 的 `m` 做 max 对齐，并对 `l/acc` 做 rescale 后合并；
2. `finalize = acc / l` 只能在全局 state 完成后做，不能提前塞进 `update` 或 `merge`，否则会用 partial 分母归一化并破坏可合并性。

### 1.4 结合律、交换律与 reduction 语义档位

`merge` 的语义档位是拓扑自由度和到达顺序自由度的许可证。IR 应保留四档：

| 语义档位 | 含义 | 编译器允许的通信策略 |
|---|---|---|
| `strict_ordered` | 固定顺序，偏向 bitwise 稳定 | 固定 reduce order，不允许乱序合并 |
| `pairwise_tree` | 指定确定性两两树形相加 | 可使用固定 tree，结果可复现 |
| `associative_reorderable` | 允许结合律重排，但不默认允许乱序 | 可选择不同 tree / k-ary tree |
| `commutative_unordered` | 允许结合律 + 交换律，允许乱序到达与合并 | 可使用 `on_arrive` / counter / unordered collective |

`pairwise_tree` 是 deterministic tree，不等同于 arbitrary associative reorder；它用于表达“允许树形相加，但要求固定树拓扑和可复现顺序”的场景。Verifier 检查合法性，cost model 选择拓扑。是否 bitwise deterministic 是语义约束，不应被后端隐式改变。

### 1.5 4 核 reduce tree 示例

以四核 `@attn_online_state` state 合并为例：

```text
c0 <- c1
c2 <- c3
c0 <- c2
c0 finalize
```

投影到每核后：

- `c1` 只计算本地 state，然后 `write_notify` 到 `c0`；
- `c3` 只计算本地 state，然后 `write_notify` 到 `c2`；
- `c2` 等 `c3` 的一个 state，执行一次 `merge`，再写给 `c0`；
- `c0` 等 `c1` 和 `c2` 两个入站 state，做两次 `merge`，最后 `finalize`。

这不是全员 barrier。每个 `wait(counter, N)` 只等待自己的直接 producer；无关核不参与。完成计数只说明“到了几个”，不提供 source identity；需要按来源消费的 allgather 还必须额外携带 source tag / segment id / epoch。

### 1.6 附录只保留的 verifier 边界

详细 verifier 规则见 [wse_ir_and_hardware_mapping.md](./wse_ir_and_hardware_mapping.md)。附录只保留三条形式化边界：

1. state 大小必须恒定，不能依赖归约轴长度；
2. `merge` 语义档位必须与拓扑、到达顺序和 deterministic 要求匹配；
3. `finalize` 不得提前进入 partial merge，`partial<axis,op>` 当 dense 用前必须经匹配的 `cc.reduce` 或合法解析路径。

## 2. 架构与编程模型对照

### 2.0 对照维度：硬件内存层次 + 编程入口

本节不只比较硬件内存层次，也比较“开发者如何编程”。原因是：同样是无全局 HBM 或强片上 dataflow 的架构，不同系统给 AI 开发者暴露的入口完全不同。

本节按两个维度对照：

1. **硬件维度**：是否有 global memory / GM / HBM，是否有 per-core local DRAM，跨核数据移动依赖什么路径，瓶颈是带宽、容量、NoC 还是静态调度；
2. **编程维度**：开发者是写 kernel、导入模型图、写专家级底层程序，还是在算子层声明 placement、stream axis、`reduction_state` 语义定义并由编译器派生分布式数据流。

这个对照用于说明 WSE 的位置：它既不是 CUDA / Ascend C 那种以 global memory 为兜底的 kernel 编程，也不是 Groq / Cerebras 那种高层主要导图编译的 appliance 模式；它需要一个面向新算子表达的中间层，让算子开发者定义 Alg 语义，由 DDF 派生 movement / collective / event / fallback。

### 2.1 CUDA / GPU：global memory 背景下的 kernel 编程

CUDA / GPU 算子编程通常围绕 HBM / global memory、shared memory / register、thread block 内同步和 kernel boundary 组织。开发者需要关心 tiling、coalescing、occupancy、shared memory 使用和 block 内同步。

关键前提是：global memory 可以作为跨 block、跨 kernel、跨阶段的共享落点。split-K / split-KV 的 partial、临时 workspace 或中间结果，可以先写到 global memory，再由后续 kernel、runtime 或库逻辑 combine。

CUDA 的优势是普通开发者可以直接写 kernel，从 thread / block、shared memory、register、global memory 出发定义新算子实现。其代价是跨 block / 跨 kernel 的中间状态通常依赖 global memory 或 kernel boundary 组织；编程模型并不需要在同一个算子 IR 中显式表达跨核 owner、remote L1 movement 或 event-driven merge。

这不是能力高低的对照，而是抽象边界不同：CUDA 主要解决有 global memory 背景下的 tile compute 与 memory hierarchy 优化问题。

### 2.2 Ascend C / 传统昇腾 NPU：GM + 显式 copy/compute pipeline

Ascend C / 传统昇腾 NPU 同样强调片上存储、tiling、copy/compute pipeline 和本地 buffer 管理。典型数据路径围绕：

```text
GM -> L1 / UB / LocalTensor -> compute -> GM
```

GM / HBM 类全局内存仍可作为跨阶段 workspace。复杂 partial combine 可以通过 GM、runtime 或多 kernel 边界组织。

Ascend C 与 WSE 在“显式搬运 + 本地 buffer + copy/compute pipeline”上有相似经验，但 Ascend C 的 GM / HBM 仍可作为跨阶段 workspace。WSE 则不能把 owner-changing layout transform 或 partial combine 隐式退回 GM，因此需要在 DDF 层显式表达 movement、collective 和 event。

### 2.3 Groq：纯 SRAM、全静态调度与 GroqFlow 图编译

#### 2.3.1 硬件与瓶颈

Groq 与 WSE 同属“无传统 HBM / global memory 兜底”的片上数据流机器，但 Groq 是纯 SRAM 取舍，没有 WSE 这种每核私有 local DRAM S0 路径。纯 SRAM 使访问延迟和带宽更确定，编译器更容易做全静态时间表；但容量成为硬墙，模型往往依赖 scale-out 和片间 fabric。

Groq 的关键对照点不是“有没有 NoC”，而是“没有 WSE 这种 per-core local DRAM S0”。因此 Groq 的核心压力更多来自 SRAM 容量、片间 scale-out 和全静态调度，而不是 `local DRAM -> L1` 的流式带宽与 prefetch 波动。

#### 2.3.2 高层入口：GroqFlow / groqit / ONNX 图编译

Groq 面向 AI 开发者的高层入口是 GroqFlow / `groqit` 一类图编译方式。用户通常提供 PyTorch / ONNX / Keras / sklearn / XGBoost 等模型或图，给定示例输入和 shape 上界，由编译器完成图捕获、ONNX 转换、算子支持检查、优化、编译、assemble，并产出可调用的 GroqModel / IOP。

这一路径的关键特征是：用户导入的是由已支持算子组成的模型图，而不是在带内定义一个新的 distributed operator。placement、静态时序、数据搬运、跨芯切分和资源排布主要由编译器完成。用户关心 shape、flag、模型图和部署约束；普通 AI 开发者通常不在这条路径里手写跨 core 数据流。

#### 2.3.3 低层入口：GroqAPI 专家旁路

Groq 也提供更低层的 GroqAPI / 类汇编式接口，允许专家手动组织静态调度、资源、数据路径和 op 排布。这一路径更接近硬件专家手排，而不是普通 AI 开发者在模型代码中自然定义新算子的主路径。

原始材料中特别强调，Groq 低层接口需要手分 VXM ALU、MXM plane、MEM 等资源，安排 producer-consumer 流式数据路径，并依赖确定性 ISA 与功能切片完成时间 × 空间二维调度。这种能力很强，但它是专家旁路，不是“普通算子作者声明新算子语义，编译器派生分布式数据流”的带内机制。

#### 2.3.4 对 WSE 的启发与边界

Groq 对 WSE 的启发是：当存储层次高度确定、SRAM 延迟可预测时，空间编译和静态调度可以非常强。但 WSE 多出 per-core local DRAM 后，容量更大，同时引入 DRAM load 波动、bank/layout、prefetch 深度和 slack window。WSE 不适合直接照搬 Groq 式全局 cycle-exact 模型，而需要 async prefetch、multibuffer、event-driven pipeline 和 DDF/HW 可映射性检查。

更重要的是编程入口不同：Groq 高层主要是导图编译，GroqAPI 是专家手排旁路；WSE 的目标是让算子作者在 Alg 层定义语义和 placement intent，由 DDF 派生 movement / collective / event / fallback。

Groq 相关来源：

- Groq LPU 架构 / SRAM / 带宽 / 无 HBM：https://groq.com/lpu-architecture
- Groq 3 约 500MB SRAM / 150TB/s 资料：https://www.spheron.network/blog/nvidia-groq-3-lpu-explained/
- GroqFlow 用户指南：https://github.com/groq/groqflow/blob/main/docs/user_guide.md
- GroqFlow 仓库：https://github.com/groq/groqflow
- Groq compiler 方案介绍：https://groq.com/meet-groq-compiler-solutions-for-a-symbiotic-software-hardware-ecosystem/
- Groq TSP / LPU 架构详解：https://blog.codingconfessions.com/p/groq-lpu-design
- Groq TSP ISCA 2020 论文：https://groq.com/groq-isca-paper-2020/

### 2.4 Cerebras：wafer-scale dataflow、PyTorch/XLA appliance 与 CSL

#### 2.4.1 硬件与瓶颈

Cerebras 的对照点是 wafer-scale dataflow、巨量片上 SRAM / PE mesh，以及 weight streaming / MemoryX 等系统级方案。它的规模远大于本文假设的约 256 核 WSE，因此 topology、routing、placement 和 fabric pressure 是一阶问题。

与 WSE 的 per-core local DRAM 设计不同，Cerebras 更像一台 wafer-scale appliance：片上 dataflow、PE mesh、MemoryX / weight streaming、SwarmX 等系统部件共同承担模型部署和运行。它给 WSE 的参照价值主要在 dataflow、placement、routing 和 fabric 管理，而不是一比一复用编程模型。

#### 2.4.2 高层入口：PyTorch / appliance mode / LazyTensor / CIRH / AOT

Cerebras 面向 AI 用户的高层入口更接近 appliance mode：用户使用 PyTorch 或兼容框架表达模型，系统通过类似 XLA / LazyTensor 的方式捕获计算图，经过中间表示、优化和 AOT 编译后部署到 wafer-scale fabric。用户通常不直接控制每个 PE 的 placement、routing 或同步细节。

原始材料中把这条路径描述为 CSoft / `cerebras_pytorch` / `cstorch`：用户写普通 PyTorch，底层通过 PyTorch-XLA 风格后端、LazyTensor 整图 trace、CIRH、算子融合、多面体自动 kernel 生成、wafer placement 和 AOT 编译完成部署。常见模式包括 pipelined mode 与 weight streaming mode；前者更接近权重驻留 / layer 空间铺开，后者依赖 MemoryX 将权重逐层流入。

#### 2.4.3 低层入口：CSL 专家旁路

Cerebras 也提供 CSL 这样的低层语言，可手写 per-PE / rectangular region / dataflow / color routing 等细节。CSL 更像专家级 HPC / kernel 旁路，不是普通 AI 开发者在 PyTorch 模型中自然定义新算子的主路径。

CSL 的典型能力包括：把代码摆到 PE 矩形 region，声明 color / virtual channel 和 wavelet 路由，写 task 绑定到 color，使 wavelet 到达即触发本地计算，并通过 SDK runtime 装载和流数据。它提供很强的底层控制，但代价是 placement、routing、触发和 dataflow 都显式暴露给专家程序员。

#### 2.4.4 对 WSE 的启发与边界

Cerebras 对 WSE 的启发是 dataflow、placement 和 routing 需要由编译器统一管理；但 WSE 目标不是 wafer-scale appliance 图编译，也不要求用户手写每个 core 的 dataflow。WSE 更需要在算子层暴露 placement intent、stream axis、`reduction_state` 和 semantic tier，让 DDF 派生 movement / collective / event / fallback。

Cerebras 相关来源：

- Cerebras WSE-3 规格资料：https://www.tomshardware.com/tech-industry/artificial-intelligence/cerebras-launches-900000-core-125-petaflops-wafer-scale-processor-for-ai-theoretically-equivalent-to-about-62-nvidia-h100-gpus
- Cerebras Weight Streaming / MemoryX：https://www.cerebras.ai/blog/linear-scaling-made-possible-with-weight-streaming
- Cerebras CSoft 产品软件：https://www.cerebras.ai/product-software
- Cerebras SDK 文档：https://sdk.cerebras.ai/
- Cerebras CSL 上手文档：https://docs.alcf.anl.gov/ai-testbed/cerebras/csl/
- Cerebras Appliance Mode：https://www.cerebras.ai/blog/what-is-appliance-mode
- Cerebras PyTorch on WSE：https://www.cerebras.ai/blog/supporting-pytorch-on-the-cerebras-wafer-scale-engine

### 2.5 Groq / Cerebras 的共同点：导图编译，不在带内写新算子

Groq 与 Cerebras 的硬件路线不同：Groq 是纯 SRAM、全静态调度和片间 scale-out；Cerebras 是 wafer-scale PE mesh、dataflow 和 appliance / weight streaming 系统。但从普通 AI 开发者入口看，它们有一个共同点：高层入口主要是“导入已有算子图，然后 AOT 编译到硬件”。

Groq 高层以 GroqFlow / `groqit` / ONNX 图编译为中心，存在明确的算子支持检查；Cerebras 高层以 PyTorch / XLA-like / LazyTensor / CIRH / AOT 编译为中心。两者的普通 AI 用户都主要提交由已支持算子组成的模型图，而不是在带内定义一个新的 distributed operator。

真正能手写底层行为的入口分别是 GroqAPI 和 CSL，但它们都更接近专家旁路：前者手排静态资源和数据流，后者手写 per-PE dataflow、routing 和 task 触发。它们说明硬件可控性存在，但不等于普通算子作者拥有一种声明式、可验证、可 lowering 的新算子语言。

这正是 WSE 文档中 Alg / DDF / HW 分层要补的位置：既不把所有分布式细节都交给高层图编译器隐藏，也不要求用户手写每个 core 的低层 dataflow，而是让算子作者表达 Alg 语义定义和 placement intent，由 DDF 派生可验证的分布式数据流。

### 2.6 Voxel：编译器感知模拟器与 per-core DRAM 设计空间

Voxel 与 WSE 属于更接近的一类硬件设想：per-core DRAM / SRAM / NoC 组合，用近核 DRAM 换容量。它的材料价值在于提醒 WSE 设计不能只写理想化的 `bytes / bandwidth`，还要面对 bank、row-buffer、tile-to-core mapping 和 NoC hop。

更准确地说，Voxel 是面向 3D-stacked AI chip 的编译器感知模拟器，而不是真正给普通 AI 开发者使用的算子语言。它把 per-core local DRAM、per-core SRAM、NoC、tensor-to-bank mapping、tile-to-core mapping 和通信模式作为可扫的设计空间，用来评估怎样的硬件 / execution plan 更有效。

两者的软件视角不同：

| 维度 | Voxel | WSE 文档目标 |
|---|---|---|
| 角色 | 模拟器 / execution plan 描述 | 算子编程语言 / 编译栈 |
| 界面 | 显式 `compute` / `copy_data` / `sync` / collective | 用户层 placement + reduction_state，ddf IR 承接 movement |
| 同步 | 暴露 barrier / plan 级同步 | KPN 风格 counter / notify / verifier |
| 重点 | 评估 mapping 和硬件设计点 | 构造正确、可验证、可 lowering 的语言抽象 |

原材料还指出一个关键分叉：Voxel 讨论中远端 DRAM 可达时，tensor-to-bank / tile-to-core mapping 是一阶杠杆；WSE 假设 local DRAM 严格私有时，跨核只能通过 L1/NoC/collective，`reduction_state` 和 movement 语义成为主要杠杆。

可以概括为：Voxel 更像是在问“同一张图如何映射到 per-core DRAM / bank / NoC 上最优”；WSE 更像是在问“无共享 DRAM 兜底时，算子语言如何显式表达 owner、movement 和可合并 state”。前者重心在 mapping 设计空间，后者重心在归约代数、movement 和 state merge 的语言边界。

因此，Voxel 对 WSE 的启发主要是 cost model 与硬件 realism：row-buffer 冲突、bank 并行、dimension-ordered tile-to-core mapping、NoC hop 和 core-group 协调都可能影响实际收益。它不替代 WSE 的 Alg / DDF / HW 分层，而是可作为验证 DDF plan 与 cost model 的参照。

Voxel 相关来源：

- Voxel 论文：arXiv:2604.26821

### 2.7 WSE 的独特位置：算子级语义定义 + DDF 派生分布式数据流

WSE 处在 CUDA / Ascend C 与纯 SRAM / wafer-scale dataflow 机器之间：

- 它不像 CUDA / Ascend C 那样有共享 global memory / GM 可以兜底 partial workspace；
- 它也不像 Groq / Cerebras 高层入口那样主要依赖导图编译与已支持算子集合；
- 它不希望把普通算子开发推到 GroqAPI / CSL 这种专家旁路；
- 它用 local DRAM 提供容量，但要求编译器显式管理 `local DRAM -> L1` 和 `L1 -> remote L1 / NoC collective` 两条路径；
- 它的语言核心不是更多 builtin op，而是 Alg 语义定义、placement intent、stream axis、`reduction_state`、semantic tier 与 DDF 派生的 movement / collective / event / fallback。

因此，WSE 的中间位置可以概括为：

```text
用户不手写每个 core 的程序；
用户也不只导入已支持算子图；
用户在 Alg 层表达新算子的语义定义和分布意图；
编译器在 DDF 层派生分布式数据流；
HW 层再判断硬化 collective、runtime hook 或 fallback。
```

### 2.8 汇总对照表

| 系统 / 模型 | 高层入口 | 能否自然写新算子 | 低层入口 | placement / communication 决策者 | 调度模型 |
|---|---|---|---|---|---|
| CUDA / GPU | CUDA kernel / library / framework op | 可以直接写 kernel，但跨 block / 跨 kernel 多依赖 global memory 组织 | PTX / SASS / vendor library | 程序员与 runtime / library 共同决定；跨 block 常经 global memory | kernel boundary + block 内同步 + memory hierarchy 优化 |
| Ascend C / 传统 NPU | CANN / Ascend C kernel / framework op | 可以写显式 tiling 与 copy/compute kernel | 更底层 runtime / intrinsic / kernel API | 程序员显式组织 GM / L1 / UB / LocalTensor 与 pipeline | 显式 copy/compute pipeline，跨阶段可依赖 GM |
| Groq | GroqFlow / `groqit` / ONNX 图编译 | 高层通常导入已支持算子图，不在带内写 distributed operator | GroqAPI 专家旁路 | 高层由编译器全包；低层由专家手排 VXM / MXM / MEM 等资源 | 纯 SRAM 下的 cycle-exact 全静态调度 |
| Cerebras 高层 | PyTorch / appliance mode / LazyTensor / CIRH / AOT | 高层主要导图编译，不自然在模型代码中定义新 distributed operator | 无需普通用户进入低层 | appliance / 编译器隐藏 placement、routing、同步细节 | wafer-scale dataflow + AOT 编译 |
| Cerebras 低层 | 不作为普通 AI 高层入口 | 可以写底层 dataflow，但属于专家 / HPC 旁路 | CSL + SDK Runtime | 程序员手定 PE region、color routing、task trigger | data-triggered wavelet / color routing |
| Voxel | 模拟器 execution plan 输入 | 不是面向普通算子作者的编程模型 | `compute` / `copy_data` / `sync` / collective plan | 上游编译器或研究者显式指定 mapping / movement | 用于设计空间探索的显式 plan / barrier 模型 |
| WSE 文档目标 | Alg 算子算法语义层 | 目标是自然表达新算子语义、placement intent、stream axis、`reduction_state` | HW 层 IR / runtime hook / fallback，不要求用户手写 | 用户给 Alg 语义与分布意图；DDF 派生 movement / collective / event / fallback；HW 层判断可映射性 | event-driven DDF + verifier + cost model + HW lowering |

## 3. Roadmap

### 3.1 Prefill

Prefill 离开 decode 的 batch=1 / reuse=1 regime。激活 M 轴变大后，权重 tile 会被多个 token 复用，单位 token 的 S0 成本被摊薄；此时性能判断应从“decode 常见 S0-bound”改为检查 S0 / S1 / S2 哪条在重叠后落在关键路径上，而不是继续假设 S0 一定主导。

换句话说，decode 中权重 / KV 流经常把关键路径压在 `local DRAM -> L1`；prefill 不是把瓶颈固定改写成 S1 或 S2，而是让 S1 compute、S2 NoC movement、tail reduce 或同步气泡更可能暴露出来。它也可能在某些 layout / batch / sequence / topology 下仍然是 S0-bound。这个 regime 更需要关注 placement、ring / multicast / allgather topology、event pipeline 和 S0/S1/S2 overlap，但 WSE 仍保留 local DRAM 作为容量泄压阀，不能简单照搬纯 SRAM 或 wafer-scale appliance 的调度模型。

需要补充的能力：

1. Alg 层 DSL 把 batch / sequence 的 M 轴 placement 列为一等放置选择；
2. DDF 层增加或完善 `ddf.ring`，表达 nearest-neighbor ring / compute-shift；
3. verifier 对 ring 做有限轮展开检查，而不是把物理环直接判成死锁；
4. cost model 从 decode 常见的 S0-bound 近似，扩展为估算 S0 / S1 / S2 的可重叠时间、fill / drain、tail 和同步气泡，并识别最终关键路径；
5. 长 seq attention 需要 ring / striped / zig-zag 负载均衡，避免 causal 三角形拖尾。

### 3.2 MoE top-k routing

MoE top-k routing 是数据依赖 dispatch，不是 `reduction_state` 本身。它决定运行期选择哪些 expert 权重和地址集合。

已有材料给出的方向是：

- expert 权重常驻或按部署期 placement shard；
- router 小算子产生 `repl` top-k；
- persistent kernel 用 `resident.lookup @expert[id]` 取得运行期 handle；
- 条件流式加载选中 expert 权重；
- 多个 expert 的 gated partial 可折进同一次 `cc.reduce @sum`。

一期可以先不实现完整动态 dispatch，但需要把它作为独立扩展点保留，避免把数据依赖 selection 误归入“三类本核 L1 容量溢出”。

### 3.3 Token-level dynamic dispatch

Serving 场景中，不同 token / sequence 的 prompt 长度、expert 选择、KV 访问集合可能不同。后续需要补充：

- 按 token 总数而不是序列数做负载均衡；
- 运行期条件分支对 prefetch window 的影响；
- `on_arrive` 与条件消费的 verifier 规则；
- source tag / epoch 在 persistent kernel 跨 token 复用 slot 时的闭合规则。

### 3.4 Sampling 与 scan

Sampling、top-p、prefix count、capacity routing 的 `cumsum` 属于 scan / carry-and-emit 形状。它与 `reduction_state` 共享 online carry，但输出不是最后一个 `finalize` 结果，而是每个位置都可能发射 running value。

因此 scan 不应强塞进当前 `reduction_state` 签名。它可以作为后续 dataflow operation 扩展，复用 up-sweep / down-sweep、stream carry 和 verifier 的一部分规则。

### 3.5 Mesh-aware scheduling

当前主线已经把 NoC collective 设为一等语义和硬件能力。后续 cost model 还需要把 mesh-aware 选择做实：

- reduce tree 边尽量映射到短路径；
- ring 选择最近邻顺序；
- allgather 根据 payload 和 regime 选择 bulk hardware collective、ring、tiled multicast 或 fallback；
- source-tagged allgather 的 producer 集合、segment id、epoch 必须与 consumer fold semantics 对齐。

### 3.6 DRAM realism 与 deployment layout

`S0 = bytes / BW` 只是第一阶模型。后续需要把 deployment layout 和 DRAM 现实引入 cost model：

- 权重应按 tile 遍历序做 packed / NZ-like layout；
- 并发消费的权重、scale / zero-point 元数据应避免 bank/page 冲突；
- KV / indexer cache 的动态访问需要单独建模；
- cost model 可把 S0 写成 `bytes / (BW * eta_region)`，用 `eta_region` 表示布局和访问效率。

## 4. Open Issues

| 问题 | 当前判断 | 需要补的工作 |
|---|---|---|
| 全模型是否常驻 local DRAM | weight-stationary 需要容量边界 | 建模 `batch_memory -> local_dram -> L1` 两级 S0，或明确多片 scale-out |
| decode 单 token 延迟 | 不能只看吞吐 S0 利用率 | 给 kernel 边界、reduce tail、小算子 glue 建气泡预算 |
| local DRAM bank / row-buffer realism | `bytes / BW` 只是第一阶模型 | 将 tensor-to-bank mapping、row-buffer 命中、page 冲突和 NoC hop 纳入 cost model |
| quantization 位宽与 packed layout | decode 纯权重路径对位宽和布局都敏感 | 把 sub-byte 权重、packed layout、scale / zero-point / fp8 metadata layout、dequant fusion 放入 memory space / layout type 与 cost model |
| MoE dynamic dispatch | 属于正交控制流 | 打通 `resident.lookup`、条件 prefetch、on-arrive 消费和 verifier |
| prefetch depth / ring order | prefetch 不是孤立带宽参数 | 结合 NoC topology、DRAM bank 行为和 slot 生命周期共同调优 |
| source-tagged allgather | 普通 counter 不表达来源 | 为 peer-segment stream 建 source id / segment id / epoch 规则 |
| reduction 语义档位 | 结合律不等于 bitwise 稳定 | 为 `strict_ordered` / `pairwise_tree` / `associative_reorderable` / `commutative_unordered` 建立 lowering 约束 |
| scan / prefix | 不属于当前 `finalize -> single result` 签名 | 设计 carry-and-emit operation，复用 reduction tree substrate |
| ring verifier | 物理拓扑有环 | 按 rounds 展开，检查双缓冲、有限轮数和 slot/epoch |
| mesh-aware tree | 小 payload reduce 是延迟约束 | 将 tree/ring/allgather 拓扑选择纳入 cost model |
| 集合通信可映射性 | 硬化 NoC collective 受地址规律约束 | 明确最小合法 `CollectiveDescriptor`、哪些 irregular pattern 可 pack/unpack、regular body + tail split 的 cost model、以及 `require_hw_collective / prefer_hw_collective / allow_fallback` 默认策略 |
| 硬件 collective 指令集 | 当前仍以可映射性约束建模 | 最终硬件 collective 指令集合确定后，回填 `CollectiveDescriptor` 的最小字段集和合法性规则 |
| prefill V4 映射 | 参考实现不等于 WSE 方案 | 明确 ring 是 WSE 自做 prefill 的方案，不把它写成 V4 reference 已有能力 |
