# WSE Local Memory 架构下的算子语言新诉求

## 定位

本文是 WSE 算子编程模型重构后的主文档，回答 `software-analysis/goal.txt` 的原始问题：在 local memory + NoC + event/notify 架构下，算子编程语言需要新增哪些一等表达能力。

主文档只保留核心结论、硬件事实、语言要求、三层分工、代表场景摘要和边界说明；完整 IR 规范、硬件 lowering、示例推导、`reduction_state` 形式化和架构长对照放到支撑文档。

本文所说“三层分工”指可执行编程栈：**Alg 算子算法语义层、DDF 分布式数据流层、HW 硬件映射层**。数学规格层只作为 reference semantics，用于说明目标结果，不作为可执行 IR 层。

## 0. 结论先行

WSE 算子语言的新要求，不是多几个内置 op，而是必须把 **placement、movement、online `reduction_state`、event-driven pipeline 和 elastic prefetch** 同时变成一等概念。

原因是 WSE 没有 GPU / NPU 式 global memory 作为 kernel 之间的 workspace。partial、状态、KV / 权重流、跨核合并、NoC collective 和同步事件都不能再隐含在运行时或全局内存里，而必须在语言 / IR 中显式表达。

本文的主线不是“给 WSE 增加一组通信 API”，而是：local memory 使跨核数据可见性不再由 global memory 隐式兜底，迫使算子语言显式表达 owner、placement、movement、partial/state merge 和 event pipeline；同时，硬化 NoC collective 又要求这些通信具备可验证的地址规律、payload 规律和 core group 规律。因此 WSE 算子语言必须同时包含 Alg 层语义定义、DDF 层分布式数据流描述和 HW 层可映射性约束。

这条因果链可以概括为：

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

更完整的公式是：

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

`map + reduction_state` 仍然是表达算子语义的核心抽象，但它不是完整答案。WSE 真正新增的压力来自 local DRAM、L1、NoC、event/notify 和硬化 collective 必须共同编译。

本文不是主张让算子作者手写通信脚本。Alg 层仍应表达算法语义、placement 意图和 `reduction_state` 数学语义；具体 allgather、broadcast、reduce、ring、slot、counter、fallback 由 DDF 层和编译器根据 placement、consumer demand 和 HW 可映射性约束推导。通信成为一等公民，不等于通信由用户手写。

这些概念的职责如下：

- `placement`：决定数据如何分布、哪根轴被 shard、哪里产生 partial。
- `map`：本核 tile compute，产生本地结果或 partial。
- `reduction_state`：定义 partial 如何在线、可重排、可合并。
- `movement`：表达跨核供数、广播、合并、环流和集合通信。
- `event-driven pipeline`：表达 `write_notify`、`on_arrive`、counter、slot、epoch 等同步事实。
- `elastic prefetch`：用 async prefetch、多缓冲和 slack window 吸收 local DRAM 波动。
- `verifier / cost model`：保证语义合法、容量安全、死锁安全和 overlap 可行。

本文边界：一期优先 decode、静态 shape 和确定性权重路径；暂不覆盖 token-level dynamic dispatch、MoE top-k routing、sampling 等数据依赖控制流。

## 1. 硬件事实与编程后果

### 1.1 与 GPU / NPU / Groq 的关键差异

GPU H100 和传统昇腾 NPU 都有 L2 / HBM 这类核间共享 global memory。算子之间可以把 partial 或 workspace 落到 HBM，再由后续 kernel 读取并 combine。

Groq 属于纯 SRAM 路线，没有 L2 / HBM。它依靠 SRAM 容量内的静态数据流和高度确定的延迟，更适合 cycle-exact 的全静态调度。

WSE 的关键事实不同：

- 每核有 L1，计算指令直接读写的是本核 L1。
- 所有核的 L1 通过 NoC 可跨核访问。
- 每核有私有 local DRAM，约 300MB，只能与本核 L1 互通，不能被远端核直接访问。
- `batch_memory` 是芯片对外 I/O 边界，不应被当作算子内部 global workspace。
- NoC 是类集合通信语义，不是完全无感知的 load/store 共享内存。
- 控制总线提供 event record / notify 能力。
- 数据搬运包括 local DRAM -> L1，以及本核 L1 -> 远端 L1。
- 计算指令只能写本核 L1。

### 1.2 与 CUDA / Ascend C 编程模型的关键差异

WSE 的新诉求不能简单理解为“把 CUDA 或 Ascend C 的算子编程模型搬到新的内存层次上”。CUDA 与 Ascend C 虽然也要求显式管理片上存储、tiling、搬运与计算流水，但它们通常仍然建立在一个重要前提上：存在核间可共享的 global memory / GM 作为跨 block、跨 kernel、跨阶段的数据落点。partial result、临时 workspace、跨 block combine、split-KV attention 的中间结果，都可以先写入 global memory / GM，再由后续 kernel 或 runtime 进行归并。

WSE 的关键差异在于：local DRAM 是每核私有的，不能作为核间共享 workspace；计算只能直接写本核 L1；跨核数据交换必须通过 NoC 写远端 L1、硬化 collective 或 event / notify 机制完成。因此，跨核 partial 的产生、搬运、到达、合并和消费，不能再隐藏在 global memory + 后续 kernel 的组合里，而必须进入算子语言和 IR 本身。

从数据搬运视角看，CUDA 主要围绕 global memory -> shared memory / register -> compute 组织优化；Ascend C 主要围绕 GM -> L1 / UB / LocalTensor -> compute -> GM 组织 tiling 与 copy / compute pipeline。WSE 则同时面对两条路径：local DRAM -> 本核 L1，以及本核 L1 -> 远端 L1 / NoC collective。后一条路径使 movement 不再只是普通 memory copy，而是分布式数据流与跨核同步问题。

与 CUDA / Ascend C 中常见的 load/store + memory hierarchy 优化不同，WSE 的 NoC 可能直接提供 broadcast、multicast、allgather、reduce 等硬化通信能力。因此，`cc.allgather` 在 DDF 层 IR 中应是语义一等公民；在 HW 层 IR 中也应能 lowering 到 `hw.noc.allgather`、`hw.noc.broadcast`、`hw.noc.multicast`、`hw.noc.reduce` 等硬件指令，而不是默认展开为普通 load/store 或点对点 send/recv 循环。

| 维度 | CUDA / GPU | Ascend C / 传统昇腾 NPU | WSE |
|---|---|---|---|
| 核间共享内存假设 | 有 HBM / global memory | 有 GM / HBM 类全局内存 | 无核间共享 local DRAM |
| 临时 workspace | 可写 global memory | 可写 GM | 不能依赖核间共享 workspace |
| 跨 block / 跨核 partial combine | 常通过 global workspace + 后续 kernel | 常通过 GM / runtime / 多 kernel | 必须在算子内部通过 NoC / collective / `reduction_state` 表达 |
| 数据搬运重点 | global memory ↔ shared memory / register | GM ↔ L1 / UB / LocalTensor | local DRAM ↔ L1，以及 L1 ↔ remote L1 |
| 通信表达 | kernel 内通常不显式表达跨 block 通信；跨 GPU 用 NCCL 等 | 主要是核内流水和 GM 访问，跨核 collective 不是普通算子 DSL 核心语义 | NoC collective / `write_notify` / `on_arrive` 必须是一等语义 |
| 同步模型 | block 内同步强，block 间依赖 global memory / kernel boundary | 核内 pipeline 同步强，跨核通常依赖 GM / runtime 边界 | 需要 event-driven 跨核流水：counter、epoch、slot、`on_arrive` |
| 编译目标 | tile compute + memory coalescing + occupancy | tiling + copy/compute pipeline + local memory 管理 | placement + movement + `reduction_state` + NoC lowering + elastic prefetch |

这不是否定 CUDA / Ascend C 的适用性，而是边界不同：CUDA / Ascend C 主要解决有 global memory / GM 背景下的 tile 编程与内存层次管理；WSE 进一步把跨核 NoC movement、partial 合并、event-driven pipeline 和 local DRAM 波动暴露为算子编译的一等问题。

### 1.3 直接编程后果

这些硬件事实推出几个语言层面的后果：

1. 不能依赖 GPU 式 global workspace。
2. partial 不能默认落到 GM 等下一个 kernel combine。
3. 跨核通信不能隐藏成普通内存访问。
4. 算子内部必须显式表达数据分布、归约状态、通信语义、同步事件、L1 residency、DRAM prefetch 与 buffering。

### 1.4 S0 / S1 / S2 三条流水

WSE 算子性能通常要同时看三条流水：

- S0：local DRAM -> L1，承载权重 / KV 流。
- S1：本核 tile compute。
- S2：L1 -> remote L1 / NoC collective，承载 partial 消解和跨核供数。

decode 下单 token 激活小，权重或 KV 流经常把瓶颈钉在 S0。语言和 IR 的目标不是把 S1 / S2 写成同步阶段，而是让计算和通信尽可能藏在 S0 的阴影下。这要求 `movement`、event 和 prefetch 都进入表达面。

## 2. 语言新要求

本章只列出语言必须具备的表达能力，完整 ddf IR 与 hardware lowering 规范见 [wse_ir_and_hardware_mapping.md](./wse_ir_and_hardware_mapping.md)。

### 2.1 memory space type

类型系统必须区分至少三类空间：

- `l1`：本核可计算的 SRAM，也是远端 NoC 写入的落点。
- `local_dram`：每核私有容量层，权重 / KV 常驻，但必须先 `load_dram` 或 `prefetch` 到 L1 才能计算。
- `batch_memory`：芯片对外 I/O 边界，不是算子内部的 global workspace。

计算只直接作用于本核 L1。local DRAM 进入计算路径必须经过 prefetch / load；远端 L1 的数据必须通过 movement / NoC collective 到达。

### 2.2 placement

语言必须表达：

- `shard(axis)`：沿某个逻辑轴分布存储。
- `replicate`：每核持有同一逻辑值。
- `partial(axis, op)`：沿某个被分布的归约轴产生未消解部分结果。

placement 决定数据如何分布，以及是否产生 partial。

placement propagation 还决定 shard 是否需要 `allgather`、broadcast 或 `multicast`。

partial 是否需要 `reduce` / merge，则由归约轴切分和 consumer 语义决定。placement 不只是逻辑切分，还必须能推导或约束 physical core group、local tile layout、remote receive layout、alignment、stride、packing 和 collective compatibility。

### 2.3 local map / tile compute

`map` 是本核 tile compute，不等于 placement。它可以作用在 sharded 或 replicated 数据上，也可能产生 partial。

例如 matmul 沿输出轴切分时，map 产生的是最终 shard；沿收缩轴切分时，map 产生的是 partial，需要后续 `reduction_state` 和 collective 消解。

### 2.4 reduction_state

`reduction_state` 把 full-axis reduction 改写成在线、恒定状态的归约：

`reduction_state` 的 `fields / init / update / merge / finalize` 是 Alg 算子算法语义层中的数学语义定义，不包含 NoC、core id、slot、counter、DMA 或 prefetch。DDF 层只实例化这个语义定义，不能从 opaque `softmax` / `attention` op 自动发明它。

```text
init() -> state
update(state, tile) -> state
merge(state, state) -> state
finalize(state) -> result
```

其中：

- `update` 的数学定义在 Alg 层；它通常被 DDF 层实例化为本核 stream update。
- `merge` 的数学定义也在 Alg 层；它通常被 DDF 层实例化为核内 tree、跨核 `cc.reduce`、ring merge 或 `on_arrive` merge。
- `finalize` 与 `merge` 正交：例如 `@attn_online_state` 的 `acc / l` 必须在全局 state 完成后做，不应塞进 `merge`。
- `sum` 是退化态：`merge` 是加法，`finalize` 可为空。
- `@attn_online_state` 是 attention 场景的满配态：state 包含 running max、sum 和 accumulator，`merge` 需要 rescale。

结合律 / 交换律不是普通注解，而是通信重排、树形拓扑和乱序到达是否合法的依据。第四章单独展开这个问题。

### 2.5 movement / NoC collective

WSE 需要把 movement 作为 DDF 层语义一等概念：

- `stream`：本核沿容量轴流式读取 local DRAM。
- `ring`：KV / 激活段沿核环流动。
- `reduce_tree` / `cc.reduce`：把 partial 或 reduction state 沿树合并。
- `cc.allgather`：把 shard 按消费者需求重组或复制。
- `cc.broadcast` / `cc.multicast`：把数据分发到 core group。
- `write_notify`：点对点 fallback 与事件通知底座。

这些 movement 可以 lowering 到 HW 层 NoC 硬件指令；不应默认降成普通 load/store 组合。

### 2.6 Shape/Layout Transform 的 owner-preserving 约束

在 WSE 上，`transpose`、`broadcast`、`reshape`、`expand`、`layout_cast` 等 shape/layout op 不能默认被视为全局重排。由于 WSE 没有核间共享 global memory workspace，普通 shape/layout op 只能在 owner-preserving 条件下作为本地变换：即变换前后每个元素的 owner core 不变。

如果一个 sharded tensor 的 shape/layout transform 会改变元素归属，例如 `[M,N] shard(M)` transpose 后要求得到 `[N,M] shard(N)`，或者 `[M,1] shard(M)` broadcast 后要求得到 replicated `[M,N]`，则它不再是普通 local transform，而必须显式表达为 `ddf.redistribute`、`cc.allgather`、`cc.broadcast`、`cc.multicast`、`cc.alltoall` 或 `cc.permute` 等 movement。若硬件 NoC collective 无法满足对应地址规律，verifier 应拒绝或要求改变 placement / layout。

因此，Alg 层 DSL 需要保留用户的逻辑 shape 语义，例如 `transpose`、tensor broadcast、`x + bias`；DDF 层 IR 需要根据 placement 判断该语义是否 owner-preserving，并在 owner-changing 时显式插入 movement；HW 层 IR 只负责执行 local tile transform 或 NoC collective，不应反向猜测高层 tensor 语义。

这条规则体现了 WSE 与 CUDA / Ascend C 的关键差异：在有 GM / global memory 的体系中，全局 transpose / broadcast 可以通过 workspace 或后续 kernel 兜底；在 WSE 中，owner-changing 的 shape/layout transform 必须进入 Alg 层语义与 DDF movement IR，不能隐藏在普通 load/store 或 local DRAM 访问中。

### 2.7 event-driven pipeline

DDF 层 IR 不能只有 `send` 和 `wait`。跨核流水需要表达：

- `write_notify`
- `on_arrive`
- counter
- epoch
- slot lifecycle
- source tag
- consume-as-arrived

默认同步模型不应是全局 barrier。接收方需要提前准备 slot / counter / epoch，数据到达后应能触发局部消费，而不是等待无关核。

### 2.8 elastic prefetch / multibuffer

local DRAM load 存在 row-buffer、bank、burst、对齐和 prefetch 粒度带来的波动。prefetch 的目的不是让每个 tile 在精确 cycle 到达，而是提前暴露请求、平滑波动、给 overlap 留 slack。

语言和 IR 需要表达：

- async prefetch
- double / triple buffer
- outstanding request
- slack window
- capacity-safe scheduling

### 2.9 verifier / cost model

Verifier 负责合法性，至少覆盖：

- L1 residency 和 no spill 约束。
- 禁止 full-axis materialization。
- `reduction_state` state 大小、结合律、交换律和 reduction 语义档位。
- placement 闭合：`partial` 当 dense 用前必须解析。
- slot / counter / epoch 配平。
- collective compatibility。
- prefetch buffer safety。

Cost model 负责选择策略，判断 `reduce`、`allgather`、broadcast、ring、硬化 collective 或 fallback 点对点是否能与 S0 / S1 overlap。

## 3. 核间通信的双重一等性：DDF 层是语义一等，HW 层是硬件一等

WSE 的核间通信不能被视为普通 load/store 的组合优化。由于硬件 NoC 提供类集合通信能力，并可能提供 broadcast / multicast / allgather / reduce 等硬化通路，编程语言必须在两个层级同时承认核间通信的一等地位。

### 3.1 DDF 层：语义一等

DDF 层 IR 中，通信 op 表达的是语义和依赖，而不是某个固定软件搬运循环：

- `cc.allgather`
- `cc.reduce`
- `cc.broadcast`
- `cc.multicast`
- `ddf.ring`
- `write_notify`
- `on_arrive`

它们回答的问题是：

- 需要什么通信。
- 通信服务于什么语义。
- 数据是否允许流式消费。
- 是否需要固定顺序。
- 是否允许乱序到达。
- 如何计数完成。
- 如何绑定 consumer。

例如 `cc.allgather` 在 DDF 层表示某个 sharded 激活需要按消费者需求重组或复制；它可以是 async 的，也可以被 lowering 成 bulk、tiled、ring 或 fallback p2p。

DDF 层也不能只停留在抽象 collective 名称。由于 HW 层的 NoC collective 往往要求规则地址、规则 payload、规则 core group 和可支持 topology，DDF 层必须携带或可推导 layout、tiling、owner mapping、src/dst slice pattern、alignment、semantic tier、lowering_policy 和 fallback_policy。换言之，DDF 是可验证、可 lowering 的分布式数据流描述，而不是简单的通信 API 列表。

### 3.2 HW 层：硬件一等

HW 层不重新决定通信语义，但必须能表达硬件 NoC 指令。DDF 层的 `allgather` 不应默认 lowering 成 load/store loop，而应优先映射到：

- NoC broadcast
- NoC multicast
- NoC allgather
- NoC reduce
- collective DMA
- runtime ABI hook

fallback 才使用 `write_notify` 点对点拼装。

错误分层是：

```text
DDF 层 allgather -> HW 层 load/store 循环
```

正确分层是：

```text
DDF 层 cc.allgather 表达语义与依赖
    -> cost model 选择 bulk-HW / ring / tiled multicast / fallback p2p
    -> HW 层映射到 NoC broadcast / multicast / collective DMA / runtime hook
```

HW 层可以有如下硬件 IR 表达面：

```mlir
hw.noc.broadcast %src, %dst, group=%row_group
hw.noc.multicast %src, %dst, group=%rect_group
hw.noc.allgather %src, %dst, group=%mesh_group
hw.noc.reduce %partial, %out, op=sum, group=%tree_group
hw.noc.wait %event
```

这些不是用户在 Alg 层手写的指令，也不是 DDF 层语义本身，而是 DDF 层 collective lowering 后选择的硬件实现。

## 4. WSE 编程语言的真实挑战：通信、同步与 DRAM 不确定性的共同编译

WSE 的新诉求不能简单概括为“把算子写成 `map + reduction_state`”。真正困难的是：在没有 global memory workspace 的前提下，编译器必须同时处理归约代数约束、NoC 硬化 collective、跨核流水同步，以及 local DRAM 波动。

### 4.1 挑战一：结合律是通信拓扑自由度的许可证

`reduction_state` 的结合律决定编译器能否改变 reduce topology。对 `sum reduction`，编译器可能选择固定顺序、两两树形、k-ary tree 或乱序到达后合并；这些选择的数值语义不同。

对 `allgather`，如果只是数据重组，通常可以允许乱序到达后按 offset 放置。但对 floating-point reduction，乱序相加会影响 bitwise 结果。因此语言需要语义档位：

| 语义档位 | 含义 | 编译器允许的通信策略 |
|---|---|---|
| `strict_ordered` | 固定顺序，bitwise 更稳定 | 固定 reduce order，不允许乱序合并 |
| `pairwise_tree` | 指定两两相加或固定树 | 可使用固定 tree，结果可复现 |
| `associative_reorderable` | 允许结合律重排 | 可选择不同 tree / k-ary tree |
| `commutative_unordered` | 允许乱序到达与合并 | 可使用 `on_arrive` / counter / unordered collective |

`pairwise_tree` 是 deterministic tree，不等同于 arbitrary associative reorder；它用于表达“允许树形相加，但要求固定树拓扑和可复现顺序”的场景。

Verifier 不能只检查 `merge` 是否存在，还要检查当前 lowering 是否违反该语义档位。

### 4.2 挑战二：硬化 collective 要求规则地址，通信必须由编译器给出

硬件 broadcast / multicast / allgather / reduce 通常需要规则地址和规则 core group。它可能要求：

- 源地址和目标地址按 block / tile 对齐。
- payload size 满足最小 burst 粒度。
- 源地址和目标地址具有规则 stride。
- core group 能描述成 row / column / rectangle / tree group。
- receive slot 生命周期静态可验证。
- local tile layout 与 remote receive layout 可描述。
- bank / alignment / packing 满足约束。

因此通信不能主要靠用户显式写 send / recv，也不能靠 HW 层临时拼 load/store。编译器必须从 placement、layout、consumer demand 和 `reduction_state` 中推导通信，并尽量整理成硬件 collective 可接受的地址描述符。

这反过来要求 placement 至少能携带或推导：

- logical shard axis
- physical core group
- local tile layout
- remote receive layout
- alignment
- stride
- packing
- collective compatibility

不满足硬化 collective 约束时，才 fallback 到点对点 `write_notify`。

### 4.3 挑战三：前同步推出后并发

高效核间流水需要接收方提前准备：

- buffer slot
- counter
- epoch
- source tag
- consumer fold semantics

这就是前同步。但如果数据到达后仍等待 barrier，通信延迟就无法被 compute 和 load_dram 掩盖。因此 WSE 还必须支持后并发：

- `on_arrive`
- `notify`
- consume-as-arrived
- local callback
- counter 到达触发

cycle-based schedule 可以作为硬化 collective 内部或局部路径的优化，但 WSE 的全局模型不应默认 Groq 式 cycle-exact。更稳妥的主模型是 event-driven `on_arrive` / `notify`。

### 4.4 挑战四：DRAM 波动使 cycle 对齐编译不可行

local DRAM 带来容量红利，也带来波动：

- row-buffer conflict
- bank conflict
- burst 粒度
- prefetch 对齐
- tensor-to-bank 映射
- 多 outstanding 请求之间的干扰

因此编译器不应承诺如下静态节拍：

```text
cycle 100: tile i 到 L1
cycle 104: compute i 开始
cycle 108: NoC send i 开始
cycle 112: remote consume i 开始
```

应改为基于以下机制的弹性流水：

- async prefetch
- double / triple buffer
- event completion
- slack window
- capacity-safe scheduling
- best-effort overlap

Cost model 应使用区间和裕量判断 overlap，而不是用固定单点 latency 做全局 cycle 表。prefetch 的目标是平滑 DRAM 波动、增加 overlap slack，不是把整层程序变成精确周期脚本。

## 5. 三层分工：Alg / DDF / HW

WSE 的语言栈分三层。三层的边界不是“高层有通信、低层没有通信”，而是：Alg 层表达算法和放置意图，DDF 层表达分布语义和事件依赖，HW 层承接本地 tile compute、DMA、prefetch 与硬件 NoC collective。

| 层级 | 负责什么 | 通信地位 |
|---|---|---|
| Alg 层 DSL | 算子语义定义：shape、placement intent、shard / replica / partial、`reduction_state`、semantic tier | 用户不直接写底层 `send/wait`，但 placement 会触发通信 |
| DDF 层 IR | 分布式数据流描述：movement、collective、redistribute、event、slot、counter、CollectiveDescriptor、MovementPlan | 通信是语义一等公民 |
| HW 层 IR | 可映射性约束与硬件映射：NoC collective 地址规律、payload、core group、alignment、DMA/prefetch、`write_notify` fallback | 通信是硬件一等公民 |

### 5.1 Alg 层 DSL：写算法语义，不写通信脚本

Alg 层面向算子作者。用户应表达：

- tensor 算法结构；
- 权重 placement 意图；
- 定义或引用 `reduction_state` 的数学语义定义，包括 `fields / init / update / merge / finalize / semantic tier`；
- 可选 schedule hint，例如 tile、fusion 边界、collective 倾向或流水深度。

用户不应手写底层 `send`、`wait`、`allgather` 或逐核程序。

`partial` 解析应由 placement propagation 和 `reduction_state` 推导出 `cc.reduce` / merge 路径。

shard movement 则由 consumer demand 和 cost model 推导出 `cc.allgather`、broadcast 等路径。

### 5.2 DDF 层 IR：表达分布和通信语义

DDF 层是 WSE 相对 GPU-style tile DSL 的核心增量。它显式表达：

- memory space：`l1`、`local_dram`、`batch_memory`；
- placement：`shard`、`replicate`、`partial`；
- movement：`stream`、`ring`、`cc.reduce`、`cc.allgather`、`cc.broadcast`、`cc.multicast`；
- event：`write_notify`、`on_arrive`、counter、slot、epoch、source tag；
- online `reduction_state` 的 `update`、`merge`、`finalize` 调用点。

DDF 层决定通信服务于什么语义，但不把所有通信过早降成某种点对点软件循环。完整规范见 [wse_ir_and_hardware_mapping.md](./wse_ir_and_hardware_mapping.md)。

在 CUDA / Ascend C 中，不规则 layout transform 常可借助 GM / global memory 中转；在 WSE 中，local DRAM 私有，跨核 movement 不能隐式退回共享 GM workspace，因此地址规律会成为 collective lowerability 的一等约束。这个约束反馈到 DDF 的 tiling、layout 和 movement plan，但不改变 Alg 层数学语义。

### 5.3 HW 层 IR：本地程序视角，但能发起硬件通信

HW 层仍然以每个 core 的本地程序为视角，但这个本地程序可以发起 DMA、prefetch、event wait 和 NoC collective 指令。它不重新推导 collective 的语义，但必须保留承接硬件 collective 的表达面。

因此 HW 层不能写成“只做单核 tile compute”。更准确的定位是：

```text
HW 层 = tile compute + local DRAM load/prefetch + L1 buffer 管理
       + NoC broadcast / multicast / allgather / reduce
       + event wait / runtime ABI hook
```

`allgather` 的例子最能说明边界：DDF 层 `cc.allgather` 表示 sharded 激活需要被消费者以某种方式重组；HW 层根据 cost model 和硬件能力选择 NoC allgather、broadcast / multicast、collective DMA、ring 或 fallback `write_notify`。它不应默认退化成普通 load/store 循环。

### 5.4 三层如何协作

一次典型 lowering 是：

```text
Alg 层：w2 选择 split-n，消费者需要完整 h
    -> placement propagation 推导需要 allgather
DDF 层：生成 cc.allgather，标注 group、axis、payload、consumer、epoch、slot
    -> cost model 选择 bulk hardware collective / ring / tiled multicast / fallback p2p
HW 层：发起 hw.noc.allgather 或 runtime ABI hook，并与 tile compute / prefetch 协作
```

这条链保留了三个关键事实：通信不是用户脚本，通信不是普通 load/store，通信也不是 HW 层重新发明的语义。

## 6. 三个代表场景摘要

三个场景只在主文档中做摘要，长推导放到 [wse_operator_examples.md](./wse_operator_examples.md)。

| 场景 | 放不下什么 | 切哪根轴 | 核心机制 | 证明的语言要求 |
|---|---|---|---|---|
| FFN | 权重 | k / n | placement + `sum` reduction + allgather / reduce | placement 会推出 collective |
| FlashAttention | 中间值 `QK^T` | softmax reduction axis | `@attn_online_state` + streaming | `reduction_state` 让 full-axis op 在线化 |
| Ring / KV shard | 输入 / KV cache | seqlen | movement + online state merge | movement 与 `on_arrive` 是一等语义 |

### 6.1 FFN：权重过大

decode 下激活小，权重是主要容量压力。FFN 的关键分叉是权重 placement：

- split-k：沿收缩轴切，map 产生 `partial`，末端需要 `cc.reduce`，`reduction_state` 是 `sum` 退化态。
- split-n：沿输出轴切，输出是 shard，本身不产生 sum partial。
  它可能把通信压力前移为输入激活的 `cc.allgather`，或要求 down projection 改写为 shard-aware consumer。

这个场景证明：用户不需要手写 `allgather` 或 `reduce`。

通信来自 placement、partial 解析和 shard consumer demand。

DDF 层分别出现 `cc.reduce` 与 `cc.allgather`，HW 层可以 lowering 到硬件 broadcast、multicast、allgather、reduce 或 fallback `write_notify`。

### 6.2 FlashAttention：中间值过大

FlashAttention 的问题是分数矩阵 `QK^T` 不能 materialize 到 L1。解决方式不是新增一个黑盒 attention op，而是沿 softmax 归约轴 streaming，并用 Alg 层显式定义的 `@attn_online_state` 维护 running max、sum 和 accumulator。

这个场景证明：`reduction_state` 让 full-axis op 在线化。`update` 处理每个 KV tile，`finalize` 做 `acc / l`；如果只是单核容量 streaming，可以没有跨核 `cc.*`。跨核 KV shard 的合并则属于第三个场景的分布 reduction。

### 6.3 Ring / KV shard：输入或 KV cache 过大

当 KV cache 或 Q/K/V 输入本身放不下单核时，seqlen 轴需要跨核分布。每核先对本地 KV 段运行与 FlashAttention 相同的 online update，再通过 movement 让其它段参与计算，或把各核 state 合并。

常见 topology 有两类：

- decode：query 复制，KV shard，各核形成局部 `(m,l,acc)` state 后走 `cc.reduce {state=@attn_online_state}` merge 树。
- prefill：Q 和 KV 都沿 seqlen shard，KV 段沿 ring 流动，每轮到达后对本核 Q 段做 online update。

这个场景证明：movement 不是 `reduction_state` 本身。ring 是供数拓扑，reduce tree 是合 state 拓扑；是否允许乱序 merge 取决于 `reduction_state` 的语义档位，跨核流水依赖 `on_arrive`、notify、slot 和 epoch。

## 7. Verifier 与 Cost Model

Verifier 与 cost model 分工不同：verifier 判断“是否合法”，cost model 判断“怎么更快”。完整规则见 [wse_ir_and_hardware_mapping.md](./wse_ir_and_hardware_mapping.md)。

### 7.1 Verifier：保证合法性和安全性

Verifier 至少需要覆盖以下规则：

- **L1 residency**：标为 `l1` 的激活、中间值和 `reduction_state` 不能 spill 到 `local_dram`，否则会和权重 / KV 抢 S0。
- **no full-axis materialization**：沿归约轴需要看完整轴的算子，不能先 materialize 整轴再计算；必须经 online `reduction_state`。
- **placement closure**：`partial<axis, op>` 当 dense / repl consumer 使用前，必须通过匹配的 `cc.reduce`、reduce-scatter 或合法 `reduction_state.merge` 路径解析；`shard<axis>` 若被需要 `repl` 的 consumer 使用，才通过 `cc.allgather`、broadcast / multicast 派生路径解析，或将 consumer 改写为 shard-aware。
- **reduction_state legality**：state 大小恒定；`merge` 的结合律、交换律和语义档位与 lowering 策略匹配；`finalize` 不破坏 `merge` 的可结合性。
- **collective compatibility**：placement、layout、alignment、stride、packing 和 core group 必须满足所选硬化 collective 的地址规律。
- **slot / counter / epoch 配平**：每个 wait 的 producer 数、slot 生命周期和 epoch 复用必须静态配平，防止旧事件污染新 token 或覆盖未消费数据。
- **dataflow 无非法环**：普通 reduce tree 必须无环；ring 这类有限轮 systolic 拓扑需要按轮展开后验证。
- **prefetch buffer safety**：double / triple buffer 的容量、生命周期和 outstanding request 数不能超过 L1 安全界限。

### 7.2 Cost model：选择 placement、movement 和 overlap 策略

Cost model 关注的是 S0 / S1 / S2 的包络，而不是单点 cycle 表：

```text
T_layer ~= max(S0: local_dram -> L1,
               S1: tile compute,
               S2: NoC movement / collective)
```

它需要判断：

- split-k 的 `reduce` 与 split-n 的 `allgather` 谁更划算；
- `cc.allgather` 走 bulk hardware collective、ring、tiled multicast 还是 fallback p2p；
- `cc.reduce` 走固定 tree、k-ary tree、mesh-aware tree 还是 unordered on-arrive；
- communication payload 是否足够大，值得切成流式 peer segment；
- prefetch 粒度和 buffer 深度能否覆盖 local DRAM 波动；
- S2 是否能藏在 S0 或 S1 之下，不能时是否需要换 placement / topology。

### 7.3 verifier 与 cost model 的边界

Verifier 不能为了性能改变语义；cost model 不能选择 verifier 不允许的 lowering。例如：

- `strict_ordered` reduction 不能被 cost model 改成 unordered on-arrive。
- 不满足硬件 allgather 地址规律时，cost model 只能选择 fallback 或其它合法 topology。
- L1 容量不足时，cost model 不能靠隐式 spill 解决，只能调整 tile、buffer depth、placement 或 fusion 边界。

## 8. 一期范围与后续扩展

一期目标是先把 decode、静态 shape 和确定性权重路径讲清楚。非一期内容放到 [wse_appendix_and_open_issues.md](./wse_appendix_and_open_issues.md)。

### 8.1 一期范围

一期优先覆盖：

- FFN 确定性权重计算；
- QKV / output projection；
- 非 FlashAttention 的 attention 周边；
- decode 下权重 / KV 常驻 local DRAM；
- 静态 shape；
- placement propagation；
- online `reduction_state`；
- movement / NoC collective；
- event-driven pipeline；
- elastic prefetch / multibuffer。

### 8.2 暂不覆盖

一期不覆盖或只保留边界说明：

- token-level dynamic dispatch；
- MoE top-k routing；
- sampling；
- 数据依赖的不规则地址集合选择；
- 完整 prefill 优化空间；
- 动态 shape；
- 跨 token 的复杂运行时调度策略。

这些问题不是不重要，而是与本文主线正交：它们主要引入数据依赖控制流和动态 dispatch，而本文先处理 local memory + NoC + online reduction + event pipeline 这条确定性算子路径。

### 8.3 后续扩展方向

更多 IR 细节、示例推导和开放问题见以下支撑文档：

- [WSE ddf IR 与 Hardware Mapping](./wse_ir_and_hardware_mapping.md)
- [WSE 算子示例](./wse_operator_examples.md)
- [WSE 附录与开放问题](./wse_appendix_and_open_issues.md)
