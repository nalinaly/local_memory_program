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

### 2.1 CUDA / GPU

CUDA / GPU 算子编程通常围绕 HBM / global memory、shared memory / register、thread block 内同步和 kernel boundary 组织。开发者需要关心 tiling、coalescing、occupancy、shared memory 使用和 block 内同步。

关键前提是：global memory 可以作为跨 block、跨 kernel、跨阶段的共享落点。split-K / split-KV 的 partial、临时 workspace 或中间结果，可以先写到 global memory，再由后续 kernel、runtime 或库逻辑 combine。

这不是能力高低的对照，而是抽象边界不同：CUDA 主要解决有 global memory 背景下的 tile compute 与 memory hierarchy 优化问题。

### 2.2 Ascend C / 传统昇腾 NPU

Ascend C / 传统昇腾 NPU 同样强调片上存储、tiling、copy/compute pipeline 和本地 buffer 管理。典型数据路径围绕：

```text
GM -> L1 / UB / LocalTensor -> compute -> GM
```

GM / HBM 类全局内存仍可作为跨阶段 workspace。复杂 partial combine 可以通过 GM、runtime 或多 kernel 边界组织。

因此，Ascend C 的显式 copy/compute pipeline 经验对 WSE 的本核 `local DRAM -> L1` 路径有参考价值，但不能直接覆盖 WSE 的跨核 NoC movement、partial 到达、online merge 和 event-driven pipeline。

### 2.3 CUDA / Ascend C / WSE 对照表

| 维度 | CUDA / GPU | Ascend C / 传统昇腾 NPU | WSE |
|---|---|---|---|
| 核间共享内存假设 | 有 HBM / global memory | 有 GM / HBM 类全局内存 | 无核间共享 local DRAM |
| 临时 workspace | 可写 global memory | 可写 GM | 不能依赖核间共享 workspace |
| partial combine | 常通过 global workspace + 后续 kernel | 常通过 GM / runtime / 多 kernel | 必须在算子内部通过 NoC / collective / `reduction_state` 表达 |
| 数据搬运重点 | global memory <-> shared memory / register | GM <-> L1 / UB / LocalTensor | local DRAM <-> L1，以及 L1 <-> remote L1 / NoC collective |
| 通信表达 | 多数 kernel 内不显式表达跨 block 通信 | 主要是核内流水和 GM 访问 | NoC collective / `write_notify` / `on_arrive` 必须进入 IR |
| 同步模型 | block 内同步强，block 间多依赖 global memory / kernel boundary | 核内 pipeline 同步强，跨核多依赖 GM / runtime 边界 | counter、slot、epoch、source tag、on-arrive pipeline |
| 编译目标 | tile compute + memory hierarchy + occupancy | tiling + copy/compute pipeline | placement + movement + reduction_state + NoC lowering + elastic prefetch |

WSE 的 local DRAM 是每核私有，不能作为所有核共享的 global workspace。跨核数据交换必须通过远端 L1 写入、硬化 collective 或 event/notify 机制完成。

因此，WSE 的 `cc.allgather`、`cc.broadcast`、`cc.multicast`、`cc.reduce` 在 DDF 层 IR 中是语义一等公民；在 HW 层 IR 中应能 lowering 到 `hw.noc.allgather`、`hw.noc.broadcast`、`hw.noc.multicast`、`hw.noc.reduce` 或 runtime ABI hook，而不是默认展开为普通 load/store 或点对点 send/recv 循环。

### 2.4 CUDA / Ascend C 中的全局 layout transform 与 WSE 的差异

在 CUDA / Ascend C 中，transpose、tensor broadcast、reshape 这类 layout 或 shape 变换，即使涉及跨 block 或跨 AI Core 的数据重排，也通常可以借助 GM / global memory 作为中转。一个 kernel 可以写出新的 layout，后续 kernel 再读取新的 layout。

WSE 的 local DRAM 是每核私有的，不构成核间共享 workspace。因此，任何会改变元素 owner core 的 layout transform 都不能被隐藏为普通 tensor op，而必须显式进入 movement IR。这个差异是 WSE 必须区分 Alg 层 tensor 语义、DDF 层 distributed movement 语义和 HW 层硬件 NoC 指令的原因之一。

### 2.5 Collective lowerability 与地址规律

在 CUDA / Ascend C 中，地址不规则通常首先是访存效率问题：kernel 可以从 GM / global memory 做 irregular read，再把规则或不规则结果写回 GM；后续 kernel 再从 GM 读取新的 layout。

在 WSE 中，local DRAM 是每核私有的，不构成跨核共享 workspace。远端 core 不能直接随机读取本 core 的 local DRAM。跨核 movement 主要依赖 NoC collective、multicast、allgather、alltoall 或 `write_notify`。因此，地址不规则不仅是性能问题，还可能成为 NoC collective lowerability 问题。

这也是 DDF 层必须显式携带 layout / tiling / address-pattern 描述的原因。后续需要进一步明确各类硬化 collective 对 src/dst layout、alignment、payload、core group 和 topology 的要求，并把这些要求反馈到 DDF verifier 与 cost model。

### 2.6 Groq

Groq 的关键对照点是纯 SRAM 和更强的静态可调度性。没有 WSE 这样的 per-core local DRAM S0 路径，编译器更容易把片上数据流、时间表和同步做成接近 cycle-exact 的静态安排。

对 WSE 来说，Groq 的启发是：当没有 local DRAM 波动时，静态数据流和空间编译更自然；但 WSE 引入 local DRAM 后，容量更大，同时也引入 DRAM load 波动、prefetch 深度、bank/layout 和 slack window 问题。WSE 不应默认采用全局 Groq 式 cycle-exact 模型，而应把 async prefetch、multibuffer 和 event-driven pipeline 放进 IR。

### 2.7 Cerebras

Cerebras 的对照点是 wafer-scale dataflow 和片上空间编排。原材料中的判断是：这类纯片上 / weight-streaming 机器在 decode 与 prefill 上的瓶颈与 WSE 不同，因为它没有 WSE 的 per-core local DRAM 容量泄压阀。

对 WSE 的启发不是复制 Cerebras 的用户界面，而是确认一个边界：当工作负载进入 prefill / 大激活区，S0 被复用摊薄，S1 / S2 会重新成为主导，WSE 需要像 SRAM/dataflow 机器一样把 fabric、ring、compute-shift 和 mesh-aware scheduling 作为一等约束。

### 2.8 Voxel

Voxel 与 WSE 属于更接近的一类硬件设想：per-core DRAM / SRAM / NoC 组合，用近核 DRAM 换容量。它的材料价值在于提醒 WSE 设计不能只写理想化的 `bytes / bandwidth`，还要面对 bank、row-buffer、tile-to-core mapping 和 NoC hop。

两者的软件视角不同：

| 维度 | Voxel | WSE 文档目标 |
|---|---|---|
| 角色 | 模拟器 / execution plan 描述 | 算子编程语言 / 编译栈 |
| 界面 | 显式 `compute` / `copy_data` / `sync` / collective | 用户层 placement + reduction_state，ddf IR 承接 movement |
| 同步 | 暴露 barrier / plan 级同步 | KPN 风格 counter / notify / verifier |
| 重点 | 评估 mapping 和硬件设计点 | 构造正确、可验证、可 lowering 的语言抽象 |

原材料还指出一个关键分叉：Voxel 讨论中远端 DRAM 可达时，tensor-to-bank / tile-to-core mapping 是一阶杠杆；WSE 假设 local DRAM 严格私有时，跨核只能通过 L1/NoC/collective，`reduction_state` 和 movement 语义成为主要杠杆。

### 2.9 WSE 的独特位置

WSE 处在 CUDA / Ascend C 与纯 SRAM dataflow 机器之间：

- 它不像 CUDA / Ascend C 那样有共享 global memory / GM 可以兜底 partial workspace；
- 它也不像 Groq / Cerebras 那样完全依赖片上 SRAM / 静态 dataflow；
- 它用 local DRAM 提供容量，但要求编译器显式管理 `local DRAM -> L1` 和 `L1 -> remote L1 / NoC collective` 两条路径；
- 它的语言核心不是更多 builtin op，而是 placement、movement、online state、event 和 prefetch 的组合。

## 3. Roadmap

### 3.1 Prefill

Prefill 离开 decode 的 batch=1 / reuse=1 regime。激活 M 轴变大后，权重被复用，S0 不再总是主导，瓶颈会转向 S1 compute 或 S2 NoC。

需要补充的能力：

1. Alg 层 DSL 把 batch / sequence 的 M 轴 placement 列为一等放置选择；
2. DDF 层增加或完善 `ddf.ring`，表达 nearest-neighbor ring / compute-shift；
3. verifier 对 ring 做有限轮展开检查，而不是把物理环直接判成死锁；
4. cost model 从 decode 的 S0-bound 模型切到 `max(S0, S1, S2)`，并识别 S2 上关键路径；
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
| quantization 位宽 | decode 纯权重路径对位宽敏感 | 把 sub-byte 权重、packed layout、dequant fusion 放入 cost model |
| MoE dynamic dispatch | 属于正交控制流 | 打通 `resident.lookup`、条件 prefetch、on-arrive 消费和 verifier |
| source-tagged allgather | 普通 counter 不表达来源 | 为 peer-segment stream 建 source id / segment id / epoch 规则 |
| reduction 语义档位 | 结合律不等于 bitwise 稳定 | 为 `strict_ordered` / `pairwise_tree` / `associative_reorderable` / `commutative_unordered` 建立 lowering 约束 |
| scan / prefix | 不属于当前 `finalize -> single result` 签名 | 设计 carry-and-emit operation，复用 reduction tree substrate |
| ring verifier | 物理拓扑有环 | 按 rounds 展开，检查双缓冲、有限轮数和 slot/epoch |
| mesh-aware tree | 小 payload reduce 是延迟约束 | 将 tree/ring/allgather 拓扑选择纳入 cost model |
| collective lowerability | 硬化 NoC collective 受地址规律约束 | 明确最小合法 `CollectiveDescriptor`、哪些 irregular pattern 可 pack/unpack、regular body + tail split 的 cost model、以及 `require_hw_collective / prefer_hw_collective / allow_fallback` 默认策略 |
| prefill V4 映射 | 参考实现不等于 WSE 方案 | 明确 ring 是 WSE 自做 prefill 的方案，不把它写成 V4 reference 已有能力 |
