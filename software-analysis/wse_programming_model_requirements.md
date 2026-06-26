# WSE-like NPU Programming Model Requirements

本文档用于整理一种新的 WSE-like 昇腾 NPU 架构下，对算子编程语言、DSL、IR 与编译器栈的新诉求。目标不是复刻 CUDA/Triton/Ascend C，而是从新的硬件形态出发，提炼适合单 token 低延迟推理的编程模型。

## 1. 目标与范围

项目目标：探索昇腾新的 Groq/Cerebras-like 芯片在算子编程语言上的新要求，尤其是在没有传统全局 HBM/L2、以每核 local DRAM 与 L1 显式搬运为核心的架构下，如何表达确定性权重计算、跨核通信、常驻权重、mega kernel fusion 与静态调度。

第一阶段优先级：

1. FFN 类确定性权重计算。
2. QKV projection、output projection 等 memory-bound 权重投影算子。
3. 非 FlashAttention 的 attention 周边算子，尤其是能与权重投影融合的部分。

第一阶段不重点考虑：

- token-level 动态 expert dispatch；
- top-k routing；
- sampling；
- 量化完整语义；
- 用户手写 core-to-core send/wait。

最终形态希望兼具两层特性：

- 用户层是 Python 化的分布式 Tensor DSL，简单表达 fused tensor program。
- 编译器 lowering 后是 persistent dataflow kernel IR，能够生成 MPMD per-core program、NoC collective、record/notify、异步 copy 与 L1 buffer 调度。

## 2. 硬件抽象前提

本文将以下硬件特性视为确定前提。

### 2.1 Core 与内存

每个 core 包含：

- 计算单元；
- L1；
- local DRAM，约 300MB；
- 数据搬运指令。

内存分为三类：

- **Batch memory**：外部 DRAM，仅作为算子输入/输出边界，不参与 kernel 内部计算过程。
- **L1**：全局编址，计算只能读写本 core L1；本 core 可通过 NoC write 写远端 L1。
- **Local DRAM**：每核私有，不支持核间直接访问，只能与本核 L1 显式 copy。

权重常驻 local DRAM。推理过程中 local DRAM 中的权重不迁移。每核 local DRAM 带宽独占且相同。

### 2.2 数据搬运与计算

数据搬运指令包括：

- `local_dram -> local_l1` 显式异步 copy；
- `local_l1 -> remote_l1` 显式异步 NoC write；
- `write_with_notify`，即远端 L1 写入并触发 notify。

计算指令只能写本核 L1。

`local_dram -> L1` copy 是异步的，可多 outstanding，并可与计算并发。`L1 -> NoC send/write` 也是异步的。NoC recv 本质上体现为目标侧 wait 行为：数据到达前目标 core 需要等待。

硬件不保证多个异步 copy / NoC write 的提交顺序。因此 DSL/IR 不能把顺序作为隐式假设，编译器必须显式建立依赖、插入 event 与 wait。

### 2.3 NoC 与同步

NoC 拓扑是 2D mesh/torus 类邻接拓扑。core-to-core 可以直接 send/write，但性能受物理距离影响，因此编程模型和 cost model 必须感知拓扑距离。

NoC 支持 collective 类硬件原语：

- broadcast；
- multicast；
- reduce 拓扑/聚合路径；
- gather。

其中 reduce 只表示通信拓扑 primitive，arithmetic add 仍由 core 计算资源完成。不假设 remote add 或 remote atomic add。

控制总线提供 record/notify 能力，具备：

- flag/event 语义；
- counter 语义；
- 组内通知；
- 全局广播通知。

全局 completion event 由芯片调度器提供，用于算子结束后通知外部调度系统。

### 2.4 Batch Memory 边界

Batch memory 可视为外部 DRAM。它只作为算子输入与输出，不参与算子内部中间计算。

Batch memory 到各 core 的 activation broadcast 是硬件原语，不需要边界 core 再做 multicast。

输出 activation 支持多 core 并行写回 batch memory 的不同地址 slice，从而避免额外 gather 后再单点写回。

## 3. 为什么旧模型不够

传统 GPU/NPU 编程模型往往默认存在共享的 global memory，例如 HBM 或全局 L2/HBM 层级：

- GPU H100：CudaCore/TensorCore -> L1/shared memory -> L2/HBM。
- 传统昇腾 NPU：VectorCore/CubeCore -> L1/UB -> L2/HBM。

这类模型适合把 global memory 当作跨 block/core 的稳定 rendezvous 点。算子之间可以通过 global memory 衔接，中间结果也可以在 global memory 中 materialize。

新的 WSE-like 架构则不同：

- 无传统全局 HBM/L2 作为计算过程中的中间衔接；
- 权重常驻每核 local DRAM；
- 计算只能发生在本核 L1；
- 跨核通信需要显式 NoC movement；
- 中间 activation 应尽量留在 L1 / NoC dataflow 中流动；
- fused kernel 之间不能依赖 global memory 做频繁落地。

因此，语言不能继续以 thread/block/global memory 为核心抽象，而应以以下对象为核心：

- resident weight shard；
- DTensor layout；
- explicit movement；
- NoC collective；
- fused dataflow；
- async pipeline；
- static verification；
- topology-aware cost model。

## 4. 编程模型总原则

### 4.1 用户层简单，编译器层强表达

用户不应手写：

- core-to-core send/wait；
- event dependency；
- L1 buffer 分配；
- per-core MPMD role；
- NoC route；
- double buffer / triple buffer 的细节。

用户应写：

- tensor program；
- fused kernel boundary；
- resident weight lookup；
- DTensor layout；
- tile size；
- packed weight layout；
- collective 语义；
- 少量性能 hint。

编译器负责：

- 生成 per-core MPMD program；
- 插入 record/notify/wait；
- 生成异步 copy / compute / NoC overlap；
- 分配 L1 buffer；
- 选择 collective algorithm；
- 验证 deadlock freedom；
- 基于 cost model 搜索调度。

### 4.2 两层语义

建议设计两层语义：

**用户层 DSL**

Python 化、Tensor 化，类似：

```python
@wse_kernel
def fused_ffn(x: BatchTensor, layer_expert_id: i32):
    x_l1 = x.broadcast(mesh)
    w_up, w_gate, w_down = Weight.lookup(layer_expert_id)
    y = fused_gated_ffn(x_l1, w_up, w_gate, w_down)
    y.store_slices(batch_memory)
```

用户看到的是逻辑 Tensor、DTensor、WeightShard、collective、fusion。

**中间 IR**

中间 IR 应表达：

- `matmul_tile`；
- `activation_tile`；
- `streaming_pipeline`；
- `dtensor_layout`；
- `collective`；
- `resident_weight_descriptor`；
- `async_copy`；
- `async_collective`；
- event dependency graph。

中间 IR 不应过早绑定具体硬件矩阵指令 shape。

**低层 IR**

低层 IR 负责绑定：

- 具体硬件 tile shape；
- L1 buffer slot；
- per-core program；
- NoC write_with_notify；
- record/notify；
- copy engine queue；
- local DRAM 地址；
- 全局 L1 地址。

## 5. 核心抽象

### 5.1 DTensor

需要类似 DTensor 的概念表达权重和中间 Tensor 的分布式属性。至少需要以下布局：

- `Replicated(mesh)`：activation broadcast 后每核有副本。
- `Shard(axis, mesh_dim)`：沿 channel 维度切分。
- `Partial(axis, reduce_axis)`：matmul 后的 partial sum。
- `Gathered(owner/group)`：最终 gather 或归约后的结果。

DTensor 不一定要对所有 storage 都一视同仁。第一阶段最关键的是表达 local DRAM 中的权重分布式特性。Batch memory 与 L1 都是全局编址，可以在 IR 层用全局地址处理；但为了验证 residency 和 movement，类型系统仍可包含 storage 信息：

```text
DTensor[shape, dtype, layout, storage]
```

其中 storage 可为：

- `BatchMemory`；
- `L1`；
- `LocalDRAM`。

### 5.2 Resident Weight Descriptor

权重在 local DRAM 中常驻，且由模型部署/离线 weight packer 预先放置。编译器在编译时知道每个 layer/expert 的地址表。

kernel 执行时输入 `layer_expert_id`，所有 core 在单次 kernel 内使用相同的 `layer_expert_id`。不同 expert / layer 的 shard pattern 同构，只是 base address 不同。

需要内置或关联一个 weight descriptor table：

```text
weight_descriptor[layer_expert_id][core_id] -> {
    local_dram_base,
    shape,
    stride,
    packed_weight_layout,
    shard_layout
}
```

第一阶段 descriptor 暂时只包括权重 metadata，不包括量化 scale table 等扩展 metadata。

### 5.3 Packed Weight Layout

local DRAM 中的权重按硬件友好的 packed layout 存放。packed layout 由模型部署/离线 weight packer 决定，而不是 kernel 编译器临时决定。

DSL/IR 需要表达 `packed_weight_layout`，用于：

- 验证 matmul tile 与权重 layout 匹配；
- 生成 local DRAM -> L1 copy；
- 生成 matmul_tile 的输入视图；
- 建立 cost model。

### 5.4 Collective

用户层只表达 collective 语义，不手排通信：

- `broadcast`；
- `multicast`；
- `gather`；
- `reduce`；
- `reduce_scatter` 可作为后续扩展；
- `allgather/allreduce` 第一阶段不作为 FFN 输出默认需求。

NoC collective 是异步的，可与 compute/copy overlap。用户不显式写 event；编译器 lowering 时插入依赖。

性能层允许提供 hint：

- `tree`；
- `ring`；
- `mesh_x_first`；
- `mesh_y_first`；
- `nearest_neighbor`;
- `fanout`；
- `reduce_owner`。

默认由编译器和 cost model 决定。

### 5.5 Fused Mega Kernel

语言必须支持 mega kernel。融合边界不应局限于单个 matmul，而应覆盖：

- QKV projection fused multi-output matmul；
- output projection；
- FFN up/gate projection；
- activation；
- FFN down projection；
- final gather/reduction；
- residual add；
- RMSNorm/LayerNorm 等非 attention 周边算子；
- 其他可与权重投影合并的 memory-bound 算子。

融合原则是“应融尽融”：只要中间结果不需要回到 batch memory，就应优先在一个 fused persistent kernel 中完成，减少 NoC 同步和 batch memory 边界开销。

## 6. FFN Mega Kernel 需求

FFN 是第一优先级 workload。典型目标是：

```text
x
  -> matmul_up_gate
  -> activation / gate
  -> matmul_down
  -> final gather / reduce
  -> batch memory store
```

### 6.1 单 token 低延迟

目标形态是单 token 低延迟，而不是大 batch 吞吐优先。因此 cost model 的第一目标是 latency，第二目标是 local DRAM 带宽利用率。

### 6.2 Weight Stationary

权重常驻 local DRAM。FFN 的并行切分应优先让所有 core 的 local DRAM 带宽都参与，而不是按 pipeline stage 导致部分 core 带宽闲置。

优先考虑：

- input channel shard；
- output channel shard；
- 二维 channel shard。

不优先考虑：

- layer pipeline stage 切分；
- 需要频繁跨核 allgather 中间大 Tensor 的切分。

### 6.3 Streaming Intermediate

`matmul_up_gate` 的 intermediate 不应完整 materialize 在 L1。目标是：

1. 从 local DRAM 异步搬运权重 tile 到 L1；
2. activation tile 已在 L1；
3. 执行 up/gate tile matmul；
4. 立即执行 activation/gating；
5. 立刻喂给 down projection 的 matmul_tile；
6. accumulate output partial；
7. 释放中间 buffer。

这要求 IR 能表达 streaming dataflow，而不是把每个 op 都 materialize 成完整中间 Tensor。

### 6.4 Down Projection 与 Reduction

如果 matmul1 沿 intermediate channel 切分，则 matmul2 会产生 output partial sum。由于不假设 remote add，sum 需要通过 core 计算资源完成。

默认语义应允许用户写：

```python
y_partial = matmul_tile(h_shard, w_down_shard)
y = gather_or_reduce(y_partial, axis="intermediate")
```

编译器根据 layout 和 cost model 选择：

- 每核独立完整 sum；
- reduce tree；
- gather 到 output owner core 后本地 add；
- output channel owner 分片写回。

第一阶段最终 output 不要求分布式保留给后续算子，而是所有 core 分别写 output 的不同 slice 到 batch memory，从而避免再多一次 copy。

## 7. QKV / Output Projection 需求

第二优先级是带大量权重预取、memory-bound 的 projection 类算子。

### 7.1 QKV Fused Multi-output Matmul

QKV projection 应表达为 fused multi-output matmul：

```python
q, k, v = fused_matmul_multi_output(x, W_qkv)
```

IR 应能表达：

- 多输出 Tensor；
- 共享输入 activation；
- 多组 resident weight shard；
- packed layout；
- output layout；
- 是否继续融合后续非 attention 算子。

### 7.2 Output Projection

Attention output projection 与后续 residual/RMSNorm 等算子应尽量融合。由于中间不依赖 batch memory 衔接，语言应允许跨 op mega fusion。

## 8. Memory 与同步语义

### 8.1 异步操作

以下操作都是异步：

- batch memory broadcast 到 L1；
- local DRAM -> L1 copy；
- L1 -> remote L1 NoC write；
- NoC collective；
- batch memory sliced store 可视为异步边界操作。

用户不显式写 event。编译器必须建立依赖图，确保：

- 数据 ready 后才能计算；
- remote write 完成后 notify 才可见；
- wait 返回后目标 core 读 L1 一定读到完整数据；
- 同一 buffer 不被过早复用；
- 多 outstanding copy/write 不因硬件乱序破坏语义。

### 8.2 高级同步抽象

用户层最多看到：

- `await tensor_ready`；
- `pipeline_stage`；
- `collective_done`；
- `kernel_done`。

底层 record/notify、counter、wait、barrier 由编译器生成。

### 8.3 Completion

最终 completion event 由芯片调度器的全局 event 能力支持。kernel 内部只需要确保所有 output slice store 完成，随后由调度器完成全局 completion。

## 9. MPMD 与 Per-core Program

架构原则上要求支持 MPMD。SPMD 优先级较低。

用户不写 per-core role。编译器根据 DTensor layout、topology、collective 和 cost model 自动生成不同 core program，例如：

- compute core；
- reduce owner；
- output slice writer；
- multicast participant；
- buffer relay；
- idle/polling core。

虽然用户层不暴露 MPMD，但 IR 必须能表达和验证 MPMD 程序。

## 10. 常驻权重与 Resident Set Planning

local DRAM 会常驻多层 FFN 权重或多个 expert。每一层或每一个 expert 都有对应的 `layer_expert_id`。

第一阶段权重布局由模型部署系统静态决定，并作为算子编译输入。后续可增强为编译器与部署器共同生成 weight placement plan。

语言/编译系统需要支持 resident set planning：

- 每个 core local DRAM 中常驻哪些 layer/expert；
- 每个 layer/expert 的 shard pattern；
- 每个 shard 的 packed layout；
- 每个 shard 的 local DRAM base address；
- 多 kernel / shape variant 对同一 resident set 的复用。

由于 `layer_expert_id` 单次 kernel 内全局一致，且 expert shard pattern 同构，kernel 可以通过 descriptor table 做 indexed lookup，不需要 token-level 动态 dispatch。

## 11. Shape 与 Kernel Variant

第一阶段优先静态 shape。可以为少数固定 batch/token tile 编译多个 kernel。

运行时 shape variant 优先由芯片调度器选择不同 kernel，而不是在 kernel 内做复杂动态分支。为了性能，也可支持一个 kernel 内少量 shape variant，但应作为次优路径。

## 12. Cost Model

Cost model 是必须产物，不是可选优化。

第一目标：

- 单 token latency。

第二目标：

- local DRAM 带宽利用率。

暂不纳入第一阶段 cost model：

- batch memory input broadcast；
- batch memory output store。

必须纳入：

- local DRAM -> L1 copy latency / bandwidth；
- L1 compute latency；
- NoC hop distance；
- NoC collective cost；
- record/notify/wait cost；
- L1 capacity pressure；
- streaming pipeline bubble；
- MPMD role imbalance；
- final gather/reduce cost；
- packed weight layout 对搬运和 compute 的影响。

建议支持 profile-guided tuning：同一个 DSL 程序可生成多个 schedule，实测后选择低延迟版本。

## 13. Compiler Responsibilities

编译器至少负责以下工作。

### 13.1 Layout Lowering

- 解析 DTensor layout；
- 读取部署系统提供的 weight descriptor；
- 建立 logical tensor 到 physical shard 的映射；
- 建立 per-core L1 global address allocation。

### 13.2 Dataflow Scheduling

- 生成 streaming matmul/activation/matmul pipeline；
- 选择 tile size；
- 规划 local DRAM -> L1 copy；
- 规划 NoC collective；
- overlap copy、compute、NoC；
- 选择 buffer reuse 策略。

用户层只表达 tile size。L1 bank、buffer slot、double buffer、triple buffer 由编译器决定。

### 13.3 MPMD Generation

- 生成 per-core program；
- 自动分配 core role；
- 插入 record/notify；
- 插入 wait；
- 处理 global completion；
- 保证不同 core program 的通信匹配。

### 13.4 Collective Lowering

NoC collective 是硬件原语。编译器需要根据 topology 和 cost model 选择 collective 使用方式，并在性能 hint 存在时尊重 hint。

### 13.5 Variant Selection

- 为不同固定 shape 生成多个 kernel；
- 支持调度器选择 variant；
- 可选支持少量 kernel 内 shape variant。

## 14. Verifier Requirements

由于存在 MPMD、异步 copy、NoC write、record/notify 和 collective，静态 verifier 是硬要求。

Verifier 至少需要证明：

- shape/layout 合法；
- DTensor shard 覆盖完整且不重叠；
- weight descriptor 与 packed layout 匹配；
- local DRAM 地址合法；
- L1 全局地址合法；
- L1 buffer 生命周期合法；
- copy/compute/NoC 依赖正确；
- event/wait 匹配；
- record/notify 可达；
- collective 参与者集合一致；
- 无 deadlock；
- batch memory 多 core 并行写地址不冲突；
- final completion 前所有 output slice store 已完成；
- tile size 不超过目标平台资源约束。

低层 escape hatch 可以存在，但不能让用户直接写 core-to-core send/wait。性能专家可写：

- tile size；
- collective hint；
- packed layout；
- fusion boundary；
- scheduling policy hint。

这些 hint 仍需经过 verifier。

## 15. API Sketch

以下只是表达方向，不是最终语法。

### 15.1 用户层

```python
@wse.fused_kernel(target="single_token")
def ffn_block(x: BatchTensor["hidden"], layer_expert_id: i32):
    x_rep = wse.broadcast(x, to="mesh")

    w = wse.resident_weights.lookup(
        table="ffn_weights",
        id=layer_expert_id,
        layout="packed_ffn_v1",
    )

    y = wse.gated_ffn(
        x_rep,
        w.up,
        w.gate,
        w.down,
        intermediate="streaming",
        output_layout="sharded_hidden",
    )

    wse.store_slices(y, to=x.output)
```

### 15.2 性能 hint 层

```python
@wse.schedule_hint(
    tile={"hidden": 256, "intermediate": 512},
    collective={"gather": "mesh_x_first_tree"},
    weight_stationary=True,
    intermediate_materialization=False,
)
def ffn_block(...):
    ...
```

### 15.3 中间 IR 概念

```text
%x = batch.broadcast -> DTensor[hidden, Replicated(mesh), L1]
%w1 = resident.lookup(layer_expert_id, up_gate) -> DTensor[..., Shard(...), LocalDRAM]

for tile in streaming_tiles:
    %w1_l1 = async_copy(%w1.tile, LocalDRAM -> L1)
    %h_tile = matmul_tile(%x, %w1_l1)
    %h_act = activation_tile(%h_tile)
    %w2_l1 = async_copy(%w_down.tile, LocalDRAM -> L1)
    %partial = matmul_tile(%h_act, %w2_l1)
    %y_tile = collective.gather_or_reduce(%partial)
    batch.store_slice(%y_tile)
```

## 16. Open Design Questions

还需要后续进一步确认的问题：

1. FP8 优先时，各类算子的 accumulator 类型如何由算法表达，并如何参与 verifier 与 cost model。
2. 量化 scale / zero point / group metadata 是否成为 Weight Descriptor 的一部分。
3. QKV projection 与后续 attention 前处理的最佳融合边界。
4. output projection 与 residual/RMSNorm 的融合规则。
5. NoC collective hint 的最小必要集合。
6. profile-guided tuning 的工具接口。
7. 部署系统与编译器如何共同管理 resident set planning。
8. 多 kernel 切换时，芯片调度器与 kernel descriptor 的接口。

## 17. 核心结论

新的 WSE-like NPU 需要的不是传统 GPU 风格 kernel language，而是一个以 resident weight、DTensor layout、explicit movement、async collective、static verification 和 topology-aware cost model 为核心的新 DSL/IR。

用户层应尽可能简单，表达 fused tensor program；编译器层必须足够强，能够生成 MPMD persistent dataflow kernel。核心矛盾是：硬件为了低延迟和高 local DRAM 带宽利用率，把数据移动和同步显式化了；语言必须把这些复杂性从用户手里收回来，交给 IR、编译器、verifier 和 cost model。

简洁地说，这个编程模型应当是：

```text
Distributed Tensor DSL on top,
Persistent Dataflow MPMD IR underneath.
```
