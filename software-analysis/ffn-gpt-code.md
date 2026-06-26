# FFN Three-layer Programming Language, Executable Sketch

本文基于 `wse_local_memory_programming_model.md`，把其中 FFN 的三层编程语言细化到“可执行规格”的程度。这里的“可执行”不是指今天可以直接喂给某个真实编译器，而是指：

- 用户 DSL 有明确语法、类型、输入输出与放置语义；
- 第二层 `ddf IR` 有明确 lowering 结果、依赖、counter、stream 与 collective；
- 第三层 tile IR 有明确单核 tile kernel 入口、buffer、循环与数据类型；
- 编译器能按本文规则生成 per-core role program，并由 verifier 检查正确性。

本文只聚焦 FFN 路径。默认目标是 decode、batch=1、single token、静态 shape、权重常驻每核 local DRAM、激活与中间值常驻 L1。

---

## 0. 固定问题形态

以 DeepSeek-like routed expert FFN 的一个 expert 为核心：

```text
x        : [D]              bf16/fp16, repl@L1
w1       : [D, I]           packed fp8, shard<n>@LocalDRAM
w3       : [D, I]           packed fp8, shard<n>@LocalDRAM
w2       : [I, D]           packed fp8, shard<k>@LocalDRAM

g        = x @ w1           [I]
u        = x @ w3           [I]
h        = silu(g) * u      [I]
ypartial = h @ w2           [D], partial over I shards
y        = reduce_sum(ypartial over cores) -> [D], repl@L1
```

推荐默认切法：

```text
w1/w3: split-n over I
  每核计算一段 h[I_p]，输出是 shard<inter>@L1。

w2: split-k over I
  每核用自己的 h[I_p] 和 w2[I_p, D] 计算完整 D 维 partial。
  末端做一次 cc.reduce(sum, out=repl)。
```

这对应文档里的策略 A：列并行 `up/gate` + 行并行 `down`。它避免对中间 `h` 做 allgather，只在末端搬小的 `D=7168` partial。

本文采用符号参数：

```text
P       = number of cores in mesh group, e.g. 256
D       = hidden size, e.g. 7168
I       = expert intermediate size, e.g. 3072
DT_ACC  = f32 unless algorithm says otherwise
DT_ACT  = bf16/fp16
DT_W    = fp8 first; int4/int8 are layout extensions
```

---

## 1. 第一层：用户 DSL

第一层面向算子作者。用户只表达算法、权重放置意图、融合边界与少量 schedule hint。用户不写：

- core-to-core send/wait；
- NoC route；
- counter/event；
- L1 buffer slot；
- per-core role program；
- allgather/allreduce。

### 1.1 DSL 类型

```python
from wse import kernel, Tensor, ResidentWeights, Schedule
from wse.layout import repl, shard
from wse.dtype import bf16, f16, f32, fp8_e4m3

D = 7168
I = 3072

Activation = Tensor[(D,), bf16, repl("mesh"), "l1"]
Output     = Tensor[(D,), bf16, repl("mesh"), "l1"]

FFNWeights = ResidentWeights[
    {
        "w1": Tensor[(D, I), fp8_e4m3, shard(axis="n", mesh_dim="x"), "ldram"],
        "w3": Tensor[(D, I), fp8_e4m3, shard(axis="n", mesh_dim="x"), "ldram"],
        "w2": Tensor[(I, D), fp8_e4m3, shard(axis="k", mesh_dim="x"), "ldram"],
    }
]
```

解释：

- `repl("mesh")`：每个 core 的 L1 里都有完整 `x[D]`。
- `shard(axis="n")`：矩阵输出列分片。用于 `w1/w3`，每核得到 `h` 的一段。
- `shard(axis="k")`：矩阵收缩轴分片。用于 `w2`，每核得到输出 partial。
- `"ldram"` 表示权重常驻每核 local DRAM。
- `"l1"` 表示激活、中间值、partial、输出都在 L1。

### 1.2 默认 FFN DSL

```python
@kernel.fused(name="ffn_splitk_default", target="single_token")
@Schedule(
    tile={
        "D": 256,
        "I": 128,
    },
    policy={
        "intermediate": "streaming",
        "weight_stationary": True,
        "down_projection": "split_k_reduce",
        "reduction_output": "repl",
    },
)
def ffn_splitk_default(
    x: Activation,
    weights: FFNWeights,
    layer_expert_id: int,
) -> Output:
    w = weights.lookup(layer_expert_id)

    # w1/w3 are split-n. h is shard<inter>, not materialized globally.
    g = matmul(x, w.w1)           # [I], shard<inter>@L1
    u = matmul(x, w.w3)           # [I], shard<inter>@L1
    h = silu(g) * u               # [I], shard<inter>@L1

    # w2 is split-k. Output is partial<D>, then compiler inserts cc.reduce(sum).
    y_partial = matmul(h, w.w2)   # [D], partial<inter,sum>@L1
    y = resolve(y_partial)        # compiler lowers to cc.reduce(sum, out=repl)
    return y
```

用户写 `resolve(y_partial)`，但不写 `allreduce`。更高层也可以省略 `resolve`，由返回类型 `Output = repl@L1` 自动触发。

### 1.3 MoE 但无 token-level dispatch 的版本

如果单次 kernel 已经确定要跑哪些 expert，且所有 core 使用同一组 `expert_id`，可以表达为：

```python
@kernel.fused(name="moe_ffn_selected", target="single_token")
def moe_ffn_selected(
    x: Activation,
    weights: FFNWeights,
    selected_experts: Tensor[(K,), "i32", repl("mesh"), "l1"],
    gate_weights: Tensor[(K,), bf16, repl("mesh"), "l1"],
) -> Output:
    acc = zeros((D,), dtype=f32, layout=repl("mesh"), storage="l1")

    for j in static_range(K):
        w = weights.lookup(selected_experts[j])
        g = matmul(x, w.w1)
        u = matmul(x, w.w3)
        h = silu(g) * u
        yp = matmul(h, w.w2) * gate_weights[j]  # still partial<D>
        acc = acc + yp                          # local partial accumulation

    return resolve(acc)                         # one final cc.reduce, not K reduces
```

一期如果不实现动态 expert dispatch，可以先把 `selected_experts` 视作 kernel 调度器已经给定的静态或准静态输入。重点是：多个 expert 的 partial 应在本核先累加，最后只做一次跨核 reduce。

### 1.4 用户层合法性规则

第一层 verifier 需要检查：

```text
1. x 必须是 repl@L1。
2. w1/w3 必须是 shard<n>@LocalDRAM。
3. w2 必须是 shard<k>@LocalDRAM。
4. matmul(x, w1/w3) 输出 shard<inter>@L1。
5. matmul(h, w2) 输出 partial<inter,sum>@L1。
6. partial 返回给需要 dense/repl 的消费者前必须 resolve。
7. h 不允许 spill 到 LocalDRAM。
8. 权重 lookup 只产生 wref，不产生数据搬运。
```

---

## 2. 第一层到第二层的 lowering 规则

### 2.1 Placement 传播

给定：

```text
x       : repl@L1
w1/w3   : shard<n=inter>@LocalDRAM
w2      : shard<k=inter>@LocalDRAM
```

传播规则：

```text
matmul(repl, shard<n>) -> shard<n>@L1
elementwise(shard<n>)  -> shard<n>@L1
matmul(shard<k>, shard<k>) -> partial<k,sum>@L1
resolve(partial<k,sum> -> repl) -> cc.reduce(sum, out=repl)
```

因此编译器自动生成：

```text
w1/w3 local stream -> local h shard
w2 local stream -> local y partial
y partial -> cc.reduce(sum) -> y repl
```

### 2.2 Per-core local ranges

部署期已经决定权重 shard。编译器读取 descriptor table：

```text
desc[layer_expert_id][core_id].w1 = {
    base_ldram,
    shape_global = [D, I],
    local_n_range = [i0, i1),
    packed_layout = "ffn_w1w3_fp8_v1",
}

desc[layer_expert_id][core_id].w2 = {
    base_ldram,
    shape_global = [I, D],
    local_k_range = [i0, i1),  # same I shard as w1/w3 local_n_range
    packed_layout = "ffn_w2_fp8_v1",
}
```

对每个 core：

```text
I_local = partition(I, core_id, P)
D_full  = [0, D)
```

如果 `I` 不能被 `P` 整除，partition 以 tile 为单位做静态 ragged：

```python
def partition_tiles(num_tiles: int, core_id: int, P: int):
    q, r = divmod(num_tiles, P)
    count = q + (1 if core_id < r else 0)
    start = core_id * q + min(core_id, r)
    return start, start + count
```

ragged 是部署期/编译期静态事实，不是运行期负载均衡。

---

## 3. 第二层：ddf IR，可执行版

第二层由编译器生成，算子作者通常不手写。它显式表达：

- resident weight lookup；
- local DRAM -> L1 async copy；
- per-core streaming loop；
- L1 accumulator；
- NoC reduce tree；
- completion counter；
- kernel completion。

### 3.1 ddf 类型

```mlir
!ddf.dtensor<shape, dtype, placement, storage>
!ddf.wref<shape, dtype, layout, local_range>
!ddf.l1buf<shape, dtype>
!ddf.counter
!ddf.token
```

FFN 输入输出：

```mlir
%x    : !ddf.dtensor<[7168], bf16, repl, l1>
%out  : !ddf.dtensor<[7168], bf16, repl, l1>
%leid : i32
```

### 3.2 ddf kernel 主体：策略 A，split-k down projection

下面是一个可执行语义版本。为了清晰，代码用一个 core 的视角写；编译器把它参数化实例化到每个 `core_id`。

```mlir
ddf.kernel.persistent @ffn_splitk_default(
    %x: !ddf.dtensor<[D], bf16, repl, l1>,
    %leid: i32
) -> !ddf.dtensor<[D], bf16, repl, l1> {

  %core = ddf.core_id()
  %mesh = ddf.mesh_id()

  // Compile-time resident descriptor lookup. Runtime only indexes by leid.
  %w1 = ddf.resident.lookup @ffn_w1[%leid, %core]
        : !ddf.wref<[D, I_local], fp8, packed="ffn_w1w3_fp8_v1">
  %w3 = ddf.resident.lookup @ffn_w3[%leid, %core]
        : !ddf.wref<[D, I_local], fp8, packed="ffn_w1w3_fp8_v1">
  %w2 = ddf.resident.lookup @ffn_w2[%leid, %core]
        : !ddf.wref<[I_local, D], fp8, packed="ffn_w2_fp8_v1">

  // L1 resident buffers.
  %yp      = ddf.l1.alloc [D], f32, role="partial_acc"
  %g_tile  = ddf.l1.alloc [TI], f32, role="gate_tile"
  %u_tile  = ddf.l1.alloc [TI], f32, role="up_tile"
  %h_tile  = ddf.l1.alloc [TI], bf16, role="inter_tile"
  %w1_tile = ddf.l1.alloc [D, TI], fp8, role="weight_w1", double_buffer=true
  %w3_tile = ddf.l1.alloc [D, TI], fp8, role="weight_w3", double_buffer=true
  %w2_tile = ddf.l1.alloc [TI, TD], fp8, role="weight_w2", double_buffer=true

  ddf.k.fill %yp, 0.0

  // Stream over this core's local intermediate shard.
  ddf.stream axis=inter, range=%w1.local_n_range, tile=TI {
  ^inter_tile(%it):

    // S0: load w1/w3 tile from local DRAM to L1.
    %c_w13 = ddf.counter.init 0
    %t_w1  = ddf.move.dram_to_l1 %w1[%it], %w1_tile, incr %c_w13
    %t_w3  = ddf.move.dram_to_l1 %w3[%it], %w3_tile, incr %c_w13
    ddf.wait %c_w13, 2

    // S1: single-token GEMV tiles.
    %g_tile = ddf.k.matmul %x, %w1_tile
              {kind="gemv", acc_dtype=f32, out_dtype=f32}
    %u_tile = ddf.k.matmul %x, %w3_tile
              {kind="gemv", acc_dtype=f32, out_dtype=f32}
    %h_tile = ddf.k.mul (ddf.k.silu %g_tile), %u_tile
              {out_dtype=bf16}

    // Consume h_tile immediately. Do not materialize full h[I_local].
    ddf.stream axis=hidden, range=[0, D), tile=TD {
    ^hidden_tile(%dt):
      %c_w2 = ddf.counter.init 0
      %t_w2 = ddf.move.dram_to_l1 %w2[%it, %dt], %w2_tile, incr %c_w2
      ddf.wait %c_w2, 1

      // %yp[dt] += h_tile @ w2_tile
      %yp[%dt] = ddf.k.matmul %h_tile, %w2_tile, acc=%yp[%dt]
                 {kind="gemv_accum", acc_dtype=f32}
    }
  }

  // Optional per-expert gate scaling before cross-core reduce.
  // %yp = ddf.k.mul %yp, %gate_weight

  // S2: split-k produces partial<D>; resolve to repl<D>.
  %y_f32 = ddf.cc.reduce %yp
           {op=@sum_f32, out=repl, tree=mesh_near_optimal}
           : partial<inter,sum> -> repl

  %y = ddf.k.cast %y_f32 : f32 -> bf16

  ddf.kernel.complete group=%mesh
  ddf.return %y
}
```

### 3.3 S0/S1/S2 overlap discipline

The compiler should transform the nested stream into a pipelined schedule:

```text
time t:
  S0: prefetch w1/w3 tile i+1 or w2 tile (i, d+1)
  S1: compute current w1/w3 or w2 GEMV
  S2: reduce previous operator's partial if available
```

Required invariant:

```text
weight_prefetch_lead >= 1 tile
```

Meaning: the weight tile for the next compute step is issued before the current tile finishes whenever L1 budget permits.

### 3.4 Completion counter semantics

Every async producer edge gets a counter. No ordering assumption is made across async operations.

```mlir
%ctr = ddf.counter.init 0
ddf.move.dram_to_l1 %src0, %buf0, incr %ctr
ddf.move.dram_to_l1 %src1, %buf1, incr %ctr
ddf.wait %ctr, 2
```

For cross-core reduce:

```mlir
// child core
ddf.move.write_notify %partial, dst=%parent, slot=%slot, incr=%parent_ctr

// parent core
ddf.wait %parent_ctr, %num_children
%merged = ddf.k.add %self_partial, %child_slots...
```

The reduce tree is generated by the compiler. Users never write this.

### 3.5 ddf reduction lowering for `cc.reduce(sum, out=repl)`

For `P` cores, compiler builds a mesh-aware tree:

```python
def lower_reduce_sum_repl(partial_per_core):
    # Phase 1: reduce to local roots, then global root.
    tree = build_mesh_near_optimal_tree(cores)
    for edge in tree.postorder_edges():
        child, parent = edge
        emit_write_notify(child.partial, parent.slot[child], parent.counter)
        emit_parent_wait_and_add(parent)

    # Phase 2: broadcast result back along same tree.
    for edge in tree.preorder_edges():
        parent, child = edge
        emit_write_notify(parent.result, child.result_slot, child.counter)
        emit_child_wait(child)

    return repl_result
```

For decode FFN `D=7168`, payload is small enough that default is one reduce per core, not chunked reduce. Chunking becomes a cost-model option for large batch/prefill.

### 3.6 Verifier rules for this FFN

```text
V1. %x is repl@L1 and never spills to LocalDRAM.
V2. %w1/%w3/%w2 are LocalDRAM resident wrefs.
V3. %h_tile is consumed in the same stream scope that produced it.
V4. Full h[I] is never allocated.
V5. %yp is L1 resident and is not double-buffered.
V6. Every wait(counter, N) has exactly N producer increments.
V7. cc.reduce input is partial<inter,sum>.
V8. cc.reduce output layout matches function return repl@L1.
V9. L1 allocation upper bound includes x + yp + g/u/h tile + current/next weight tiles.
V10. No operation writes remote LocalDRAM.
```

---

## 4. 第三层：PTO-like tile IR

第三层是单核 tile kernel。它看不到跨核通信，只负责把本核的一块算好。

### 4.1 Tile kernel ABI

```cpp
// All pointers are local to one core.
struct L1Ptr {
  uint64_t addr;
};

struct PackedW {
  uint64_t l1_addr;
  uint32_t layout_id;
  uint32_t rows;
  uint32_t cols;
};

struct TileShape {
  int M;  // decode: 1
  int K;
  int N;
};

enum AccumMode {
  kSet,
  kAccum,
};
```

### 4.2 GEMV tile for w1/w3

This lowers `ddf.k.matmul %x, %w1_tile` and `%x, %w3_tile`.

```cpp
tile.func @gemv_project_fp8_bf16_f32(
    x_l1: L1Ptr,              // [D], bf16
    w_l1: PackedW,            // [D, TI], fp8 packed
    out_l1: L1Ptr,            // [TI], f32
    shape: TileShape,         // M=1, K=D, N=TI
    acc_mode: AccumMode = kSet
) {
  // Conceptual code. Real backend maps to PTO/Cmct/AscendC tile instructions.
  for n in vectorized_range(0, shape.N):
    acc = 0.0f
    for k in tiled_range(0, shape.K):
      x = load_bf16(x_l1 + k)
      w = load_dequant_fp8(w_l1, k, n)
      acc += float(x) * float(w)
    store_f32(out_l1 + n, acc)
}
```

### 4.3 SwiGLU tile

```cpp
tile.func @swiglu_tile(
    gate_l1: L1Ptr,       // [TI], f32
    up_l1: L1Ptr,         // [TI], f32
    h_l1: L1Ptr,          // [TI], bf16
    TI: int
) {
  for i in vectorized_range(0, TI):
    g = load_f32(gate_l1 + i)
    u = load_f32(up_l1 + i)
    s = g / (1.0f + exp(-g))
    store_bf16(h_l1 + i, s * u)
}
```

### 4.4 GEMV accumulation tile for w2

This lowers `%yp[dt] = ddf.k.matmul %h_tile, %w2_tile, acc=%yp[dt]`.

```cpp
tile.func @gemv_down_accum_fp8_bf16_f32(
    h_l1: L1Ptr,              // [TI], bf16
    w_l1: PackedW,            // [TI, TD], fp8 packed
    acc_l1: L1Ptr,            // [TD], f32, slice of yp
    shape: TileShape          // M=1, K=TI, N=TD
) {
  for n in vectorized_range(0, shape.N):
    acc = load_f32(acc_l1 + n)
    for k in tiled_range(0, shape.K):
      h = load_bf16(h_l1 + k)
      w = load_dequant_fp8(w_l1, k, n)
      acc += float(h) * float(w)
    store_f32(acc_l1 + n, acc)
}
```

### 4.5 Cast epilogue

```cpp
tile.func @cast_f32_to_bf16(
    in_l1: L1Ptr,      // [D], f32
    out_l1: L1Ptr,     // [D], bf16
    D: int
) {
  for i in vectorized_range(0, D):
    store_bf16(out_l1 + i, load_f32(in_l1 + i))
}
```

### 4.6 Third-layer constraints

```text
T1. Tile kernels only read/write local L1.
T2. Tile kernels never issue NoC operations.
T3. Tile kernels may assume weight tile is already in L1.
T4. Tile kernels may use L0/UB/internal registers freely.
T5. Tile kernels expose valid-region masks for ragged final tiles.
T6. Dequant is fused into weight load or matmul epilogue.
```

---

## 5. Executable Compiler Pipeline

### 5.1 Input artifacts

Compiler receives:

```yaml
kernel: ffn_splitk_default
mesh:
  shape: [16, 16]
  cores: 256
shape:
  D: 7168
  I: 3072
dtype:
  activation: bf16
  weight: fp8_e4m3
  accumulator: f32
resident_set:
  descriptor_table: ffn_weights.desc
schedule_hint:
  tile_D: 256
  tile_I: 128
  down_projection: split_k_reduce
  reduce_tree: mesh_near_optimal
```

### 5.2 Compiler passes

```python
def compile_ffn_splitk(dsl_module, target):
    graph = parse_dsl(dsl_module)

    typecheck(graph)
    # Infer placements:
    # x repl, w1/w3 shard<n>, h shard<inter>, w2 shard<k>, y partial -> repl
    graph = propagate_dtensor_layout(graph)

    # Bind resident descriptors:
    graph = attach_weight_descriptors(graph, target.resident_set)

    # Choose tile sizes and local ranges:
    plan = plan_tiles(
        D=7168,
        I=3072,
        P=target.mesh.num_cores,
        tile_D=target.hint.tile_D,
        tile_I=target.hint.tile_I,
    )

    # Lower high-level matmul/activation/resolve into ddf IR.
    ddf = lower_to_ddf(graph, plan)

    # Build mesh-aware reduce tree for partial<D> -> repl<D>.
    ddf = lower_collectives(ddf, tree="mesh_near_optimal")

    # Insert counters for all async edges.
    ddf = insert_completion_counters(ddf)

    # Allocate L1 buffers and pipeline copy/compute.
    ddf = schedule_l1_and_pipeline(ddf)

    verify_ddf(ddf)

    # Lower ddf.k.* to PTO-like tile IR.
    tile_ir = lower_tile_kernels(ddf)
    verify_tile_ir(tile_ir)

    return codegen(tile_ir, ddf)
```

### 5.3 Local range and tile plan

```python
def plan_tiles(D, I, P, tile_D, tile_I):
    I_tiles = ceil_div(I, tile_I)
    D_tiles = ceil_div(D, tile_D)

    local_I_tiles = {
        core: partition_tiles(I_tiles, core, P)
        for core in range(P)
    }

    return {
        "I_tiles": I_tiles,
        "D_tiles": D_tiles,
        "local_I_tiles": local_I_tiles,
        "tile_D": tile_D,
        "tile_I": tile_I,
    }
```

---

## 6. Runtime Core Program, Strategy A

Here is the generated per-core role program in Python-like pseudocode. It is the executable meaning of the ddf IR.

```python
def core_ffn_splitk_default(core_id, x_l1, layer_expert_id, desc_table):
    desc = desc_table[layer_expert_id][core_id]

    # Local weight handles.
    w1 = desc.w1
    w3 = desc.w3
    w2 = desc.w2

    # L1 buffers.
    yp = L1.alloc((D,), f32)
    yp.fill(0.0)

    g = L1.alloc((TI,), f32)
    u = L1.alloc((TI,), f32)
    h = L1.alloc((TI,), bf16)

    w1buf = L1.alloc((D, TI), fp8, double_buffer=True)
    w3buf = L1.alloc((D, TI), fp8, double_buffer=True)
    w2buf = L1.alloc((TI, TD), fp8, double_buffer=True)

    for it in desc.local_inter_tiles:
        # Load gate/up tiles.
        c = Counter()
        async_dram_to_l1(w1.tile(it), w1buf.next(), incr=c)
        async_dram_to_l1(w3.tile(it), w3buf.next(), incr=c)
        c.wait(2)

        gemv_project(x_l1, w1buf.current(), g)
        gemv_project(x_l1, w3buf.current(), u)
        swiglu(g, u, h)

        # Down projection consumes h immediately.
        for dt in range(0, D, TD):
            c2 = Counter()
            async_dram_to_l1(w2.tile(it, dt), w2buf.next(), incr=c2)
            c2.wait(1)
            gemv_down_accum(h, w2buf.current(), yp.slice(dt, dt + TD))

    # y = allreduce_sum(yp)
    y_f32 = cc_reduce_sum_repl(yp, core_id)
    y_bf16 = cast_f32_to_bf16(y_f32)
    return y_bf16
```

This is still not “manual code” a user writes; it is the compiler-generated role template.

---

## 7. Strategy B: split-n down projection, allgather-on-arrival

Strategy B is not the default decode path, but it is useful to make allgather semantics executable.

Change only:

```python
out = matmul(h, w.w2) @wse.shard("n")
```

Meaning:

```text
w2 split-n over output D.
Each core owns output D_p.
Each core needs all h shards.
Compiler inserts allgather(h -> repl/streaming segments).
As each h_j arrives, core loads w2[h_j, D_p] and accumulates local output.
No final reduce.
```

ddf sketch:

```mlir
%h_local = ... : !ddf.dtensor<[I_local], bf16, shard<inter>, l1>

// send-as-produced. Each h shard is terminal, so it can be sent immediately.
%h_stream = ddf.cc.allgather %h_local
            {mode="streaming_segments", out=streaming_repl}

%out_local = ddf.l1.alloc [D_local], f32
ddf.k.fill %out_local, 0.0

ddf.on_arrive %h_stream {
^segment(%hj, %producer_core):
    %w2j = ddf.move.dram_to_l1 %w2[%producer_core.inter_range, %D_local]
    ddf.k.matmul %hj, %w2j, acc=%out_local
}

%out = ddf.k.cast %out_local : f32 -> bf16
// Optional: if next consumer requires repl, compiler inserts allgather(out).
```

Strategy comparison:

| Item | Strategy A: split-k reduce | Strategy B: split-n allgather |
|---|---|---|
| h | stays shard<inter> | allgathered as streaming segments |
| w2 | split over K/inter | split over N/hidden |
| output | partial<D> then reduce | shard<D>, no reduce |
| communication | one reduce of D | gather h, maybe gather output |
| decode default | yes | no |
| value | minimal communication | demonstrates send-as-produced + consume-on-arrival |

---

## 8. Minimal API Surface

To make this executable, the user DSL needs only these FFN-facing APIs:

```python
class ResidentWeights:
    def lookup(self, layer_expert_id: int) -> WeightBundle: ...

def matmul(a: Tensor, b: Tensor) -> Tensor: ...
def silu(x: Tensor) -> Tensor: ...
def resolve(x: Tensor) -> Tensor: ...
def zeros(shape, dtype, layout, storage) -> Tensor: ...

def static_range(n: int): ...
```

Schedule hints:

```python
@Schedule(
    tile={"D": 256, "I": 128},
    policy={
        "intermediate": "streaming",
        "down_projection": "split_k_reduce",
        "weight_prefetch_lead": 1,
        "reduce_tree": "mesh_near_optimal",
    },
)
```

The DSL deliberately does not expose:

```text
send
recv
wait
notify
counter
core_id
remote_l1_addr
```

Those exist only in ddf IR and lower layers.

---

## 9. What “Executable” Means Here

An implementation can execute this spec by building:

1. A Python parser for the DSL subset in §1.
2. A placement propagation pass using §2.1.
3. A resident descriptor binder using §2.2.
4. A ddf IR emitter using §3.2.
5. A mesh reduce tree lowering using §3.5.
6. A counter insertion pass using §3.4.
7. A tile-kernel lowering using §4.
8. A verifier using §3.6 and §4.6.

The result is a per-core program equivalent to §6.

This is the concrete FFN contract:

```text
User writes:
    matmul / silu / matmul / resolve

Compiler derives:
    shard<inter> / partial<sum> / cc.reduce

Runtime executes:
    LocalDRAM -> L1 weight streams
    L1 GEMV tiles
    NoC reduce tree with completion counters

Third layer computes:
    one core, one tile, no cross-core semantics
```

That is the intended three-layer split.

---

## 10. 4.4.2 Strategy A/B 可执行补充

本节把 4.4.2 的两种 FFN 实现策略都展开成可执行规格。它补全前文 §7 中 Strategy B 的 sketch；实现时应以本节为准。

### 10.1 两种策略的共同前提

```text
x  : [D]    bf16/fp16, repl@L1
w1 : [D,I]  packed fp8, shard<n=I>@LocalDRAM
w3 : [D,I]  packed fp8, shard<n=I>@LocalDRAM
h  : [I]    bf16, produced as shard<I>@L1
```

共同执行约束：

```text
1. layer_expert_id 是运行态输入，但 descriptor table 在编译/部署时已知。
2. 单次 fused kernel 内所有 core 使用同一个 layer_expert_id。
3. w1/w3/w2 都常驻各 core 的 local DRAM，不在推理过程中迁移。
4. x、g/u/h tile、partial/output accumulator 都驻留 L1。
5. h 只能 tile streaming，不允许完整 materialize 到 L1 或 LocalDRAM。
6. local DRAM -> L1 copy 异步，可与 compute/NoC overlap。
7. 用户层只写 matmul/silu/resolve，不写 send/recv/wait/notify/counter。
```

### 10.2 Strategy A：w2 split-k + final reduce

Strategy A 的权重分布：

```text
w1_core[p] = w1[:, I_p]
w3_core[p] = w3[:, I_p]
w2_core[p] = w2[I_p, :]
```

每个 core 的本地语义：

```text
h_p       = silu(x @ w1[:, I_p]) * (x @ w3[:, I_p])
y_partial = h_p @ w2[I_p, :]              # shape [D]
y         = sum_over_p(y_partial_p)       # cc.reduce(sum, out=repl)
```

用户 DSL：

```python
@kernel.fused(name="ffn_strategy_a_splitk_reduce", target="single_token")
@Schedule(
    tile={"D": 256, "I": 128},
    policy={
        "intermediate": "streaming",
        "down_projection": "split_k_reduce",
        "reduction_output": "repl",
        "weight_prefetch_lead": 1,
        "reduce_tree": "mesh_near_optimal",
    },
)
def ffn_strategy_a_splitk_reduce(
    x: Activation,
    weights: FFNWeightsA,
    layer_expert_id: int,
) -> OutputRepl:
    w = weights.lookup(layer_expert_id)
    g = matmul(x, w.w1)          # shard<I>
    u = matmul(x, w.w3)          # shard<I>
    h = silu(g) * u              # shard<I>
    yp = matmul(h, w.w2)         # partial<D, sum>
    return resolve(yp)           # cc.reduce(sum, out=repl)
```

Strategy A 的 descriptor：

```text
desc_a[leid][core].w1 = { base, shape=[D,I], local_n_range=I_p, layout=packed_w1w3_fp8 }
desc_a[leid][core].w3 = { base, shape=[D,I], local_n_range=I_p, layout=packed_w1w3_fp8 }
desc_a[leid][core].w2 = { base, shape=[I,D], local_k_range=I_p, local_n_range=[0,D), layout=packed_w2_splitk_fp8 }
```

Strategy A 的 ddf 主体：

```mlir
ddf.kernel.persistent @ffn_strategy_a_splitk_reduce(
    %x: !ddf.dtensor<[D], bf16, repl, l1>,
    %leid: i32
) -> !ddf.dtensor<[D], bf16, repl, l1> {
  %core = ddf.core_id()
  %mesh = ddf.mesh_id()

  %w1 = ddf.resident.lookup @ffn_a_w1[%leid, %core]
        : !ddf.wref<[D, I_local], fp8, packed="w1w3_fp8">
  %w3 = ddf.resident.lookup @ffn_a_w3[%leid, %core]
        : !ddf.wref<[D, I_local], fp8, packed="w1w3_fp8">
  %w2 = ddf.resident.lookup @ffn_a_w2[%leid, %core]
        : !ddf.wref<[I_local, D], fp8, packed="w2_splitk_fp8">

  %yp      = ddf.l1.alloc [D], f32, role="partial_acc"
  %g_tile  = ddf.l1.alloc [TI], f32
  %u_tile  = ddf.l1.alloc [TI], f32
  %h_tile  = ddf.l1.alloc [TI], bf16
  %w1_tile = ddf.l1.alloc [D, TI], fp8, double_buffer=true
  %w3_tile = ddf.l1.alloc [D, TI], fp8, double_buffer=true
  %w2_tile = ddf.l1.alloc [TI, TD], fp8, double_buffer=true

  ddf.k.fill %yp, 0.0

  ddf.stream axis=inter, range=%w1.local_n_range, tile=TI {
  ^inter_tile(%it):
    %c_w13 = ddf.counter.init 0
    ddf.move.dram_to_l1 %w1[%it], %w1_tile, incr %c_w13
    ddf.move.dram_to_l1 %w3[%it], %w3_tile, incr %c_w13
    ddf.wait %c_w13, 2

    %g_tile = ddf.k.matmul %x, %w1_tile {kind="gemv", acc_dtype=f32}
    %u_tile = ddf.k.matmul %x, %w3_tile {kind="gemv", acc_dtype=f32}
    %h_tile = ddf.k.mul (ddf.k.silu %g_tile), %u_tile {out_dtype=bf16}

    ddf.stream axis=output, range=[0, D), tile=TD {
    ^out_tile(%dt):
      %c_w2 = ddf.counter.init 0
      ddf.move.dram_to_l1 %w2[%it, %dt], %w2_tile, incr %c_w2
      ddf.wait %c_w2, 1
      %yp[%dt] = ddf.k.matmul %h_tile, %w2_tile, acc=%yp[%dt]
                 {kind="gemv_accum", acc_dtype=f32}
    }
  }

  %y_f32 = ddf.cc.reduce %yp
           {op=@sum_f32, out=repl, tree=mesh_near_optimal}
           : partial<inter,sum> -> repl
  %y = ddf.k.cast %y_f32 : f32 -> bf16
  ddf.kernel.complete group=%mesh
  ddf.return %y
}
```

Strategy A per-core runtime：

```python
def core_ffn_strategy_a(core_id, x_l1, layer_expert_id, desc_table):
    desc = desc_table[layer_expert_id][core_id]
    yp = L1.alloc((D,), f32)
    yp.fill(0.0)

    for it in desc.w1.local_inter_tiles:
        c = Counter()
        async_dram_to_l1(desc.w1.tile(it), w1buf.next(), incr=c)
        async_dram_to_l1(desc.w3.tile(it), w3buf.next(), incr=c)
        c.wait(2)

        gemv_project(x_l1, w1buf.current(), g)
        gemv_project(x_l1, w3buf.current(), u)
        swiglu(g, u, h)

        for dt in tiles(0, D, TD):
            c2 = Counter()
            async_dram_to_l1(desc.w2.tile(it, dt), w2buf.next(), incr=c2)
            c2.wait(1)
            gemv_down_accum(h, w2buf.current(), yp.slice(dt))

    y = cc_reduce_sum_repl(yp, core_id)
    return cast_f32_to_bf16(y)
```

Strategy A 的 verifier 重点：

```text
A.V1. w2 local shape 必须是 [I_p, D]。
A.V2. matmul(h, w2) 的输出类型必须是 partial<inter,sum>。
A.V3. cc.reduce 的 arithmetic add 由 core compute 执行，不依赖 remote add。
A.V4. reduce tree 的 parent wait 数量必须等于 child notify 数量。
A.V5. yp[D] f32 + weight double buffers + g/u/h tiles 必须满足 L1 budget。
```

### 10.3 Strategy B：w2 split-n + h streaming allgather + on_arrive consume

Strategy B 的权重分布：

```text
w1_core[p] = w1[:, I_p]
w3_core[p] = w3[:, I_p]
w2_core[p] = w2[:, D_p]
```

每个 core 的本地语义：

```text
h_p      = silu(x @ w1[:, I_p]) * (x @ w3[:, I_p])
all_h    = streaming_allgather({h_p})       # logically h[0:I], physically segment stream
y_p      = all_h @ w2[:, D_p]               # shape [D_p]
y        = y_p as shard<D>                  # optional allgather only if boundary wants repl
```

用户 DSL：

```python
@kernel.fused(name="ffn_strategy_b_splitn_allgather", target="single_token")
@Schedule(
    tile={"D": 256, "I": 128},
    policy={
        "intermediate": "streaming",
        "down_projection": "split_n_stream_allgather",
        "h_exchange": "send_as_produced",
        "consume": "on_arrive",
        "output_layout": "shard_d",
        "output_gather": "auto_if_boundary_requires_repl",
        "weight_prefetch_lead": 1,
    },
)
def ffn_strategy_b_splitn_allgather(
    x: Activation,
    weights: FFNWeightsB,
    layer_expert_id: int,
) -> OutputShardD:
    w = weights.lookup(layer_expert_id)
    g = matmul(x, w.w1)          # shard<I>
    u = matmul(x, w.w3)          # shard<I>
    h = silu(g) * u              # shard<I>
    y = matmul(h, w.w2)          # compiler inserts streaming allgather(h), output shard<D>
    return y
```

如果 kernel 边界要求 `repl@L1`，用户可以写：

```python
def ffn_strategy_b_repl_boundary(x, weights, layer_expert_id) -> OutputRepl:
    y_shard = ffn_strategy_b_splitn_allgather(x, weights, layer_expert_id)
    return resolve(y_shard)      # cc.allgather(out, out=repl), not reduce
```

Strategy B 的 descriptor：

```text
desc_b[leid][core].w1 = { base, shape=[D,I], local_n_range=I_p, layout=packed_w1w3_fp8 }
desc_b[leid][core].w3 = { base, shape=[D,I], local_n_range=I_p, layout=packed_w1w3_fp8 }
desc_b[leid][core].w2 = { base, shape=[I,D], local_k_range=[0,I), local_n_range=D_p, layout=packed_w2_splitn_fp8 }
```

Strategy B 的 ddf 主体：

```mlir
ddf.kernel.persistent @ffn_strategy_b_splitn_allgather(
    %x: !ddf.dtensor<[D], bf16, repl, l1>,
    %leid: i32
) -> !ddf.dtensor<[D], bf16, shard<n>, l1> {
  %core = ddf.core_id()
  %mesh = ddf.mesh_id()

  %w1 = ddf.resident.lookup @ffn_b_w1[%leid, %core]
        : !ddf.wref<[D, I_local], fp8, packed="w1w3_fp8">
  %w3 = ddf.resident.lookup @ffn_b_w3[%leid, %core]
        : !ddf.wref<[D, I_local], fp8, packed="w1w3_fp8">
  %w2 = ddf.resident.lookup @ffn_b_w2[%leid, %core]
        : !ddf.wref<[I, D_local], fp8, packed="w2_splitn_fp8">

  %y_local = ddf.l1.alloc [D_local], f32, role="output_shard_acc"
  %g_tile  = ddf.l1.alloc [TI], f32
  %u_tile  = ddf.l1.alloc [TI], f32
  %h_send  = ddf.l1.alloc [TI], bf16, role="h_send", ring=2
  %h_recv  = ddf.l1.alloc [TI], bf16, role="h_recv", ring=Q_H
  %w1_tile = ddf.l1.alloc [D, TI], fp8, double_buffer=true
  %w3_tile = ddf.l1.alloc [D, TI], fp8, double_buffer=true
  %w2_tile = ddf.l1.alloc [TI, TD_local], fp8, double_buffer=true

  ddf.k.fill %y_local, 0.0

  %h_ag = ddf.cc.allgather_stream.init
          {axis=inter, segment=TI, out=streaming_repl_segments,
           send_policy=send_as_produced, recv_policy=on_arrive,
           group=%mesh, queue_depth=Q_H}
          : !ddf.stream<[TI], bf16, keyed_by=inter_tile_id>

  ddf.on_arrive %h_ag {
  ^segment(%h_seg: !ddf.l1buf<[TI], bf16>, %src_core: i32, %seg_id: i32, %i_range):
    ddf.stream axis=output_local, range=%w2.local_n_range, tile=TD_local {
    ^d_tile(%dt_local):
      %c_w2 = ddf.counter.init 0
      ddf.move.dram_to_l1 %w2[%i_range, %dt_local], %w2_tile, incr %c_w2
      ddf.wait %c_w2, 1
      %y_local[%dt_local] = ddf.k.matmul %h_seg, %w2_tile, acc=%y_local[%dt_local]
                            {kind="gemv_accum", acc_dtype=f32}
    }
    ddf.cc.allgather_stream.release %h_ag, %seg_id
  }

  ddf.stream axis=inter, range=%w1.local_n_range, tile=TI {
  ^inter_tile(%it):
    %c_w13 = ddf.counter.init 0
    ddf.move.dram_to_l1 %w1[%it], %w1_tile, incr %c_w13
    ddf.move.dram_to_l1 %w3[%it], %w3_tile, incr %c_w13
    ddf.wait %c_w13, 2

    %g_tile = ddf.k.matmul %x, %w1_tile {kind="gemv", acc_dtype=f32}
    %u_tile = ddf.k.matmul %x, %w3_tile {kind="gemv", acc_dtype=f32}
    %h_send = ddf.k.mul (ddf.k.silu %g_tile), %u_tile {out_dtype=bf16}

    %c_send = ddf.counter.init 0
    ddf.cc.allgather_stream.publish %h_ag, %h_send
         {seg_id=%it.global_tile_id, i_range=%it.global_i_range,
          incr_send_complete=%c_send}

    ddf.cc.allgather_stream.emit_local %h_ag, %h_send
         {seg_id=%it.global_tile_id, i_range=%it.global_i_range}

    ddf.wait %c_send, 1
  }

  ddf.cc.allgather_stream.drain %h_ag
       {expect_segments=ceil_div(I, TI), expect_compute_done=true}

  %y = ddf.k.cast %y_local : f32 -> bf16
  ddf.kernel.complete group=%mesh
  ddf.return %y
}
```

若边界要求完整输出：

```mlir
%y_repl = ddf.cc.allgather %y
          {axis=output, out=repl, tree=mesh_near_optimal}
          : shard<n> -> repl
```

这一步是纯 movement allgather，不是 arithmetic reduce。

Strategy B per-core runtime：

```python
def core_ffn_strategy_b(core_id, x_l1, layer_expert_id, desc_table):
    desc = desc_table[layer_expert_id][core_id]
    y = L1.alloc((desc.D_local,), f32)
    y.fill(0.0)

    ag = StreamingAllGather(
        group=desc.mesh_group,
        total_segments=ceil_div(I, TI),
        queue_depth=Q_H,
        route="mesh_multicast_or_ring",
    )

    def consume_h_segment(h_seg, seg_id, global_i_range):
        for dt in desc.local_D_tiles:
            c = Counter()
            async_dram_to_l1(desc.w2.tile(global_i_range, dt), w2buf.next(), incr=c)
            c.wait(1)
            gemv_down_accum(h_seg, w2buf.current(), y.slice(dt))
        ag.release(seg_id)

    ag.on_arrive(consume_h_segment)

    for it in desc.local_inter_tiles:
        c = Counter()
        async_dram_to_l1(desc.w1.tile(it), w1buf.next(), incr=c)
        async_dram_to_l1(desc.w3.tile(it), w3buf.next(), incr=c)
        c.wait(2)

        h = h_send_ring.next_free()
        gemv_project(x_l1, w1buf.current(), g)
        gemv_project(x_l1, w3buf.current(), u)
        swiglu(g, u, h)

        send_done = Counter()
        ag.publish(h, seg_id=it.global_tile_id,
                   global_i_range=it.global_i_range,
                   incr_send_complete=send_done)
        ag.emit_local(h, seg_id=it.global_tile_id,
                      global_i_range=it.global_i_range)
        send_done.wait(1)

    ag.drain_until_all_segments_consumed()
    out = cast_f32_to_bf16(y)

    if desc.boundary_requires_repl:
        return cc_allgather_shard_to_repl(out, core_id)
    return out
```

Strategy B 的 verifier 重点：

```text
B.V1. w2 local shape 必须是 [I, D_p]。
B.V2. allgather_stream 的 segment_id 必须覆盖 [0,I) 且每段 exactly once。
B.V3. on_arrive handler 必须在任何 publish 之前 install。
B.V4. h_send ring slot 必须等待 send_complete 才可复用。
B.V5. h_recv queue_depth 必须由 compiler 证明不会因为 send/receive/compute 互等而死锁。
B.V6. consume_h_segment 的 w2 tile range 必须等于 segment 对应的 global_i_range x 本核 D_p。
B.V7. output 默认为 shard<D>；只有边界 resolve 才能产生 repl<D>。
B.V8. shard<D> -> repl<D> 的 resolve 必须 lower 成 allgather，不允许 lower 成 reduce。
```

### 10.4 Strategy A/B 的第三层 tile IR 复用关系

两种策略复用相同 tile kernel：

```text
gemv_project_fp8_bf16_f32:
  x[D] @ w1_or_w3[D, TI] -> g/u[TI]

swiglu_tile:
  g[TI], u[TI] -> h[TI]

gemv_down_accum_fp8_bf16_f32:
  Strategy A: h[TI] @ w2[TI, TD]       -> accumulate yp[TD]
  Strategy B: h_recv[TI] @ w2[TI, TDp] -> accumulate y_local[TDp]

cast_f32_to_bf16:
  Strategy A: cast y[D]
  Strategy B: cast y[D_p]
```

第三层不表达 NoC，也不表达 `send/recv/wait/notify`。Strategy B 的 `on_arrive` 是第二层 ddf 调度语义，tile IR 只看见一个已经在 L1 的 `h_seg`。

### 10.5 Cost model 对比

```text
Strategy A local DRAM bytes/core:
  w1/w3: 2 * D * I_p * bytes(fp8)
  w2:    I_p * D * bytes(fp8)

Strategy B local DRAM bytes/core:
  w1/w3: 2 * D * I_p * bytes(fp8)
  w2:    I * D_p * bytes(fp8)
```

在均匀切分下，两者 w2 总字节数相同，但访问时序不同：

```text
Strategy A:
  h_p 本地生成后，顺序扫完整 D。
  NoC 在末端集中做 reduce(D)。

Strategy B:
  h_j 到达后，扫本核 D_p。
  NoC 在中间持续 allgather(h)，可以和 w2 load/compute overlap。
```

L1 压力：

```text
Strategy A:
  accumulator = y_partial[D] f32
  communication queue small

Strategy B:
  accumulator = y_local[D_p] f32
  needs h_send ring + h_recv queue
```

NoC 压力：

```text
Strategy A:
  arithmetic collective over D, then broadcast reduced result.

Strategy B:
  streaming allgather over I, plus optional output allgather over D if boundary wants repl.
```

第一版选择规则：

```text
Prefer Strategy A when:
  - 后续 consumer 或 kernel 边界要求 repl[D]
  - reduce(D) 小于 allgather(I) + optional allgather(D)
  - NoC 带宽比 L1 accumulator 更紧张

Prefer Strategy B when:
  - 后续 fused consumer 可以直接消费 shard<D>
  - h allgather 能被 w2 local DRAM load 与 GEMV consume 隐藏
  - L1 中 full y_partial[D] f32 太贵
  - 希望表达 send-as-produced + consume-on-arrival 的 persistent dataflow 风格
```

### 10.6 Compiler pipeline 分叉

```python
def compile_ffn_4_4_2(dsl_module, target):
    graph = parse_dsl(dsl_module)
    typecheck(graph)

    strategy = infer_from_weight_layout_and_schedule(graph)

    if strategy == "split_k_reduce":
        graph = propagate_layout_a(graph)
        ddf = lower_strategy_a_ddf(graph)
        ddf = lower_reduce_sum_repl(ddf, tree="mesh_near_optimal")

    elif strategy == "split_n_stream_allgather":
        graph = propagate_layout_b(graph)
        ddf = lower_strategy_b_ddf(graph)
        ddf = lower_h_allgather_stream(ddf, route="mesh_multicast_or_ring")
        ddf = lower_optional_output_allgather(ddf)

    ddf = insert_completion_counters(ddf)
    ddf = schedule_l1_buffers_and_overlap(ddf)
    verify_ddf(ddf, strategy)

    tile_ir = lower_tile_kernels(ddf)
    verify_tile_ir(tile_ir)
    return codegen(tile_ir, ddf)
```

### 10.7 最终结论

```text
Strategy A 是“局部 h shard + 完整 D partial + 末端 reduce”。
它最像传统 RowParallel down projection，decode 默认更稳。

Strategy B 是“局部 h shard + h streaming allgather + 本地 D shard accumulate”。
它更像 persistent dataflow，通信提前发生并可被消费端计算隐藏；但 verifier/cost model 对 queue、deadlock、NoC 压力的要求更高。

两者都应该是一等公民：
  用户层用同一种 matmul/silu/resolve 写法；
  ddf 层分化为 reduce vs streaming allgather；
  tile 层复用相同 GEMV/SwiGLU/GEMV-accum kernel。
```