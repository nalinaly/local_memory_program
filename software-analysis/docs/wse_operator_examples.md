# WSE 算子示例 Casebook

## 1. 示例文档定位与阅读方式

本文是 [wse_ir_and_hardware_mapping.md](./wse_ir_and_hardware_mapping.md) 的示例手册，不是新的设计说明，也不是算法教程。每个示例从 Spec 数学规格或 Alg 算子算法语义出发，展示 placement propagation 如何产生 `shard`、`partial` 或 owner-changing，DDF IR 如何显式表达 movement / reduction / event，HW 层如何 lowering 到 local tile compute、DMA、NoC collective 或 fallback `write_notify`。

本文中 `softmax` / `attention` 只作为 Spec reference semantics 或算法场景名出现，不作为 Alg 层 DSL primitive，也不作为 DDF IR opaque op。进入 DDF 层前，相关语义必须展开为 `reduction_state`、stream、placement 与 movement。

每个 Case 使用压缩模板：

- Spec 数学规格 / 目标语义；
- Alg 算子算法语义；
- 输入 dtensor / placement；
- placement propagation / owner mapping；
- DDF IR；
- verifier 命中规则；
- HW lowering；
- 对应 IR 规则。

## 2. 基础 IR 规则示例

### Case 2.1：matmul split-k 产生 `partial<k,sum>`

Spec 数学规格 / 目标语义：`Y = X @ W`。

Alg 算子算法语义：沿收缩轴 `k` 切权重和计算，每核只产生一段 partial sum。`sum` 是退化的 `reduction_state`。

输入 dtensor / placement：

```text
X : [M, K], repl@l1
W : [K, N], shard<k>@local_dram
Yp: [M, N], partial<k,sum>@l1
```

DDF IR：

```mlir
%yp = ddf.k.matmul %x, %w_k
      : repl@l1, shard<k>@l1 -> partial<k,sum>@l1

%y = ddf.cc.reduce %yp, @sum, out=repl
```

verifier 命中规则：

- `partial<k,sum>` 被 dense / repl consumer 使用前必须由 `cc.reduce @sum` 或 reduce-scatter 解析。
- `local_dram` 权重必须先通过 `move.dram_to_l1` / `prefetch` 进入本核 L1。

HW lowering：`ddf.k.matmul` lowering 为 tile GEMM；`cc.reduce @sum` 可 lowering 到 `hw.noc.reduce(op=sum)`、固定树或 notify fallback。

对应 IR 规则：placement closure、`partial` 解析、`cc.reduce` lowering requirements、L1 residency。

### Case 2.2：matmul split-n 产生 `shard<n>` 而非 partial

Spec 数学规格 / 目标语义：`Y = X @ W`。

Alg 算子算法语义：沿输出轴 `n` 切权重，每核计算最终输出列段。该切法本身不欠一次 sum reduce。

输入 dtensor / placement：

```text
X : [M, K], repl@l1
W : [K, N], shard<n>@local_dram
Y : [M, N], shard<n>@l1
```

DDF IR：

```mlir
%w_n = ddf.move.dram_to_l1 %w_shard_n
%y_n = ddf.k.matmul %x, %w_n
       : repl@l1, shard<n>@l1 -> shard<n>@l1
```

如果后继 consumer 需要完整 `Y`，placement propagation 再派生 movement：

```mlir
%y_repl = ddf.cc.allgather %y_n
          { axis = n, group = %mesh }
```

verifier 命中规则：`shard<n>` 到 `repl` 是 movement demand，不是 partial reduce；`cc.allgather` 不做算术 combine。该 allgather 是否可硬化，取决于 activation shard 的 shard_scheme、tile_shape、alignment、src/dst slice pattern 和 destination layout；DDF 需要生成 `CollectiveDescriptor`，而不是只保留抽象 allgather 名称。

HW lowering：`cc.allgather` 可 lowering 到 `hw.noc.allgather`、broadcast / multicast 组合、ring / tiled stream，或 fallback `write_notify`。

对应 IR 规则：`shard` 与 `partial` 区分、consumer demand 派生 movement、`cc.allgather` 不默认普通 load/store。

### Case 2.3：不能用 allgather 把 partial 当作最终 dense value

Spec 数学规格 / 目标语义：split-k matmul 的最终值是所有 `k` shard partial 的 sum。

Alg 算子算法语义：partial 是一笔未完成的算术债务。收集 partial 片段不等于完成归约。

DDF IR：

```mlir
%partials = ddf.cc.allgather %yp
            { axis = k, group = %mesh }
            : partial<k,sum>@l1 -> repl_of_partials@l1

%y = ddf.reduce.local %partials, @sum
     : repl_of_partials@l1 -> repl@l1
```

更直接的合法写法通常是：

```mlir
%y = ddf.cc.reduce %yp, @sum, out=repl
```

verifier 命中规则：`cc.allgather` 可以收集多个 partial 作为后续 reduce 输入，但它本身不是 partial 的最终解析语义。

HW lowering：若使用 `cc.reduce @sum`，可走硬化 reduce；若先 gather 再 local reduce，则 allgather 和本地 reduce 都必须显式存在。

对应 IR 规则：placement closure、partial debt、allgather movement 与 reduce arithmetic 的边界。

### Case 2.4：owner-preserving transpose

Spec 数学规格 / 目标语义：`Y[j,i] = X[i,j]`。

Alg 算子算法语义：只改变每核本地 tile 的逻辑轴顺序，不改变元素 owner core。

输入 dtensor / placement：

```text
X: [M, N], placement = shard(axis=0)
Y: [N, M], placement = shard(axis=1)
```

placement propagation / owner mapping：

```text
owner_in(X[i,j]) == owner_out(Y[j,i])
```

DDF IR：

```mlir
%y = ddf.local_transpose %x
     { perm = [1, 0] }
```

verifier 命中规则：local / layout-only transform 必须 owner-preserving。

HW lowering：local tile transpose、view / stride change 或本地 copy，不发起跨核 movement。

对应 IR 规则：owner-preserving shape/layout transform、local transpose、禁止隐式 redistribution。

### Case 2.5：owner-changing transpose

Spec 数学规格 / 目标语义：`Y[j,i] = X[i,j]`。

Alg 算子算法语义：输出 placement 要求元素换 owner，不能作为普通 transpose lowering。

输入 dtensor / placement：

```text
X: [M, N], placement = shard(axis=0)
Y: [N, M], placement = shard(axis=0)
```

placement propagation / owner mapping：

```text
owner_in(X[i,j]) != owner_out(Y[j,i])
```

DDF IR：

```mlir
%t = ddf.local_transpose %x
     { perm = [1, 0] }

%y = ddf.redistribute %t
     { from = shard(axis=1), to = shard(axis=0),
       movement_plan = {
         logical_transform = transpose,
         required_collective_class = alltoall_or_permute,
         regular_region = full,
         tail_region = none,
         fallback_policy = pack_unpack
       } }
```

DDF 先做本地 transform，再用 `MovementPlan` 描述 shard(axis=1) -> shard(axis=0) 的跨核数据移动。若 per-src / per-dst tiles 规则，可选择 `cc.alltoall` / `cc.permute`；若不规则，则必须选择 pack/unpack、regular body + tail split 或 `write_notify` fallback。

verifier 命中规则：owner-changing transform 必须显式包含 `ddf.redistribute`、`cc.alltoall`、`cc.permute` 或等价 movement，并能形成合法 `MovementPlan`。

HW lowering：优先使用可匹配地址规律的 NoC / collective path；不满足时用 `write_notify` + slot / counter fallback。

对应 IR 规则：owner-changing transform、`MovementPlan`、redistribution 显式化、NoC movement 不能隐式依赖 GM / global memory。

### Case 2.6：owner-preserving tensor broadcast

Spec 数学规格 / 目标语义：`y[i,k] = x[i]`。

Alg 算子算法语义：tensor broadcast 是 shape 语义；当生成本核输出 shard 所需输入已在本核时，可 local lowering。

输入 dtensor / placement：

```text
x: [M, 1], placement = shard(axis=0)
y: [M, N], placement = shard(axis=0)
```

DDF IR：

```mlir
%y = ddf.local_broadcast %x
     { from_shape = [M, 1], to_shape = [M, N] }
```

verifier 命中规则：本核必须拥有生成本地 output shard 所需的 `x`。

HW lowering：local vector / tile broadcast，不使用 NoC。

对应 IR 规则：tensor broadcast 与 NoC broadcast 区分、owner-preserving local broadcast。

### Case 2.7：owner-changing tensor broadcast

Spec 数学规格 / 目标语义：`y[i,k] = x[i]`，输出需要 replica。

Alg 算子算法语义：每核原本只拥有 `x` 的一段，但输出要求每核拥有完整 `[M,N]`，因此必须先 movement。

输入 dtensor / placement：

```text
x: [M, 1], placement = shard(axis=0)
y: [M, N], placement = repl
```

DDF IR：

```mlir
%x_repl = ddf.cc.allgather %x
          { axis = M, group = %mesh }

%y = ddf.local_broadcast %x_repl
     { from_shape = [M, 1], to_shape = [M, N] }
```

verifier 命中规则：owner-changing tensor broadcast 不能隐式 lowering 为普通 shape op；movement 必须显式出现。

HW lowering：`cc.allgather` 可用 `hw.noc.allgather` / multicast / ring / notify fallback；local broadcast 在每核完成。如果源 shard 是 block 且 payload uniform，DDF 可形成规则 allgather / multicast descriptor；若源 shard irregular，则需要 pack/unpack、regular body + tail split 或 `write_notify` fallback。

对应 IR 规则：owner-changing transform、`cc.allgather` 一等 movement、普通 load/store 不能替代跨核数据分发。

### Case 2.8：tensor broadcast 与 NoC broadcast 不是同一个 op

Spec 数学规格 / 目标语义：`bias[N]` 扩展到本地 `x[M_local,N]`，或 root core 将 payload 发给一组 cores。

Alg 算子算法语义：前者是 tensor shape 语义；后者是跨核 movement 语义。

DDF IR：

```mlir
%bias_local = ddf.local_broadcast %bias_repl
              { from_shape = [N], to_shape = [M_local, N] }

%payload_repl = ddf.cc.broadcast %payload
                { root = %core0, group = %row_group }
```

verifier 命中规则：`ddf.local_broadcast` 必须 owner-preserving；`ddf.cc.broadcast` 必须检查 group、receive layout、slot / buffer 和硬件 collective compatibility。

HW lowering：local tensor broadcast 是 tile compute；NoC broadcast 可 lowering 到 `hw.noc.broadcast` / multicast / notify fallback。

对应 IR 规则：shape semantics 与 communication semantics 分离、NoC broadcast / multicast 是硬件一等能力。

### Case 2.9：DDF `cc.reduce` 与 HW `hw.noc.reduce` 的边界

本例区分两个容易混淆的概念：

```text
DDF 层的 cc.reduce：
  表示跨 core 合并多个 partial / state。

HW 层的 hw.noc.reduce(op=sum/max/...)：
  表示硬件原生支持的少数内建归约指令。
```

因此，`cc.reduce` 不等于一定可以 lowering 到 `hw.noc.reduce`。是否能硬化取决于被合并对象、merge 语义、semantic tier、payload / 地址 / core group，以及硬件是否支持该 merge。

#### 2.9.a `cc.reduce @sum`

Alg 算子算法语义：

```text
@sum:
  input: numeric tensor partial
  merge(a, b) = a + b
  finalize = identity
```

DDF 数据流描述：

```mlir
%y = ddf.cc.reduce %yp {
  op = @sum,
  in = partial(axis=K, op=sum),
  out = repl_or_shard
}
```

含义：

```text
多个 core 各自产生同一逻辑输出 tile 的 sum partial。
DDF 需要把这些 partial 合并成 dense value。
```

HW 映射：

```text
如果 payload、地址、core group、topology 满足硬件要求：
  cc.reduce @sum -> hw.noc.reduce(op=sum)

否则：
  cc.reduce @sum -> fixed tree / write_notify + local add fallback
```

#### 2.9.b `cc.reduce @attn_online_state`

Alg 算子算法语义：

```text
@attn_online_state:
  fields = (m, l, acc)

merge(state_a, state_b):
  m = max(m_a, m_b)
  l = l_a * exp(m_a - m) + l_b * exp(m_b - m)
  acc = acc_a * exp(m_a - m) + acc_b * exp(m_b - m)

finalize(state):
  out = acc / l
```

DDF 数据流描述：

```mlir
%state_global = ddf.cc.reduce %state_partial {
  state = @attn_online_state,
  topology = tree_or_ring,
  semantic_tier = pairwise_tree
}
```

含义：

```text
多个 core 各自产生同一逻辑 softmax 归约轴上的 partial state。
DDF 需要按 Alg 层定义的 @attn_online_state.merge 合并这些 state。
```

HW 映射：

```text
@attn_online_state 是多字段、带 rescale 的 user-defined state merge。
它通常不能直接 lowering 到 hw.noc.reduce(op=sum)。

可选实现包括：
  programmable merge node；
  runtime hook；
  write_notify + local merge tree。
```

#### 2.9.c 本例要点

```text
cc.reduce 是 DDF 层的统一跨核合并抽象；
hw.noc.reduce 是 HW 层的内建硬件归约能力。

简单内建 op，如 sum/max/min，可能直接硬化；
user-defined state merge，如 @attn_online_state，通常只能使用 DDF reduce topology + programmable merge / notify fallback。
```

对应 IR 规则：

```text
DDF 层实例化 Alg 层定义的 merge；
HW 层只对硬件支持的内建 op 做原生 reduce；
semantic tier 决定 DDF reduce topology 是否允许重排、乱序或固定 tree。
```

### Case 2.10：`on_arrive` / notify 最小模式

Spec 数学规格 / 目标语义：多个 producer 的片段到达后，receiver 按 source-tagged stream 做本地 fold。

Alg 算子算法语义：consumer 声明可流式 fold，并给出被调用的 `reduction_state` 或 local combine 语义定义。

DDF IR：

```mlir
ddf.move.write_notify %src -> core(%dst).slot[%slot],
    incr core(%dst).counter[%ctr],
    tag=(%src_id, %segment_id, %epoch)

ddf.on_arrive %stream as (%src, %segment, %payload) {
  %state1 = ddf.reduce.merge @attn_online_state %state, %payload
}

ddf.wait %ctr, %expected
```

verifier 命中规则：slot 生命周期、counter producer 数量、source tag、epoch 和 consumer drain order 必须配平。

HW lowering：远端 L1 write + notify、event wait、local merge kernel；`wait` 只等指定 counter，不是全局 barrier。

对应 IR 规则：event-driven pipeline、source tag 与 counter 不合并、fallback `write_notify` 是合法 lowering。

### Case 2.11：HW 地址规律如何反向约束 DDF 描述

本例说明一个核心问题：DDF 层不能只保留抽象的 `cc.allgather` 名称。HW 层的 NoC collective 指令通常不是任意 send/recv，它往往要求参与 core、源地址、目标地址、payload size 和写入 layout 具有一定规律。

因此，硬化 collective 的地址规律要求会反向约束 DDF：DDF 必须让这些规律可表达、可推导、可验证。

#### 2.11.a Alg 层只表达逻辑分布意图

例如：

```text
X: [M, N]
placement intent = shard(axis=0)
consumer requires repl view
```

Alg 层只说明：

```text
X 逻辑上沿 M 轴切分；
后续 consumer 需要完整 X。
```

Alg 层不描述：

```text
core group；
NoC 指令；
src/dst 地址；
payload size；
alignment；
ring / tree / multicast topology。
```

#### 2.11.b DDF 层必须补出“可映射”的 movement 描述

如果 DDF 只写：

```mlir
%y = ddf.cc.allgather %x
```

这还不够。HW lowering 无法判断它是否能映射到硬化 `hw.noc.allgather`。

DDF 至少需要能说明：

```text
哪些 core 参与；
每个 core 拥有哪段逻辑 slice；
每个 core 发送多少数据；
目标端按什么顺序拼接；
源 / 目标 layout 是否规则；
是否存在不规则 tail；
如果不能硬化，允许什么 fallback。
```

这可以通过 `CollectiveDescriptor` 表达，但本例的重点不是字段本身，而是：

```text
DDF 必须证明这个 allgather 是规则的，
或者显式承认它不规则并选择 fallback。
```

#### 2.11.c 两种结果

情况一：DDF 能证明地址规律满足硬件要求。

```text
shard_scheme = block
per-core payload = uniform
dst layout = concat_by_core_order
src/dst alignment satisfies HW requirement
core group is regular
```

则可映射为：

```text
cc.allgather -> hw.noc.allgather
```

情况二：DDF 发现地址不规则。

```text
per-core slice size 不一致；
src stride 不规则；
dst layout 需要复杂 permute；
tail 不能满足 payload/alignment 要求。
```

则不能假装仍然是同一个可硬化 allgather。DDF 必须选择：

```text
pack -> hw.noc.allgather -> unpack
regular body -> hw.noc.allgather, tail -> write_notify fallback
直接 write_notify fallback
或要求上层改变 tiling / placement
```

#### 2.11.d 本例要点

```text
NoC 硬化 collective 的地址规律要求，不只是 HW 层内部细节。
它会反向约束 DDF 的 placement 细化、tiling、layout、owner mapping 和 movement 描述。

DDF 的职责不是让用户手写通信脚本，
而是把 Alg 层的抽象分布意图转化为 HW 层可判断的分布式数据流描述。
```

对应 IR 规则：

```text
CollectiveDescriptor 用于描述 DDF movement 的可映射性；
verifier 检查该 movement 是否满足硬化 collective 的合法性；
cost model 在合法实现之间选择 hw collective、pack/unpack、tail split 或 fallback。
```

### Case 2.12：RMSNorm：装得下但仍不作为 opaque op

RMSNorm 是一个重要反例：它的 hidden 维通常可以装进本核 L1，因此从容量角度看，不一定需要 streaming 或跨核 movement。但它仍不应该作为 DDF opaque op。

原因不是硬件合法性，而是抽象边界：

```text
RMSNorm = map(square) + reduction_state(sum_sq) + finalize(rsqrt / scale)
```

如果把它固化为 `ddf.rmsnorm` 黑盒，就会隐藏：

- `sum_sq` state；
- `finalize` 中 eps 放置、rsqrt、scale 的融合边界；
- LayerNorm / QK-norm / norm-scale fusion 等变体；
- placement 对是否需要 cross-core merge 的影响。

Alg 语义定义：

```text
@rms_state:
  fields = (count, sum_sq)

update(state, x_tile):
  count += numel(x_tile)
  sum_sq += sum(x_tile * x_tile)

merge(a, b):
  count = count_a + count_b
  sum_sq = sum_sq_a + sum_sq_b

finalize(x, state):
  x * rsqrt(sum_sq / count + eps) * gamma
```

placement 影响：

```text
x: repl
  每个 core 都有完整 hidden vector，可本地 update / finalize，
  不触发 cross-core merge。

x: shard(axis=H)
  每个 core 只有局部 sum_sq；
  dense finalize 前必须先 cc.reduce @rms_state 或等价 sum_sq merge。
```

DDF 数据流描述：

```mlir
%state0 = ddf.reduce.init @rms_state
%state1 = ddf.reduce.update @rms_state %state0, %x_tile
%state_full = ddf.cc.reduce %state1 { state = @rms_state }
%y = ddf.reduce.finalize @rms_state %x, %state_full
```

对应 IR 规则：`reduction_state` 与 placement 正交；同一个 `reduction_state` 在 `repl` placement 下可以零 movement，在 `shard` placement 下才触发 cross-core merge。RMSNorm 不作为 opaque op，不是因为它一定装不下，而是因为 Alg 层需要暴露 `reduction_state`、`finalize` 和 placement 这些可组合边界。

## 3. 综合算子示例

本节不重新定义基础规则，只展示 FFN、FlashAttention、KV shard decode、Ring movement 和 movement 一等性的对照如何组合前文 case。

### Case 3.1：FFN 权重过大

Spec 数学规格 / 目标语义：FFN / MoE expert projection 的目标是若干 matmul、activation 和 down projection 组合。

Alg 算子算法语义：decode 纯权重路径中，单 token 激活小，主要容量压力来自权重。Alg 层只展开 FFN 逻辑数据流和 placement intent，不写通信脚本：

```text
u = x @ W_up
g = x @ W_gate
h = swiglu(u, g)
y = h @ W_down
```

本 Case 采用：`x` 保持 `repl@l1`；`W_up / W_gate` 沿 intermediate 输出轴 split-n，产生最终 shard；`swiglu` 是 owner-preserving local map；`W_down` 沿 intermediate 收缩轴 split-k，输出 `partial<inter,sum>`。`sum` 是退化 `reduction_state`，`merge(a,b)=a+b`，`finalize=identity`。

若 down projection 改为沿 hidden 输出轴 split-n，Alg 层只暴露 consumer 对完整 intermediate 的需求，DDF 再决定派生 `cc.allgather` 或改写为 shard-aware consumer。

输入 dtensor / placement：

```text
x       : [1, hidden], repl@l1
w_up    : [hidden, inter], shard<n>@local_dram
w_down  : [inter, hidden], shard<k>@local_dram
partial : [1, hidden], partial<k,sum>@l1
```

DDF IR：

```mlir
%h_shard = ddf.stream axis=inter {
^tile(%i):
  %wu, %wg = ddf.move.dram_to_l1 %w_up[%i], %w_gate[%i]
  %u = ddf.k.matmul %x, %wu
  %g = ddf.k.matmul %x, %wg
  %h = ddf.k.swiglu %u, %g
  ddf.yield %h
}

%partial = ddf.k.matmul %h_shard, %w_down_k
           : shard<inter>@l1, shard<inter>@l1 -> partial<inter,sum>@l1

%out = ddf.cc.reduce %partial, @sum, out=repl
```

verifier 命中规则：split-n shard 不是 partial；split-k partial 必须 reduce；中间激活和 partial state 驻留 L1。

HW lowering：权重经 local DRAM prefetch / DMA 进入 L1；GEMM / SwiGLU 是本地 tile compute；末端 `cc.reduce @sum` 可用硬化 reduce 或 fallback tree。

对应 IR 规则：权重 shard、placement propagation、`partial<k,sum>`、`cc.reduce @sum`、S0/S1/S2 overlap。

### Case 3.2：FlashAttention 中间分数过大

本 Case 使用 FlashAttention 作为算法场景名；可执行 IR 中没有 opaque `attention` 或 `softmax` primitive。

Spec 数学规格 / 目标语义：

```text
O = softmax(QK^T)V
```

该公式只说明 reference semantics，不是 Alg primitive，也不是 DDF op。

Alg 算子算法语义：Alg 层不把 FlashAttention 表达为 opaque `attention` op，而是把它拆成 stream axis、local tile map 和显式 `reduction_state` 语义定义：

- 归约 / streaming 轴是 KV / `Sk`，完整 `QK^T` 不 materialize。
- `Q` 在本核可见；`K_tile` / `V_tile` 沿 `Sk` 逐块进入 update。
- 每个 query row 携带一个恒定大小 state `(m,l,acc)`。
- `update` 只描述本地数学：计算当前 score tile，做 running-max 对齐，更新 `l` 和 `acc`。
- `merge` 只描述两个已成形 state 的数学合并；是否跨核、按树还是按 ring 合并，是 DDF 的实例化问题。
- `finalize` 只在完整 `Sk` 语义完成后执行 `acc / l`。

显式定义 `@attn_online_state`：

```text
ddf.reduction_state @attn_online_state {
  fields = (m, l, acc)

  init:
    m = -inf
    l = 0
    acc = 0

  update(state, Q, K_tile, V_tile):
    score = Q · K_tile^T
    m_new = max(m, rowmax(score))
    old_scale = exp(m - m_new)
    p = exp(score - m_new)
    l_new = l * old_scale + rowsum(p)
    acc_new = acc * old_scale + p @ V_tile
    return (m_new, l_new, acc_new)

  merge(state_a, state_b):
    m = max(m_a, m_b)
    l = l_a * exp(m_a - m) + l_b * exp(m_b - m)
    acc = acc_a * exp(m_a - m) + acc_b * exp(m_b - m)
    return (m, l, acc)

  finalize(state):
    return acc / l

  semantic_tier = pairwise_tree
}
```

输入 dtensor / placement：

```text
Q: [B, H, Sq, D], repl@l1
K: [B, H, Sk, D], stream<Sk>@local_dram 或 shard<Sk>@local_dram
V: [B, H, Sk, Dv], stream<Sk>@local_dram 或 shard<Sk>@local_dram
```

DDF IR，单核容量 streaming：

```mlir
%state0 = ddf.reduce.init @attn_online_state

%state1 = ddf.stream axis=Sk, carry=%state0 {
^tile(%j, %state):
  %K_tile, %V_tile = ddf.move.dram_to_l1 %K[%j], %V[%j]
  %state_next = ddf.reduce.update @attn_online_state
                  %state, %Q, %K_tile, %V_tile
  ddf.yield %state_next
}

%O = ddf.reduce.finalize @attn_online_state %state1
```

DDF IR，KV cross-core shard：

```mlir
%state_partial = ddf.stream axis=Sk_local, carry=%state0 {
^tile(%j, %state):
  ...
  %next = ddf.reduce.update @attn_online_state
          %state, %Q, %K_tile, %V_tile
  ddf.yield %next
}

%state_merged = ddf.cc.reduce %state_partial
                { state = @attn_online_state,
                  topology = tree_or_ring,
                  semantic_tier = pairwise_tree }

%O = ddf.reduce.finalize @attn_online_state %state_merged
```

verifier 命中规则：

- 不允许 materialize 完整 `QK^T`。
- `@attn_online_state` 必须是 Alg 层已定义语义，state 大小恒定。
- `ddf.reduce.update` / `ddf.cc.reduce` 只能实例化该 state。
- `cc.reduce {state=@attn_online_state}` 不默认 lowering 到 `hw.noc.reduce(op=sum)`。

HW lowering：本核部分是 tile matmul、rowmax / exp / rowsum、acc rescale、local DRAM prefetch；跨核 state merge 需要 programmable merge node、runtime hook，或 `write_notify + local merge` fallback。

对应 IR 规则：Spec/Alg/DDF/HW 分层、`reduction_state` Alg 语义定义、capacity streaming、cross-core merge、user-defined merge lowering 边界。

### Case 3.3：KV shard decode：local update + cross-core state merge

Spec 数学规格 / 目标语义：每个 query 的最终输出仍等价于：

```text
O = softmax(QK^T)V
```

该公式只作为 reference semantics，不是 Alg / DDF opaque op。

本例关注 decode 场景下的 KV ownership：`K/V cache` 沿 sequence 轴切分到多个 core，每个 core 只拥有本地 `S_local` 段。由于每个 core 只能基于本地 KV 片段计算一段 partial attention state，因此最终输出前必须把这些 state 按 `@attn_online_state.merge` 合并。

Alg 算子算法语义：

```text
Q: 通常为 repl，或 broadcast 到 KV shard owners
K/V cache: shard(axis=S)
state: @attn_online_state(m, l, acc)

每个 core 对本地 K/V segment 执行：
  state_local = fold(update, K_local, V_local)

所有 state_local 属于同一个逻辑 softmax 归约轴，
必须 merge 后才能 finalize。
```

DDF 数据流描述：

```mlir
%state_local = ddf.stream axis=Sk_local, carry=%state0 {
^tile(%j, %state):
  %next = ddf.reduce.update @attn_online_state
          %state, %Q, %K_tile, %V_tile
  ddf.yield %next
}

%state_global = ddf.cc.reduce %state_local {
  state = @attn_online_state,
  topology = tree_or_two_level,
  semantic_tier = pairwise_tree
}

%O = ddf.reduce.finalize @attn_online_state %state_global
```

分层解释：KV shard 首先带来的是 ownership 与 state merge 问题。DDF 可以选择 tree、two-level tree、ring merge 或 notify tree 等不同拓扑；但这些 topology 是 DDF / HW 层的选择，不属于 Alg 层语义。

HW 映射：

```text
local update:
  lowering 到本核 tile compute、local DRAM load / prefetch、L1 state update。

cross-core state merge:
  @attn_online_state 是多字段 state merge，通常不能直接映射为 hw.noc.reduce(op=sum)。
  可选择 programmable merge node、runtime hook 或 write_notify + local merge tree。
```

对应 IR 规则：

```text
KV shard 产生 per-core attention state；
@attn_online_state 的 update / merge / finalize 来自 Alg 语义定义；
DDF 层选择 state merge topology；
HW 层决定 programmable merge / notify fallback。
```

### Case 3.4：Ring movement：KV segment circulation as movement topology

本例关注的不是 KV shard 本身，而是当 K/V segment 需要在 core 间流动时，DDF 如何表达 ring movement 与 event-driven pipeline。

Ring 不是新的 attention 语义，也不是新的 `reduction_state`。Ring 只是 movement topology：它让 KV segment 沿 core 顺序传递，使每个 core 在收到当前 KV segment 后立即对自己的 `Q_local` 执行 `@attn_online_state.update`。

Alg 算子算法语义：

```text
对每个 Q_local，逻辑上需要 fold 所有 KV segments。
Alg 层不指定这些 KV segments 以 tree、ring、broadcast 还是 allgather 方式到达。
```

DDF 数据流描述：

```mlir
%state = ddf.ring axis=core, rounds=%P, slots=2,
                  carry=%state0, init_payload=%kv_local {
^round(%r, %kv_cur, %state_in):
  %state_next = ddf.reduce.update @attn_online_state
                %state_in, %Q_local, %kv_cur.K, %kv_cur.V

  ddf.move.write_notify %kv_cur -> next_neighbor,
      %slot[(%r + 1) mod 2],
      incr %nbr_ctr,
      tag=(%src_id, %r, %epoch)

  ddf.wait %my_ctr, 1
  %kv_next = ddf.slot_read %slot[(%r + 1) mod 2]

  ddf.yield (%kv_next, %state_next)
}
```

slot / counter / epoch：

```text
slot：接收方 L1 中的 KV segment 接收槽位；
counter：记录当前 round 需要的数据是否到达；
epoch：区分同一 slot 在不同流水轮次中的版本；
on_arrive / notify：让数据到达后即可被消费，而不是退化到全局 barrier。
```

HW 映射：

```text
若 ring order、payload、slot layout 满足硬件要求，可映射到硬化 NoC movement / multicast path；
否则 fallback 到 write_notify pipeline。
```

对应 IR 规则：

```text
ring 是 movement topology；
@attn_online_state 仍是 Alg 层定义的 state；
DDF 层负责 slot / counter / epoch / event pipeline；
HW 层负责 NoC movement 或 write_notify fallback。
```

### Case 3.5：为什么 movement 必须一等：helion / GPU / WSE 对照

本例说明为什么 WSE 不能把 movement 藏在 `attention` 参数或后端黑盒中，而必须把 `stream / ring / reduce_tree / allgather` 作为 DDF 层的一等 movement / topology。

helion / Triton / SIMT tile DSL 可以很好表达核内 tile loop：

```text
load K/V tile
score = dot(Q, K_tile)
online update m / l / acc
repeat
finalize acc / l
```

这覆盖的是核内容量 streaming：KV tile 在同一 program / CTA / core 内被流式消费，state 是 loop-carried 本地状态。

GPU split-KV / Flash-Decoding 需要跨 block combine 时，常见路径是每个 block 写出 partial state / partial output 到 global memory accum buffer，再启动独立 combine kernel 读回并归并。跨 block movement / combine 被 global memory 和 kernel boundary 承接，因此高层 tile DSL 不一定显式表达这一步。

WSE 的差异是没有核间共享 GM / HBM / global workspace。local DRAM 是每核私有，不能作为所有 core 共享的 partial buffer。跨核数据只能通过：

```text
L1 -> remote L1
NoC collective
write_notify / on_arrive
```

完成。因此，GPU 中可以藏在 global memory + 第二个 kernel 里的 movement，在 WSE 中必须进入 DDF：

| movement | 含义 | 是否跨核 | 典型用途 |
|---|---|---:|---|
| `stream` | 本核沿容量轴流式吃 tile | 否 | FlashAttention local KV stream |
| `ring` | KV segment 沿 core ring 流动 | 是 | prefill / KV circulation |
| `reduce_tree` | partial state 沿树合并 | 是 | decode KV shard state merge |
| `allgather / broadcast / multicast` | owner-changing movement 或复制视图 | 是 | shard -> repl，Q/KV 分发 |

对应 IR 规则：Spec 只给数学目标；Alg 定义 map / `reduction_state`；DDF 显式表达 movement topology；HW 决定 NoC collective、write_notify fallback 或 pack/unpack。

## 4. DeepSeek 轻量组合映射

### Case 4：DeepSeek decode 一层轻量组合映射

本节只做组合映射，说明模型模块如何落入前面 case；它不是第四类机制，也不新增独立 IR 规则。

L1 residency / placement 假设：

| 类别 | 默认 residency / placement |
|---|---|
| 大权重 | `shard@local_dram`，weight-stationary |
| KV cache / compressed KV | 沿 S 或压缩块 `shard<S>@local_dram` |
| 单 token 激活 / residual / HC 流 | `repl@l1` |
| 小权重 / norm / RoPE / gate | 可 `repl`，优先本地计算 |

轻量组合映射：

| 算子 / 模块 | 落入 case | 典型 Alg/DDF 表达 | 关键 movement / reduction |
|---|---|---|---|
| `wq_a` q 低秩下投影 | Case 2.1 / 3.1 | split-k matmul，`partial<k,sum>` | `cc.reduce @sum` |
| `wq_b` q 上投影 | Case 2.2 / 3.1 | split-n matmul，输出 shard | 必要时 `cc.allgather` |
| `wkv` 当前 token KV 投影 | Case 2.1 或本地变体 | repl 或 split-k | replica 免通信或 tiny reduce |
| RoPE | 本地 map | local compute | 无 |
| indexer 压缩+打分 | Open Issues | data-dependent dispatch / selection | 后续 dispatch 扩展，不当作 `reduction_state` |
| 稀疏注意力 over top blocks | Case 3.2 / 3.3 / 3.4 | `@attn_online_state` + KV shard / ring movement | `cc.reduce {state=@attn_online_state}` 或 ring movement |
| `wo_a` / `wo_b` 输出投影 | Case 2.1 / 3.1 | split-k down projection | `cc.reduce @sum` |
| MoE gate | 本地 map | repl router | 无或 tiny movement |
| MoE expert FFN | Case 3.1 | up/gate split-n，down split-k | expert partial 合并一次 reduce |
| RMSNorm / residual / HC | 本地 map / small reduce | repl@l1 | 无或本地 sum |

### DeepSeek V4 realism note：HC、稀疏 attention 与 indexer

前文 case 使用 FFN / FlashAttention / KV shard / Ring 说明语言机制。真实 DeepSeek V4 映射还需要注意几个现实性差异，避免把它画成朴素 dense attention。

1. **HC / residual stream shape**：原始分析中 DeepSeek V4 的残差流不是普通 `[B, S, H]` 一路到底，而存在类似 `[1, 1, 4, 7168]` 的超连接 / 分组形态。画数据路径时应避免把所有激活都画成单一 dense vector。
2. **attention 不是 dense over full S**：某些层不是对完整 128K KV 做 dense attention，而是通过压缩、索引或 top-k 机制选择部分 KV 行，例如 top-1152 一类稀疏访问模式。KV shard case 表达的是“KV ownership + state merge”的机制，不等于完整描述 DeepSeek 的所有 sparse selection。
3. **ratio=128 与 ratio=4 层行为不同**：ratio=128 层可直接使用压缩缓存；ratio=4 层可能多 indexer / index-head 路径，从压缩块中选择更细粒度 KV。这类 indexer 更接近 data-dependent dispatch，不应伪装成普通 `reduction_state`。
4. **WSE 256 核下 KV / compressed cache / indexer cache 不宜全复制**：这些大状态更自然沿 sequence / compressed-block 维度 shard，由此触发 Q broadcast / multicast、local state update、cross-core state merge，以及 indexer 相关的后续 dispatch 扩展。

本 note 不展开完整 DeepSeek 全层走查，只提醒：真实模型映射不是朴素 dense attention，而是 sparse KV ownership、state merge 与 indexer / dispatch 扩展的组合。

对应 IR 规则：DeepSeek decode 一层由基础 movement、`partial` 解析、`@attn_online_state` streaming / merge、owner-preserving local transform 和 event pipeline 组合而成；top-k block selection 与 MoE routing 是数据依赖 dispatch，本文仍列为正交开放问题，不把它们当作新的容量场景。

## 5. 覆盖表

| IR 规则 | 基础 case | 综合 case | DeepSeek 映射 |
|---|---|---|---|
| `shard` 与 `partial` 区分 | 2.1, 2.2, 2.3 | 3.1 | `wq_a` / `wq_b` / `wo` |
| `partial` 必须 reduce | 2.1, 2.3 | 3.1 | 输出投影、expert down |
| `cc.allgather` 是 movement | 2.2, 2.3, 2.7 | 3.1 | split-n consumer demand |
| owner-preserving shape/layout | 2.4, 2.6, 2.8, 2.12 | 本地 map / norm | RoPE / local transform |
| owner-changing 必须 movement | 2.5, 2.7 | 3.1 consumer demand | shard 到 repl 的派生 movement |
| tensor broadcast 与 NoC broadcast 区分 | 2.6, 2.8 | bias / residual local map | 小权重 / bias local use |
| `reduction_state` 属于 Alg 层 | 2.9, 2.12 | 3.2, 3.3, 3.4, 3.5 | sparse attention state merge |
| `@attn_online_state` 非 DDF builtin | 2.9 | 3.2, 3.3, 3.4 | sparse attention |
| DDF `cc.reduce` vs HW `hw.noc.reduce` | 2.9 | 3.1, 3.2, 3.3 | sum reduce / attention state merge |
| KV shard decode / per-core state merge | 2.9 | 3.3 | KV shard state merge |
| programmable merge / runtime hook / notify fallback | 2.9, 2.10 | 3.2, 3.3 | KV shard state merge |
| event-driven pipeline | 2.10 | 3.4, 3.5 | ring / fallback movement |
| Ring movement / slot-counter-epoch | 2.10 | 3.4, 3.5 | ring movement |
| 硬件 NoC collective 一等能力 | 2.1, 2.2, 2.7, 2.8, 2.9 | 3.1, 3.4, 3.5 | 结构性 collective |
| HW 地址规律反向约束 DDF movement 描述 | 2.11 | 3.1, 3.4, 3.5 | split-n allgather / ring movement |
| `CollectiveDescriptor` / 可映射性 | 2.11 | 3.1, 3.4, 3.5 | split-n allgather / ring movement |
| `MovementPlan` | 2.5 | owner-changing transform | transpose / redistribute |
| regular body + irregular tail | 2.11 | 3.1 consumer demand | 不整除 shard / tail fallback |
| lowering_policy / fallback_policy | 2.11 | 3.4, 3.5 ring fallback | allgather / ring / sparse movement |
| RMSNorm 装得下仍不 opaque | 2.12 | 本地 map / norm | RMSNorm / residual |
| DeepSeek V4 realism note | - | - | HC / sparse attention / indexer |

这些示例覆盖三类容量压力：权重、中间值、输入 / KV。数据依赖 dispatch 是另一根轴，放在开放问题中处理。
