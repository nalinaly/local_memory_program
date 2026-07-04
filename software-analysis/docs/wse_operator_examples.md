# WSE 算子示例 Casebook

## 1. 示例文档定位与阅读方式

本文是 [wse_ir_and_hardware_mapping.md](./wse_ir_and_hardware_mapping.md) 的示例手册，不是新的设计说明，也不是算法教程。每个示例从 L0 数学规格或 L1 算子算法语义出发，展示 placement propagation 如何产生 `shard`、`partial` 或 owner-changing，L2 ddf IR 如何显式表达 movement / reduction / event，L3 如何 lowering 到 local tile compute、DMA、NoC collective 或 fallback `write_notify`。

本文中 `softmax` / `attention` 只作为 L0 reference semantics 或算法场景名出现，不作为 L1 DSL primitive，也不作为 L2 opaque op。进入 L2 前，相关语义必须展开为 `reduction_state`、stream、placement 与 movement。

每个 Case 使用压缩模板：

- L0 数学规格 / 目标语义；
- L1 算子算法语义；
- 输入 dtensor / placement；
- placement propagation / owner mapping；
- L2 ddf IR；
- verifier 命中规则；
- L3 hardware lowering；
- 对应 IR 规则。

## 2. 基础 IR 规则示例

### Case 2.1：matmul split-k 产生 `partial<k,sum>`

L0 数学规格 / 目标语义：`Y = X @ W`。

L1 算子算法语义：沿收缩轴 `k` 切权重和计算，每核只产生一段 partial sum。`sum` 是退化的 `reduction_state`。

输入 dtensor / placement：

```text
X : [M, K], repl@l1
W : [K, N], shard<k>@local_dram
Yp: [M, N], partial<k,sum>@l1
```

L2 ddf IR：

```mlir
%yp = ddf.k.matmul %x, %w_k
      : repl@l1, shard<k>@l1 -> partial<k,sum>@l1

%y = ddf.cc.reduce %yp, @sum, out=repl
```

verifier 命中规则：

- `partial<k,sum>` 被 dense / repl consumer 使用前必须由 `cc.reduce @sum` 或 reduce-scatter 解析。
- `local_dram` 权重必须先通过 `move.dram_to_l1` / `prefetch` 进入本核 L1。

L3 hardware lowering：`ddf.k.matmul` lowering 为 tile GEMM；`cc.reduce @sum` 可 lowering 到 `hw.noc.reduce(op=sum)`、固定树或 notify fallback。

对应 IR 规则：placement closure、`partial` 解析、`cc.reduce` lowering contract、L1 residency。

### Case 2.2：matmul split-n 产生 `shard<n>` 而非 partial

L0 数学规格 / 目标语义：`Y = X @ W`。

L1 算子算法语义：沿输出轴 `n` 切权重，每核计算最终输出列段。该切法本身不欠一次 sum reduce。

输入 dtensor / placement：

```text
X : [M, K], repl@l1
W : [K, N], shard<n>@local_dram
Y : [M, N], shard<n>@l1
```

L2 ddf IR：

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

verifier 命中规则：`shard<n>` 到 `repl` 是 movement demand，不是 partial reduce；`cc.allgather` 不做算术 combine。

L3 hardware lowering：`cc.allgather` 可 lowering 到 `hw.noc.allgather`、broadcast / multicast 组合、ring / tiled stream，或 fallback `write_notify`。

对应 IR 规则：`shard` 与 `partial` 区分、consumer demand 派生 movement、`cc.allgather` 不默认普通 load/store。

### Case 2.3：不能用 allgather 把 partial 当作最终 dense value

L0 数学规格 / 目标语义：split-k matmul 的最终值是所有 `k` shard partial 的 sum。

L1 算子算法语义：partial 是一笔未完成的算术债务。收集 partial 片段不等于完成归约。

L2 ddf IR：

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

L3 hardware lowering：若使用 `cc.reduce @sum`，可走硬化 reduce；若先 gather 再 local reduce，则 allgather 和本地 reduce 都必须显式存在。

对应 IR 规则：placement closure、partial debt、allgather movement 与 reduce arithmetic 的边界。

### Case 2.4：owner-preserving transpose

L0 数学规格 / 目标语义：`Y[j,i] = X[i,j]`。

L1 算子算法语义：只改变每核本地 tile 的逻辑轴顺序，不改变元素 owner core。

输入 dtensor / placement：

```text
X: [M, N], placement = shard(axis=0)
Y: [N, M], placement = shard(axis=1)
```

placement propagation / owner mapping：

```text
owner_in(X[i,j]) == owner_out(Y[j,i])
```

L2 ddf IR：

```mlir
%y = ddf.local_transpose %x
     { perm = [1, 0] }
```

verifier 命中规则：local / layout-only transform 必须 owner-preserving。

L3 hardware lowering：local tile transpose、view / stride change 或本地 copy，不发起跨核 movement。

对应 IR 规则：owner-preserving shape/layout transform、local transpose、禁止隐式 redistribution。

### Case 2.5：owner-changing transpose

L0 数学规格 / 目标语义：`Y[j,i] = X[i,j]`。

L1 算子算法语义：输出 placement 要求元素换 owner，不能作为普通 transpose lowering。

输入 dtensor / placement：

```text
X: [M, N], placement = shard(axis=0)
Y: [N, M], placement = shard(axis=0)
```

placement propagation / owner mapping：

```text
owner_in(X[i,j]) != owner_out(Y[j,i])
```

L2 ddf IR：

```mlir
%t = ddf.local_transpose %x
     { perm = [1, 0] }

%y = ddf.redistribute %t
     { from = shard(axis=1), to = shard(axis=0) }
```

verifier 命中规则：owner-changing transform 必须显式包含 `ddf.redistribute`、`cc.alltoall`、`cc.permute` 或等价 movement。

L3 hardware lowering：优先使用可匹配地址规律的 NoC / collective path；不满足时用 `write_notify` + slot / counter fallback。

对应 IR 规则：owner-changing transform、redistribution 显式化、NoC movement 不能隐式依赖 GM / global memory。

### Case 2.6：owner-preserving tensor broadcast

L0 数学规格 / 目标语义：`y[i,k] = x[i]`。

L1 算子算法语义：tensor broadcast 是 shape 语义；当生成本核输出 shard 所需输入已在本核时，可 local lowering。

输入 dtensor / placement：

```text
x: [M, 1], placement = shard(axis=0)
y: [M, N], placement = shard(axis=0)
```

L2 ddf IR：

```mlir
%y = ddf.local_broadcast %x
     { from_shape = [M, 1], to_shape = [M, N] }
```

verifier 命中规则：本核必须拥有生成本地 output shard 所需的 `x`。

L3 hardware lowering：local vector / tile broadcast，不使用 NoC。

对应 IR 规则：tensor broadcast 与 NoC broadcast 区分、owner-preserving local broadcast。

### Case 2.7：owner-changing tensor broadcast

L0 数学规格 / 目标语义：`y[i,k] = x[i]`，输出需要 replica。

L1 算子算法语义：每核原本只拥有 `x` 的一段，但输出要求每核拥有完整 `[M,N]`，因此必须先 movement。

输入 dtensor / placement：

```text
x: [M, 1], placement = shard(axis=0)
y: [M, N], placement = repl
```

L2 ddf IR：

```mlir
%x_repl = ddf.cc.allgather %x
          { axis = M, group = %mesh }

%y = ddf.local_broadcast %x_repl
     { from_shape = [M, 1], to_shape = [M, N] }
```

verifier 命中规则：owner-changing tensor broadcast 不能隐式 lowering 为普通 shape op；movement 必须显式出现。

L3 hardware lowering：`cc.allgather` 可用 `hw.noc.allgather` / multicast / ring / notify fallback；local broadcast 在每核完成。

对应 IR 规则：owner-changing transform、`cc.allgather` 一等 movement、普通 load/store 不能替代跨核数据分发。

### Case 2.8：tensor broadcast 与 NoC broadcast 不是同一个 op

L0 数学规格 / 目标语义：`bias[N]` 扩展到本地 `x[M_local,N]`，或 root core 将 payload 发给一组 cores。

L1 算子算法语义：前者是 tensor shape 语义；后者是跨核 movement 语义。

L2 ddf IR：

```mlir
%bias_local = ddf.local_broadcast %bias_repl
              { from_shape = [N], to_shape = [M_local, N] }

%payload_repl = ddf.cc.broadcast %payload
                { root = %core0, group = %row_group }
```

verifier 命中规则：`ddf.local_broadcast` 必须 owner-preserving；`ddf.cc.broadcast` 必须检查 group、receive layout、slot / buffer 和硬件 collective compatibility。

L3 hardware lowering：local tensor broadcast 是 tile compute；NoC broadcast 可 lowering 到 `hw.noc.broadcast` / multicast / notify fallback。

对应 IR 规则：shape semantics 与 communication semantics 分离、NoC broadcast / multicast 是硬件一等能力。

### Case 2.9：`cc.reduce @sum` 与 `cc.reduce @attn_online_state`

L0 数学规格 / 目标语义：二者都在消解 partial，但 `sum` 是硬件常见原生归约，`@attn_online_state` 是 L1 定义的多字段 state merge。

L1 算子算法语义：

```text
@sum:
  merge(a,b) = a + b
  finalize = identity

@attn_online_state:
  fields = (m,l,acc)
  merge = max 对齐后 rescale l/acc 并合并
  finalize = acc / l
```

L2 ddf IR：

```mlir
%y = ddf.cc.reduce %yp, @sum, out=repl

%merged = ddf.cc.reduce %state_partial
          { state = @attn_online_state,
            topology = tree_or_ring,
            semantic_tier = pairwise_tree }
```

verifier 命中规则：`state=@attn_online_state` 必须引用 L1 已定义 state；semantic tier 必须与 reduce topology 和到达顺序匹配。

L3 hardware lowering：

| L2 op | L3 lowering |
|---|---|
| `cc.reduce @sum` | `hw.noc.reduce(op=sum)` / fixed tree / notify fallback |
| `cc.reduce @attn_online_state` | programmable merge node / runtime hook / `write_notify + local merge` |

对应 IR 规则：`reduction_state` 属于 L1；L2 只实例化 merge；`cc.reduce @attn_online_state` 不默认 lowering 到 `hw.noc.reduce(op=sum)`。

### Case 2.10：`on_arrive` / notify 最小模式

L0 数学规格 / 目标语义：多个 producer 的片段到达后，receiver 按 source-tagged stream 做本地 fold。

L1 算子算法语义：consumer 声明可流式 fold，并给出被调用的 `reduction_state` 或 local combine contract。

L2 ddf IR：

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

L3 hardware lowering：远端 L1 write + notify、event wait、local merge kernel；`wait` 只等指定 counter，不是全局 barrier。

对应 IR 规则：event-driven pipeline、source tag 与 counter 不合并、fallback `write_notify` 是合法 lowering。

## 3. 综合算子示例

### Case 3.1：FFN 权重过大

L0 数学规格 / 目标语义：FFN / MoE expert projection 的目标是若干 matmul、activation 和 down projection 组合。

L1 算子算法语义：decode 纯权重路径中，单 token 激活小，主要容量压力来自权重。L1 需要展开的是 FFN 的逻辑数据流和 placement intent，而不是通信脚本：

```text
u = x @ W_up
g = x @ W_gate
h = swiglu(u, g)
y = h @ W_down
```

本 Case 采用如下 L1 intent：

- `x` 是单 token / 小 batch 激活，保持 `repl@l1`，作为多个本地 matmul 的输入。
- `W_up` / `W_gate` 沿 intermediate 输出轴切分，产生 `u_shard`、`g_shard` 和 `h_shard`。这一步是 split-n，输出是最终 shard，不是 partial。
- `swiglu` 是 owner-preserving local map，消费同 owner 的 `u_shard` / `g_shard`，产生同 placement 的 `h_shard`。
- `W_down` 选择沿 intermediate 收缩轴切分，让每核消费本地 `h_shard` 和本地 `W_down` tile，输出 `partial<inter,sum>`。
- `sum` 是 L1 声明的退化 `reduction_state`：`merge(a,b)=a+b`，`finalize=identity`。

L1 到此只说明 tensor 逻辑、placement intent、local map 和 `partial` / `sum` 合同；它不手写 `cc.reduce`、NoC group、slot、counter 或 prefetch。若选择另一种 down projection placement，例如沿 hidden 输出轴 split-n，则 L1 会暴露 consumer 对完整 intermediate 的需求，L2 再决定是否派生 `cc.allgather` 或改写为 shard-aware consumer。

输入 dtensor / placement：

```text
x       : [1, hidden], repl@l1
w_up    : [hidden, inter], shard<n>@local_dram
w_down  : [inter, hidden], shard<k>@local_dram
partial : [1, hidden], partial<k,sum>@l1
```

L2 ddf IR：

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

L3 hardware lowering：权重经 local DRAM prefetch / DMA 进入 L1；GEMM / SwiGLU 是本地 tile compute；末端 `cc.reduce @sum` 可用硬化 reduce 或 fallback tree。

对应 IR 规则：权重 shard、placement propagation、`partial<k,sum>`、`cc.reduce @sum`、S0/S1/S2 overlap。

### Case 3.2：FlashAttention 中间分数过大

本 Case 使用 FlashAttention 作为算法场景名；可执行 IR 中没有 opaque `attention` 或 `softmax` primitive。

L0 数学规格 / 目标语义：

```text
O = softmax(QK^T)V
```

该公式只说明 reference semantics，不是 L1 primitive，也不是 L2 op。

L1 算子算法语义：L1 不把 FlashAttention 表达为 opaque `attention` op，而是把它拆成 stream axis、local tile map 和显式 `reduction_state` 合同：

- 归约 / streaming 轴是 KV / `Sk`，完整 `QK^T` 不 materialize。
- `Q` 在本核可见；`K_tile` / `V_tile` 沿 `Sk` 逐块进入 update。
- 每个 query row 携带一个恒定大小 state `(m,l,acc)`。
- `update` 只描述本地数学：计算当前 score tile，做 running-max 对齐，更新 `l` 和 `acc`。
- `merge` 只描述两个已成形 state 的数学合并；是否跨核、按树还是按 ring 合并，是 L2 的实例化问题。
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

L2 ddf IR，单核容量 streaming：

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

L2 ddf IR，KV cross-core shard：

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
- `@attn_online_state` 必须是 L1 已定义合同，state 大小恒定。
- `ddf.reduce.update` / `ddf.cc.reduce` 只能实例化该 state。
- `cc.reduce {state=@attn_online_state}` 不默认 lowering 到 `hw.noc.reduce(op=sum)`。

L3 hardware lowering：本核部分是 tile matmul、rowmax / exp / rowsum、acc rescale、local DRAM prefetch；跨核 state merge 需要 programmable merge node、runtime hook，或 `write_notify + local merge` fallback。

对应 IR 规则：L0/L1/L2/L3 分层、`reduction_state` L1 合同、capacity streaming、cross-core merge、user-defined merge lowering 边界。

### Case 3.3：KV shard / Ring movement

L0 数学规格 / 目标语义：每个 query 看到完整 KV 逻辑序列，输出等价于 L0 reference semantics。

L1 算子算法语义：KV shard / ring 的 L1 展开要把“谁拥有哪段逻辑序列”和“输出由谁负责”说清楚，但仍不指定 NoC 拓扑。

decode 形态：

- `Q` 是当前 token query，通常以 `repl@l1` 被每个 KV shard owner 使用。
- `K/V cache` 沿 seqlen / `S` 切分，每个 core 只拥有一段 `S_local`。
- 每个 core 对自己的 `S_local` 执行 `@attn_online_state.update`，得到一个覆盖本地 KV 段的 state。
- 这些 per-core state 是同一个逻辑 softmax 归约轴上的 partial state，必须按 `@attn_online_state.merge` 合并后才能 `finalize`。
- L1 声明 merge 的 semantic tier，例如 `pairwise_tree`；具体 tree、ring 或 fallback notify tree 属于 L2/L3。

prefill / ring 形态：

- `Q` 和 `K/V` 都可沿 seqlen shard；每个 core 负责自己 `Q_local` 对应的输出 rows。
- 对某个 `Q_local` 来说，语义上仍要 fold 全部 KV 段；L1 只表达“对所有 KV segments 做同一个 `@attn_online_state.update` fold”。
- KV 段以什么顺序、经哪条邻接关系到达，是 L2 `ddf.ring` / event pipeline 的事。
- ring 是 movement topology，不是新的 `reduction_state`；每轮到达的 payload 只触发本核 state update。

输入 dtensor / placement：

```text
Q: repl 或 shard<Sq>@l1
K/V cache: shard<S>@local_dram
state: @attn_online_state@l1
```

L2 ddf IR，decode merge tree：

```mlir
%state_local = ddf.stream axis=Sk_local, carry=%state0 {
^tile(%j, %state):
  ...
  %next = ddf.reduce.update @attn_online_state
          %state, %Q, %K_tile, %V_tile
  ddf.yield %next
}

%state_global = ddf.cc.reduce %state_local
                { state = @attn_online_state,
                  topology = tree,
                  semantic_tier = pairwise_tree }

%O = ddf.reduce.finalize @attn_online_state %state_global
```

L2 ddf IR，prefill ring：

```mlir
%state = ddf.ring axis=core, rounds=%P, slots=2,
                  carry=%state0, init_payload=%kv_local {
^round(%r, %kv_cur, %state_in):
  ddf.move.write_notify %kv_cur -> next_neighbor,
      %slot[(%r + 1) mod 2], incr %nbr_ctr,
      tag=(%src_id, %r, %epoch)

  %state_next = ddf.reduce.update @attn_online_state
                %state_in, %Q_local, %kv_cur.K, %kv_cur.V

  ddf.wait %my_ctr, 1
  %kv_next = ddf.slot_read %slot[(%r + 1) mod 2]
  ddf.yield (%kv_next, %state_next)
}
```

verifier 命中规则：`ddf.ring` 按轮展开检查有限轮、`slots >= 2`、slot / counter / epoch 配平；decode state merge 的 semantic tier 与 topology 匹配。

L3 hardware lowering：decode tree 可使用 programmable merge / runtime hook / notify tree；ring 用 NoC movement 或 `write_notify` 传递 payload，local update 仍是本核 tile compute。

对应 IR 规则：movement topology 与 `reduction_state` 分离、ring 不是 state、本地 update 与跨核 merge 分层、event pipeline。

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

| 算子 / 模块 | 落入 case | 典型 L1/L2 表达 | 关键 movement / reduction |
|---|---|---|---|
| `wq_a` q 低秩下投影 | Case 2.1 / 3.1 | split-k matmul，`partial<k,sum>` | `cc.reduce @sum` |
| `wq_b` q 上投影 | Case 2.2 / 3.1 | split-n matmul，输出 shard | 必要时 `cc.allgather` |
| `wkv` 当前 token KV 投影 | Case 2.1 或本地变体 | repl 或 split-k | replica 免通信或 tiny reduce |
| RoPE | 本地 map | local compute | 无 |
| indexer 压缩+打分 | Case 3.2 变体 | stream + L1-defined state | 必要时 state reduce |
| 稀疏注意力 over top blocks | Case 3.2 / 3.3 | `@attn_online_state` + KV shard | `cc.reduce {state=@attn_online_state}` 或 ring |
| `wo_a` / `wo_b` 输出投影 | Case 2.1 / 3.1 | split-k down projection | `cc.reduce @sum` |
| MoE gate | 本地 map | repl router | 无或 tiny movement |
| MoE expert FFN | Case 3.1 | up/gate split-n，down split-k | expert partial 合并一次 reduce |
| RMSNorm / residual / HC | 本地 map / small reduce | repl@l1 | 无或本地 sum |

对应 IR 规则：DeepSeek decode 一层由基础 movement、`partial` 解析、`@attn_online_state` streaming / merge、owner-preserving local transform 和 event pipeline 组合而成；top-k block selection 与 MoE routing 是数据依赖 dispatch，本文仍列为正交开放问题，不把它们当作新的容量场景。

## 5. 覆盖表

| IR 规则 | 基础 case | 综合 case | DeepSeek 映射 |
|---|---|---|---|
| `shard` 与 `partial` 区分 | 2.1, 2.2, 2.3 | 3.1 | `wq_a` / `wq_b` / `wo` |
| `partial` 必须 reduce | 2.1, 2.3 | 3.1 | 输出投影、expert down |
| `cc.allgather` 是 movement | 2.2, 2.3, 2.7 | 3.1 | split-n consumer demand |
| owner-preserving shape/layout | 2.4, 2.6, 2.8 | 本地 map / norm | RoPE / local transform |
| owner-changing 必须 movement | 2.5, 2.7 | 3.1 consumer demand | shard 到 repl 的派生 movement |
| tensor broadcast 与 NoC broadcast 区分 | 2.6, 2.8 | bias / residual local map | 小权重 / bias local use |
| `reduction_state` 属于 L1 | 2.9 | 3.2, 3.3 | sparse attention / indexer |
| `@attn_online_state` 非 L2 builtin | 2.9 | 3.2, 3.3 | sparse attention |
| programmable merge / runtime hook / notify fallback | 2.9, 2.10 | 3.2, 3.3 | KV shard state merge |
| event-driven pipeline | 2.10 | 3.3 | ring / fallback movement |
| 硬件 NoC collective 一等能力 | 2.1, 2.2, 2.7, 2.8, 2.9 | 3.1, 3.3 | 结构性 collective |

这些示例覆盖三类容量压力：权重、中间值、输入 / KV。数据依赖 dispatch 是另一根轴，放在开放问题中处理。
