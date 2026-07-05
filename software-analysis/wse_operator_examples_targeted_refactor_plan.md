# wse_operator_examples.md 定点修正执行计划：KV shard / Ring 拆分、reduce 边界澄清、lowerability 主旨收束

## 0. 本计划目的

本计划用于指导 Codex CLI 对当前 `docs/wse_operator_examples.md` 做一次**定点修正**。

本轮只改 examples 文档，原则上不修改主文档和 IR 规范文档，除非发现交叉引用编号必须同步。

目标不是继续扩写，而是修正当前 examples 中三处表达层次不够清晰的问题：

1. `Case 3.3：KV shard / Ring movement` 合并得过早，应拆开；
2. `Case 2.9：cc.reduce @sum 与 cc.reduce @attn_online_state` 表达含糊，应明确 DDF reduce 与 HW reduce 的边界；
3. `Case 2.11：collective lowerability 三种路径` 展开过细，应收束到“HW 地址规律反向约束 DDF 描述”这个核心。

---

## 1. 总体修改原则

### 1.1 只改 examples 文档

目标文件：

```text
docs/wse_operator_examples.md
```

除非目录或 README 有明确交叉引用需要同步，否则不要修改其他文件。

### 1.2 不新增理论大章节

不要把本轮修改扩写成新的规范。  
`wse_operator_examples.md` 的定位是 casebook，应通过 case 说明 IR 规则，而不是重新定义 IR 规范。

### 1.3 保持分层口径

全篇继续使用：

```text
Spec 数学规格层
Alg 算子算法语义层
DDF 分布式数据流层
HW 硬件映射层
```

不要使用 `L1` 指代语义层，避免和硬件 L1 混淆。

### 1.4 不重新引入“合同”术语

继续使用：

```text
语义定义
数据流描述
可映射性约束
集合通信描述符
跨核数据移动计划
```

不要把核心概念称为“合同”。

---

# Phase 1：拆分 Case 3.3 KV shard / Ring movement

## 2. 当前问题

当前 `Case 3.3：KV shard / Ring movement` 把两个不同层面的概念合并了：

```text
KV shard：
  placement / ownership 问题；
  重点是 K/V cache 谁拥有、Q 如何访问、partial attention state 如何合并。

Ring movement：
  movement topology / pipeline 问题；
  重点是 KV segment 如何在 core 间流动、slot/counter/epoch 如何支撑到达即消费。
```

合并后容易造成误解：

```text
KV shard 天然等于 ring；
ring 是 attention 语义的一部分；
KV shard 与 ring movement 是同一个机制。
```

这些都不准确。

## 3. 修改要求

将当前 `Case 3.3：KV shard / Ring movement` 拆成两个 case：

```text
Case 3.3：KV shard decode：local update + cross-core state merge
Case 3.4：Ring movement：KV segment circulation as movement topology
```

如果文档已有后续编号，请同步调整编号和覆盖表。

---

## 4. 新 Case 3.3：KV shard decode

### 4.1 标题

```text
### Case 3.3：KV shard decode：local update + cross-core state merge
```

### 4.2 本 case 主旨

本 case 只讲 KV shard 带来的 ownership 与 state merge 问题。

必须表达：

```text
KV shard 首先是 placement / owner 问题，不是 ring 问题。
K/V cache 沿 sequence 轴切分到多个 core 后，每个 core 只能基于本地 KV segment 计算 local attention state。
最终输出前，多个 local state 必须按 Alg 层定义的 @attn_online_state.merge 合并。
```

### 4.3 建议正文

可使用以下内容改写：

```markdown
### Case 3.3：KV shard decode：local update + cross-core state merge

#### Spec 数学规格 / 目标语义

每个 query 的最终输出仍等价于：

```text
O = softmax(QK^T)V
```

该公式只作为 reference semantics，不是 Alg / DDF opaque op。

#### 本例关注点

本例关注 decode 场景下的 KV ownership：`K/V cache` 沿 sequence 轴切分到多个 core，每个 core 只拥有本地 `S_local` 段。由于每个 core 只能基于本地 KV 片段计算一段 partial attention state，因此最终输出前必须把这些 state 按 `@attn_online_state.merge` 合并。

#### Alg 算子算法语义

```text
Q: 通常为 repl，或 broadcast 到 KV shard owners
K/V cache: shard(axis=S)
state: @attn_online_state(m, l, acc)

每个 core 对本地 K/V segment 执行：
  state_local = fold(update, K_local, V_local)

所有 state_local 属于同一个逻辑 softmax 归约轴，
必须 merge 后才能 finalize。
```

#### DDF 数据流描述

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

#### 分层解释

这里的关键点是：KV shard 首先带来的是 ownership 与 state merge 问题。DDF 可以选择 tree、two-level tree、ring merge 或 notify tree 等不同拓扑；但这些 topology 是 DDF / HW 层的选择，不属于 Alg 层语义。

#### HW 映射

```text
local update:
  lowering 到本核 tile compute、local DRAM load / prefetch、L1 state update。

cross-core state merge:
  @attn_online_state 是多字段 state merge，通常不能直接映射为 hw.noc.reduce(op=sum)。
  可选择 programmable merge node、runtime hook 或 write_notify + local merge tree。
```

#### 对应 IR 规则

```text
KV shard 产生 per-core attention state；
@attn_online_state 的 update / merge / finalize 来自 Alg 语义定义；
DDF 层选择 state merge topology；
HW 层决定 programmable merge / notify fallback。
```
```

### 4.4 不要写成

不要把 KV shard case 写成：

```text
KV shard = ring movement
```

不要把 ring 作为 KV shard 的唯一实现方式。

---

## 5. 新 Case 3.4：Ring movement

### 5.1 标题

```text
### Case 3.4：Ring movement：KV segment circulation as movement topology
```

### 5.2 本 case 主旨

本 case 只讲 ring movement 作为 movement topology。

必须表达：

```text
Ring 不是新的 attention 语义，也不是新的 reduction_state。
Ring 是一种 movement topology：KV segment 沿 core 顺序流动，接收方到达即消费，并继续转发。
```

### 5.3 建议正文

可使用以下内容改写：

```markdown
### Case 3.4：Ring movement：KV segment circulation as movement topology

#### 本例关注点

本例关注的不是 KV shard 本身，而是当 K/V segment 需要在 core 间流动时，DDF 如何表达 ring movement 与 event-driven pipeline。

Ring 不是新的 attention 语义，也不是新的 `reduction_state`。Ring 只是 movement topology：它让 KV segment 沿 core 顺序传递，使每个 core 在收到当前 KV segment 后立即对自己的 `Q_local` 执行 `@attn_online_state.update`。

#### Alg 算子算法语义

```text
对每个 Q_local，逻辑上需要 fold 所有 KV segments。
Alg 层不指定这些 KV segments 以 tree、ring、broadcast 还是 allgather 方式到达。
```

#### DDF 数据流描述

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

#### slot / counter / epoch

```text
slot：接收方 L1 中的 KV segment 接收槽位；
counter：记录当前 round 需要的数据是否到达；
epoch：区分同一 slot 在不同流水轮次中的版本；
on_arrive / notify：让数据到达后即可被消费，而不是退化到全局 barrier。
```

#### HW 映射

```text
若 ring order、payload、slot layout 满足硬件要求，可映射到硬化 NoC movement / multicast path；
否则 fallback 到 write_notify pipeline。
```

#### 对应 IR 规则

```text
ring 是 movement topology；
@attn_online_state 仍是 Alg 层定义的 state；
DDF 层负责 slot / counter / epoch / event pipeline；
HW 层负责 NoC movement 或 write_notify fallback。
```
```

### 5.4 不要写成

不要把 ring 写成：

```text
一种新的 reduction_state
```

也不要暗示：

```text
所有 KV shard decode 都必须用 ring。
```

---

# Phase 2：重写 Case 2.9 cc.reduce @sum 与 cc.reduce @attn_online_state

## 6. 当前问题

当前 `Case 2.9：cc.reduce @sum 与 cc.reduce @attn_online_state` 的边界不够清楚。

需要明确区分：

```text
DDF 层的 cc.reduce：
  统一表示跨 core 合并多个 partial / state。

HW 层的 hw.noc.reduce(op=sum/max/...)：
  表示硬件原生支持的少数内建归约指令。
```

因此：

```text
cc.reduce 不等于一定可以 lowering 到 hw.noc.reduce。
```

是否可硬化取决于：

```text
被合并对象；
merge 语义；
semantic tier；
payload / 地址 / core group；
硬件是否支持该 merge。
```

## 7. 修改要求

将 Case 2.9 改成更清楚的结构：

```text
Case 2.9：DDF cc.reduce 与 HW hw.noc.reduce 的边界
  2.9.a cc.reduce @sum
  2.9.b cc.reduce @attn_online_state
  2.9.c 本例要点
```

## 8. 推荐正文

可使用以下内容替换原 Case 2.9：

```markdown
### Case 2.9：DDF `cc.reduce` 与 HW `hw.noc.reduce` 的边界

本例区分两个容易混淆的概念：

```text
DDF 层的 cc.reduce：
  表示跨 core 合并多个 partial / state。

HW 层的 hw.noc.reduce(op=sum/max/...)：
  表示硬件原生支持的少数内建归约指令。
```

因此，`cc.reduce` 不等于一定可以 lowering 到 `hw.noc.reduce`。是否能硬化取决于被合并对象和 merge 语义。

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
```

## 9. 重点检查

修改后应确保读者能清楚理解：

```text
cc.reduce @sum 是 DDF reduce；
hw.noc.reduce(op=sum) 是一种可能的 HW lowering。

cc.reduce @attn_online_state 也是 DDF reduce；
但它通常不能 lowering 到 hw.noc.reduce(op=sum)。
```

---

# Phase 3：重写 Case 2.11 collective lowerability

## 10. 当前问题

当前 `Case 2.11：collective lowerability 三种路径` 展开了过多 descriptor 字段和路径，导致主旨不够突出。

用户真正要强调的是：

```text
因为 NoC 的硬化核间通信指令通常要求地址规律、payload 规律、core group 规律，所以 DDF 不能只写抽象 allgather / broadcast / reduce 名称，而必须让这些规律在 DDF 层可表达、可推导、可验证。
```

当前 case 应从“descriptor 字段展示”收束为：

```text
HW 地址规律如何反向约束 DDF 描述。
```

## 11. 修改要求

将 Case 2.11 标题改为：

```text
### Case 2.11：HW 地址规律如何反向约束 DDF 描述
```

或者：

```text
### Case 2.11：从抽象 allgather 到可映射的 DDF movement
```

推荐使用第一个标题。

本 case 只需要说明：

1. Alg 层只表达逻辑 placement；
2. DDF 层必须补出可映射的数据移动形状；
3. HW 层根据地址规律决定硬化或 fallback；
4. descriptor 是工具，不是主角。

## 12. 推荐正文

可使用以下内容替换原 Case 2.11：

```markdown
### Case 2.11：HW 地址规律如何反向约束 DDF 描述

本例说明一个核心问题：DDF 层不能只保留抽象的 `cc.allgather` 名称。因为 HW 层的 NoC collective 指令通常不是任意 send/recv，它往往要求参与 core、源地址、目标地址、payload size 和写入 layout 具有一定规律。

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
DDF 必须证明这个 allgather 是规则的，或者显式承认它不规则并选择 fallback。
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
verifier 检查该 movement 是否满足硬化 collective 的 legality；
cost model 在合法实现之间选择 hw collective、pack/unpack、tail split 或 fallback。
```
```

## 13. 修改重点

重写后，Case 2.11 不要变成：

```text
CollectiveDescriptor 字段大全
```

而要突出：

```text
HW 指令的地址规律要求 -> 反向约束 DDF 描述。
```

---

# Phase 4：同步目录、编号和覆盖表

## 14. 目录同步

由于 Case 3.3 拆成 3.3 和 3.4，需要检查：

```text
目录
章节标题
文内引用
文末覆盖表
```

确保编号一致。

## 15. 覆盖表同步

如果文末有 “IR 规则覆盖表”，需要更新：

### 15.1 KV shard 对应项

增加或修改为：

```text
KV shard decode / per-core state merge -> Case 3.3
```

### 15.2 Ring movement 对应项

增加或修改为：

```text
Ring movement / event-driven pipeline / slot-counter-epoch -> Case 3.4
```

### 15.3 reduce 边界对应项

修改为：

```text
DDF cc.reduce vs HW hw.noc.reduce -> Case 2.9
```

### 15.4 lowerability 对应项

修改为：

```text
HW 地址规律反向约束 DDF movement 描述 -> Case 2.11
```

---

# Phase 5：一致性检查

## 16. grep 检查

执行：

```bash
grep -n "KV shard / Ring" docs/wse_operator_examples.md || true
grep -n "hw.noc.reduce(op=sum)" docs/wse_operator_examples.md || true
grep -n "CollectiveDescriptor" docs/wse_operator_examples.md || true
grep -n "合同" docs/wse_operator_examples.md || true
grep -n "L1 " docs/wse_operator_examples.md || true
grep -n "online_softmax" docs/wse_operator_examples.md || true
```

期望：

- 不再出现 `KV shard / Ring` 合并标题；
- `hw.noc.reduce(op=sum)` 附近应明确它只是 `cc.reduce @sum` 的一种 HW lowering；
- `CollectiveDescriptor` 在 Case 2.11 中出现，但不应喧宾夺主；
- 不应出现“合同”作为核心术语；
- 不应使用 `L1` 指代语义层；
- 不应出现 `online_softmax` 作为 opaque op。

## 17. 逻辑检查

修改后请人工检查：

1. Case 3.3 是否只讲 KV ownership / state merge；
2. Case 3.4 是否只讲 ring movement / event pipeline；
3. Case 2.9 是否清楚区分 DDF reduce 与 HW reduce；
4. Case 2.11 是否突出 “HW 地址规律反向约束 DDF”；
5. examples 是否仍然是 casebook，而不是新的规范文档。

---

## 18. 不要做的事

Codex 执行本计划时不要：

1. 不要修改四文档结构；
2. 不要大改主文档；
3. 不要把 KV shard 和 ring movement 再合并；
4. 不要把 ring 写成新的 attention 语义；
5. 不要把 `cc.reduce @attn_online_state` 写成可以直接 `hw.noc.reduce(op=sum)`；
6. 不要把 Case 2.11 写成 descriptor 字段大全；
7. 不要引入 `L1` 语义层说法；
8. 不要重新使用“合同”作为核心术语；
9. 不要删除 `@attn_online_state` 的 update / merge / finalize；
10. 不要把 examples 写成纯算法教程。

---

## 19. 验收标准

完成后应满足：

1. `Case 3.3：KV shard / Ring movement` 已拆成两个 case；
2. KV shard case 聚焦 ownership、local update、cross-core state merge；
3. Ring movement case 聚焦 movement topology、slot/counter/epoch、event-driven pipeline；
4. Case 2.9 明确区分 DDF `cc.reduce` 与 HW `hw.noc.reduce`；
5. Case 2.9 明确 `@sum` 可硬化，但 `@attn_online_state` 通常需要 programmable merge / notify fallback；
6. Case 2.11 标题和正文突出 “HW 地址规律反向约束 DDF 描述”；
7. Case 2.11 没有展开成 descriptor 字段大全；
8. 文末覆盖表和目录编号已同步；
9. 全文没有 `L1` 语义层歧义；
10. 全文没有 opaque softmax / attention IR；
11. examples 文档整体更清晰、更适合作为 casebook。

---

## 20. Codex 输出要求

修改完成后，请 Codex 输出：

```text
1. 修改了哪些章节；
2. Case 3.3 / 3.4 如何拆分；
3. Case 2.9 如何澄清 DDF reduce 与 HW reduce 边界；
4. Case 2.11 如何收束到 HW 地址规律反向约束 DDF；
5. 目录和覆盖表如何同步；
6. grep 检查结果；
7. 是否还有不确定的技术判断；
8. 提供 diff。
```

---

## 21. 给 Codex 的简短启动指令

可以直接对 Codex 说：

```text
请根据 `wse_operator_examples_targeted_refactor_plan.md` 只修改 `docs/wse_operator_examples.md`。

目标：
1. 将 `Case 3.3：KV shard / Ring movement` 拆成：
   - `Case 3.3：KV shard decode：local update + cross-core state merge`
   - `Case 3.4：Ring movement：KV segment circulation as movement topology`

2. 重写 `Case 2.9`：
   - 明确 `cc.reduce` 是 DDF 层统一跨核合并抽象；
   - `hw.noc.reduce(op=sum)` 是 HW 层内建硬化归约能力；
   - `cc.reduce @sum` 可在满足条件时硬化；
   - `cc.reduce @attn_online_state` 通常需要 programmable merge / write_notify fallback。

3. 重写 `Case 2.11`：
   - 标题改为 `HW 地址规律如何反向约束 DDF 描述`；
   - 强调 NoC 硬化 collective 的地址规律要求会反向约束 DDF；
   - 不要把本 case 写成 CollectiveDescriptor 字段大全。

同步目录、case 编号和文末覆盖表。不要修改其他文档，除非交叉引用必须同步。完成后输出修改说明、grep 结果和 diff。
```
