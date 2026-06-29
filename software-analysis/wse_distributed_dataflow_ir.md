> **【已整合 · 标废】** 本文档(第二层 ddf IR 规范)已整合进 `ffn-flash-ring-opus-code.md` 的 **§7 第二层 ddf IR 完整规范(参考章节)**(类型/指令/reduction_state/核间通信/verifier)+ 各场景 **§1.4 / §2.4 / §3.4**(具体 ddf 用例)。此处保留为历史原稿;后续以 ffn 文档为准。

---

# WSE Distributed Dataflow IR (`ddf`) — 指令集 + DeepSeek V4 decode 三层分解

> 定位:`wse_programming_model_requirements_v2.md` 复用边界图里**第二层**——把 placement / movement / 完成计数 / 点对点 notify 链 / streaming / residency 变显式;**核内 map 计算降到第三层 PTO-like tile IR**(CATLASS + AscendC)。MLIR 方言风格,方言名 `ddf`,对接 PTO `.pto` + bisheng。
>
> **改名说明**:本层原称 "mesh-dataflow IR(mdf)"。256 核下拓扑 / 距离已降为二阶优化,"mesh"把拓扑放在名字最前面、与定位矛盾。改为 **Distributed Dataflow IR(`ddf`)**——名字直接点这层真正的两件一阶事:**分布**(placement 代数 + partial 消解 + residency)+ **数据流**(streaming + 完成计数 + notify 树,无 barrier)。
>
> **本文以 DeepSeek V4 decode 一层为贯穿实例。** §1–§4 定义 IR,每处用该层算子举证;§5 专讲放置 / 切分引入的核间通信;§6 给出这一层从 init 到三层 IR 的完整层层分解。

## 0. 核心思想 + 三层

**一切算子 = map(产生值,可能是 partial)+ reduction_state(消解 partial)。** map 纯本地无协调(MapReduce 意义的本地产出,**不是一种放置**:大权重 `shard`、小权重 / 激活 `replica`,都在其上做本地计算——放置是另一根正交轴,为何用 map 不用 shard 见需求 §0.1);**唯一的跨核原语是 reduction_state 的消解**。无全局内存 ⇒ partial 不能 materialize,必须流式消解 ⇒ **整个 IR 的核心就是高效表达 reduction_state**(§3)。

**性能主线(需求 §0.2):整个执行要钉在 local DRAM→L1 这条流(S0)的屋脊线上。** 这把 IR 指令分成三条并发流水,调度目标是 S0 主导、其余藏到 S0 之下:

- **S0 搬运** = `ddf.move.dram_to_l1`(权重 / KV 入 L1;多 outstanding 预取以喂满 S0)
- **S1 计算** = `ddf.k.*`(map;输出恒 `l1`,decode 强度≈1 天然 ≤ S0)
- **S2 通信** = `ddf.cc.*` / `write_notify`(消解 partial;异步完成计数,藏到 S0 之下)

类型系统的 **STORAGE(`l1|ldram|batch`)就是这三档的驻留落点**:权重 / KV 在 `ldram` 经 S0 流入 `l1`;激活与中间值钉在 `l1` 全程不回 `ldram`(spill 会偷 S0,verifier §7 拒绝)。**`batch` 只是对外 I/O 出口,计算模型先忽略——假设算子输入 / 输出都在 `l1`(需求 §3),整个计算图都活在 L1,唯一离开 L1 的是 S0。** reduction_state 三性质(在线 / 可结合无 barrier / 可融合)正是让 S1、S2 藏到 S0 之下、中间值留 L1 的机制(需求 §0.3)。

```
第一层 用户 DSL（写）       tensor 程序:DTensor 名词 + schedule 动词 + reduce_op
第二层 ddf IR（编译器生成;专家读不写）  placement / move / counter / notify链 / stream / reduction_state
第三层 PTO-like tile IR（复用）  核内 map:CATLASS BlockMmad + AscendC 向量/MicroAPI
```

一套语言三档注解(详见需求 §5):档0 算法 / 档1 `@schedule_hint` / 档2 注册自定义 `reduction_state`。**不暴露命令式 send/wait**——它们只是 reduction 的 lowering 产物。执行模型 = KPN(每核独立 streaming、点对点完成计数、无 barrier、无环 ⇒ deadlock-free by construction);"MPMD"是 dataflow 图投影到每核**涌现**,非声明。

## 1. 类型系统

```
!ddf.dtensor< SHAPE, DTYPE, PLACEMENT, STORAGE [, QUANT] >
```
- **SHAPE = 全局逻辑形状**;每核 local shape 由 `(SHAPE, PLACEMENT)` 推导(`[18432,7168]` + `shard<0:mx>` ⇒ 每核 `[18432/P, 7168]`)。用户按全局 shape 写,编译器算切片。
- **PLACEMENT**(跨核怎么分):`repl` | `shard<axis:mesh_dim>` | **`partial<axis,op>`**(未消解部分和) | `gathered<owner>` | **`stream<axis>`**(不 materialize、流式消费)
- **STORAGE**(核内住哪层,= 需求 §3 三层内存):`batch | l1 | ldram`  **DTYPE**:f16/bf16/f8e4m3/f8e5m2/i8/i32/f32  **QUANT**(一期即留):`mx<block=32>|int<scale,zp,group>`,供 matmul 融合 dequant

**PLACEMENT 与 STORAGE 是两个正交坐标**,可自由组合:`shard<k>@ldram`(权重)、`shard<0:S>@ldram`(KV)、`repl@l1`(输入激活)、`partial<k,sum>@l1`(split-k 输出待归约)。

**`shard` ≠ `partial`(类型系统最易混的一处,务必分清)**:

| | 含义 | 重建真值 | 谁是 | verifier |
|---|---|---|---|---|
| **`shard<axis>`** | **切存储**:每核一块完整、最终的片段 | concat,**无需归约** | 权重、KV_cache | 直接可用 |
| **`partial<axis,op>`** | **切计算**:每核一份欠一次 `op` 归约的部分和 | reduce(op),**必须归约** | split-k matmul 输出、跨核 attention 局部 state | 当 dense 用前必经 `cc.reduce`/`cc.allgather`(§7 规则 2) |

> 权重 / KV 是 `shard`(把切分轴写进类型即可,这就是"切分方式体现在维度上"),**不是** `partial`;若误标 `partial`,verifier 会要求归约权重——无意义。`partial` 专指"算出来但还没归约"的活动结果,是必须被消解的负债。

**激活的驻留 + 放置规则**:输入 / 中间激活默认 `repl@l1`(常驻、不 spill);matmul 切分改 placement 但**不改 residency**——split-n ⇒ `shard<n>@l1`(每核一段完整输出),split-k ⇒ `partial<k,sum>@l1`(每核部分和待 reduce)。三者都 `l1` 常驻(§0.2 铁律)。

DeepSeek 实例(同一层的张量,放置一眼可读):
```
%x      : !ddf.dtensor<[7168],          bf16, repl,       l1>     // 单 token 激活,replica
%kv     : !ddf.dtensor<[S,512],          bf16, shard<0:S>, ldram>  // MLA 压缩 latent,沿 S 切
%w_down : !ddf.dtensor<[18432,7168], f8e4m3, shard<0:mx>, ldram, mx<32>>  // 权重 shard 在收缩轴
```

> **STORAGE = 三流水驻留档(需求 §0.2)**:`ldram` = 经 S0 流入的权重 / KV;`l1` = 常驻的输入 / 激活 / 中间值 / 输出 / reduction state(**不得 spill 回 `ldram`**,否则偷 S0 带宽);`batch` = 对外 I/O 出口(计算模型先忽略,假设 I/O 在 `l1`,需求 §3)。`stream<axis>` 是 S0 的流式视图(权重沿该轴一块块进 L1、不 materialize)。**一个张量的 STORAGE 直接决定它在不在屋脊线分子里**:`ldram→l1` 的进 S0、`l1` 常驻的不进。

```
!ddf.counter  完成计数器（wait 等阈值;用户不可见）   !ddf.wref  权重句柄（local DRAM base/packed/quant）
!ddf.l1buf    L1 buffer slot（bank/double-buffer 编译器定）   !ddf.token  SSA 异步依赖令牌
```

## 2. 指令集

**记号约定(`ddf.<族>.<op>`)**:指令按"族"前缀分类,前缀即角色——

| 前缀 | 角色 | 流水 | 例 |
|---|---|---|---|
| `ddf.move.*` | 数据搬运(DRAM↔L1、L1→远端 L1) | S0 / S2 | `move.dram_to_l1`、`move.write_notify` |
| `ddf.k.*` | 核内 map 计算(**k**ernel,降第三层 tile IR) | S1 | `k.matmul`、`k.rowsum`、`k.mul` |
| `ddf.cc.*` | **c**ross-**c**ore 跨核 collective(消解 partial) | S2 | `cc.reduce`、`cc.allgather`、`cc.broadcast` |
| `ddf.stream` | 沿某轴流式消费(容量 streaming,携 state) | S0∥S1 | `stream axis=S` |
| `ddf.reduce_op` | 注册可结合归约 monoid(四件套) | — | `@online_softmax`、`@sum` |
| `ddf.resident.*` | 权重驻留表 / 查表(不搬运) | — | `resident.lookup` |
| `ddf.wait` / `on_arrive` | 完成计数同步(非顺序栅栏) | — | `wait %c,%N` |
| `ddf.kernel.*` | kernel 生命周期 | — | `kernel.persistent`、`kernel.complete` |

类型名(`!ddf.*`):`dtensor`(分布张量)、`counter`(完成计数器)、`wref`(权重句柄)、`l1buf`(L1 槽)、`token`(异步依赖令牌)。**用户只在第一层写 DSL;这些 `ddf.*` 全是编译器生成的第二层产物,专家读它诊断瓶颈、不手写。**

异步 op 返回 `token` 并(需要时)累加 `counter`;`ddf.k.*`(map 计算)输出必须 `l1` 且本核作用域(硬件:计算只写本核 L1)。

**三流水的指令归属(需求 §0.2)**:`move.dram_to_l1` = S0、`k.*` = S1、`cc.*` / `write_notify` = S2。两个关键机制在指令语义里就埋好了——`move.dram_to_l1` 的"多 outstanding、与计算并发"是 S0∥S1 重叠的实现;`cc.*` / `wait` 的"异步完成计数、非顺序栅栏"是 S2 藏到 S0 之下的实现。调度器据此把 S0 喂满、其余塞进它的影子。

**Residency**:`ddf.resident.table @w {...}`(编译期已知地址);`ddf.resident.lookup @w[%leid],"up"`→`wref`(运行期传 id,查表拿 handle,不搬运;expert shard 同构⇒indexed lookup,正合 DeepSeek 256 expert)。

**Movement(显式异步,完成计数)**
| Op | 语义 |
|---|---|
| `ddf.move.dram_to_l1 %src,%buf` | local DRAM→本核 L1,多 outstanding,与计算并发;incr counter |
| `ddf.move.write_notify %src,%dst_core,%slot,%ctr` | 本核 L1→**远端 L1** + 完成累加远端 ctr(=NVSHMEM put-signal);**低层原语,用户碰不到,仅 reduction lowering 用** |
| `ddf.move.batch_bcast %src` | Batch→mesh 硬件 broadcast,产 `repl`(算子入口分发输入) |
| `ddf.move.batch_store_slice %src,%dst,slice=` | 本核 L1→Batch 某 slice,多核并行写不同地址 |

> `batch_bcast` / `batch_store_slice` 是对外 I/O 边界原语;**decode 计算模型假设输入 / 输出已在 L1(需求 §3),这两条先不用**,保留供将来显式建模 I/O 边界。

**Sync(完成计数,非顺序栅栏)**:`ddf.wait %c,%N`(等 counter≥N,顺序无关、计数为准);`ddf.on_arrive %c,%N {}`(数据驱动,到达即触发,CSL wavelet-task 风格)。

**Compute(map,降第三层)**:`ddf.k.matmul`(可带 `dequant`/`acc=`)、`k.act/ew/add/max/exp/sub/mul/div/rowmax/rowsum/rsqrt/epilogue`。输出恒 `l1`。

**Cross-core collective(§5 专讲)**:`ddf.cc.reduce`(算术 combine,partial→resolved,notify 树;`out=repl` 为 all-reduce、`out=shard<n>` 为 reduce-scatter)、`ddf.cc.allgather`(移动 combine,shard→repl)、`ddf.cc.broadcast`。

**Kernel**:`ddf.kernel.persistent @f(...){... ddf.kernel.complete group=}`(complete=组内 counter + 顶层稀疏全局 event,**不要全局 barrier**);`ddf.kernel.handoff %src, via="ldram"|"batch"`(跨 kernel 交接:ldram 仅同核接力,跨核走 batch)。

## 3. 枢纽:`reduction_state`(IR 的核心)

**硬约束**:所有归约必须在线 / 流式——"必须看完整轴才能出第一个结果"的算子(softmax/layernorm/top-k)**非法**。让它们合法的唯一方式:把归约表达成可结合、可增量的状态 monoid,**填四个洞**。

```mlir
ddf.reduce_op @online_softmax @associative @commutative {
  state = (m: f32, l: f32, acc: !ddf.l1buf<[d_v], f32>)   // 恒定大小,L1 驻留
  init()              -> state    // 中性元
  update(state, tile) -> state    // 流式吃一块(容量轴)
  merge(state, state) -> state    // 跨核/跨段合并;必须可结合(分布轴)
  finalize(state)     -> result   // 收尾(softmax rescale / RMSnorm 除 std;sum 无)
}
```
**契约**:`merge` 可结合(`@associative`⇒编译器自由重排树;`@commutative`⇒允许乱序到达);`state` 恒定大小(永不 materialize 整轴);四件套 body 降第三层 tile IR。

**`update` 与 `merge` 服务两个正交的轴(四个洞为何这么分,详见需求 §2)**:

| 洞 | 轴 | 触发 | 由谁决定 | DeepSeek 实例 |
|---|---|---|---|---|
| `update` | **容量 streaming(核内)** | 要遍历的轴装不下本核 L1 | tiling / cost model | MLA 沿 S、FFN 沿 inter |
| `merge` | **分布 reduction(核间)** | 归约轴被 shard 到多核 → partial | placement | FFN down 切 k、MLA KV 跨核 |

> **streaming 的根因是容量,不是分布**(`softmax_v2` recompute 是单核 kernel,零跨核,仅因 R 装不下 UB 就 streaming)。一个算子可以**只 update**(单核长序列)、**只 merge**(短段跨核)、或**两者皆用**(长上下文 + KV 跨核)。编译器**独立**开:`ddf.stream`(容量轴)由"轴装不装得下 L1"触发;`ddf.cc.reduce`(分布轴)由"`partial` 是否存在"触发——而 `partial` 是否存在,取决于归约轴是否绑定一个必须分布的大张量(KV_cache / 被 shard 权重收缩轴)。
>
> **decode 默认策略**:小激活归约(RMSnorm)用 **replicate-and-recompute** 而非 shard-and-communicate —— 冗余 vector 计算花的是空闲的 **S1**(被权重搬运 S0 隐藏、在主导项之外),换掉的是会暴露到关键路径的 **S2 跨核 reduce**(需求 §0.2)。即 `repl` 输入 + 仅 `update`、不产 `partial`、不插 `cc.reduce`。

**一个抽象解决三件事**:在线化(去 op)、跨核无 barrier 合并(可结合⇒点对点树)、reduce 树拓扑自由重排。**sum 是退化态**(state=(Σ),merge=加,无 finalize),**online softmax 是满配态**,二者走相同 lowering、只是 merge 不同:
```
online softmax:  update: s=Q·Kⱼᵀ; m'=max(m,rowmax s); c=exp(m-m'); p=exp(s-m'); l'=l·c+rowsum p; acc'=acc·c+p·Vⱼ
                 merge:  m=max(mₐ,m_b); l=lₐe^(mₐ-m)+l_b e^(m_b-m); acc 同式;  finalize: acc/l
sum(matmul 切 k):update: acc+=tile;  merge: a+b;  finalize: —
```

**`ddf.stream` 携带 state**(MLA 沿 S):
```mlir
%S = ddf.stream axis=key, tiles=%n, reduce=@online_softmax(%Q) {
^stage(%i, %st):
    %c=ddf.counter; %Kj,_=ddf.move.dram_to_l1 %K[%i],incr %c; %Vj,_=ddf.move.dram_to_l1 %V[%i],incr %c
    ddf.wait %c,2
    ddf.yield (ddf.reduce.update @online_softmax, %st, (%Kj,%Vj), %Q)
}   // 出口=本核局部 state;每核独立推进自己的 tile,无核间同步
```
carried state 全程 **L1 驻留可重写**(acc 后期被 rescale),不可被 double-buffer 轮换;小(`m,l`标量+`acc:[d_v]`)。**跨核 merge 怎么落地见 §5。**

## 4. matmul 三种切分 × partial × reduction(钉死:不是 allgather-then-barrier)

`Y[m,n]=Σₖ A[m,k]·W[k,n]`,沿哪根轴切,性质完全不同:

| 切 | 每核得 | 输出 placement | reduction? | streaming | DeepSeek 处 |
|---|---|---|---|---|---|
| **n(输出轴)** | Y 完整列段 | `shard<n>` | **无**,纯 map,结果就位 | weight tile 沿 k 内层流入,累加进**本核** acc,不出核 | FFN up/gate(出 `shard<inter>`)、QKV |
| **k(收缩轴)** | `partial<n>` | `partial<k,add>` | **sum**(reduction_state 退化态) | weight 流入 + partial 沿 notify 树流出 | FFN down(收缩 inter) |
| m(batch) | Y 完整行段 | `shard<m>` | 无 | 单 token m=1,不适用 | — |

两类 k 累加要分清:**核内 k 累加**(本核那段 k,weight tile 流进来累加,**不出核、无通信**=`stream`+`k.matmul acc=`)vs **跨核 k 累加**(k 切多核,每核只得 partial,核间再合一次=`reduction_state` notify 树)。前者是第三层 CATLASS 的 L0 累加,后者是第二层 ddf 的 `cc.reduce`(§5)。

**"allgather 与后续计算并发"的真身 = streaming reduce + 下游 fuse,不是 allgather-then-barrier**:down 切 k 后每核有 `partial<k>[n]`,沿 notify 树边到边合、根可对已到部分立即喂下游。**解析成什么 placement 由消费者定**(§5.2):decode 残差流要 repl ⇒ **all-reduce→repl**(reduce 到根 + 广播回,无回收 gather);大张量 / 下游本就 sharded ⇒ reduce-scatter→shard(合并同时按 n 散开,各核留一段)。两者都不是"先 allgather 全量再 barrier"。

## 5. 专章:放置 / 切分引入的核间通信

**核间通信的唯一来源**:map 在一个**被 shard 的归约轴**上产生 `partial`。没有 partial 就没有核间通信——这就是 RMSNorm(激活 repl、无 shard 归约轴)零通信、而 FFN down(收缩轴 inter 被 shard)必须通信的根本区别。**放置决定 partial,partial 决定通信。**

### 5.1 三种核间原语,三种角色

| 原语 | combine 类型 | placement 变换 | 何时 | DeepSeek 处 |
|---|---|---|---|---|
| `ddf.cc.broadcast` / `batch_bcast` | — (分发) | `* → repl` | 一核的值播到多核(reduce 的逆);**层入口 x[H] 已假设 repl@l1,decode 核内不触发** | I/O 边界(已忽略) |
| **`ddf.cc.reduce`**(`out=` 定形态) | **算术**(核上加 / online-softmax merge) | `partial<k> → repl`(all-reduce,decode 默认)/ `→ shard<n>`(reduce-scatter,大张量) | 归约轴被 shard,partial 须消解 | MLA S 合并 / 输出投影、FFN down |
| `ddf.cc.allgather` | **移动**(无算术) | `shard → repl/gathered` | 想把 split-k 换成 split-n,或下游要完整向量 | FFN split-n 备选 |

**算术 reduce vs 移动 gather 是同一件事("合 partial")的两种代价**:reduce 在末端做一次核上加法(数据量小,出 `shard`);gather 在前端搬一次完整张量(数据量大,出 `repl`)。§2.3 已述:**FFN 可在二者间选,FA 的 online-softmax merge 强制是 reduce**(softmax 不能换成 gather)。

### 5.2 cc.reduce 解析成什么:decode 默认 all-reduce→repl

`cc.reduce` 把 `partial` 解析成消费者要的 placement,两种形态由 `out=` 选:

- **`out=repl`(all-reduce)= decode 默认**:reduce 到根 + 沿同一棵树广播回(各 O(log K))。理由:单 token 的残差流是 repl 且小(hidden 7168 ≈ 14KB),**解析成 repl 后下一层 RMSNorm/residual 直接可用,层间不用再 gather**。
- **`out=shard<n>`(reduce-scatter)= 大张量变体**:合并同时按 n 散开、各核只留一段,省 L1。**但下游若要完整向量(如残差流、下一个 RMSNorm),reduce-scatter 后还得 all-gather 一次 = 等于一次 all-reduce 拆成两段**。所以只在"输出大 + 下游本就 sharded 在同一轴"(prefill / 大 batch)时才划算。

**关键纠偏**:早期把 reduce-scatter 当默认是套了大张量优化;**单 token decode 的正确默认是 all-reduce→repl**——残差流保持 repl、零层间 gather(§5.6 走查)。`allgather`(纯移动,`shard→repl`)只在主动选 split-n 时出现,见 §5.5。

### 5.3 reduce 树的机制 = 纯 notify 链,无 barrier

收缩轴切 K 核,每核算局部 state,沿编译器选的树(贴拓扑)两两 merge:
```mlir
// 叶 c1: %S1=stream{...}; ddf.move.write_notify %S1 -> c0.slot[1], incr c0.ctr0  // 完事,不等人
// 内 c2: %S2=stream{...}; ddf.wait %ctr2,1; %S23=merge(%S2,slot[1]); write_notify %S23->c0.slot[2],incr c0.ctr0
// 根 c0: %S0=stream{...}; ddf.wait %ctr0,2; %r=merge(merge(%S0,slot[1]),slot[2]); finalize(%r)  // 只根 finalize
```
**无 barrier**:每个 `wait` 只盯自己 counter、只被直接孩子累加,无关核不参与;完成计数⇒到达顺序无关;依赖结构是树(真依赖)非栅栏,关键路径 `O(log K)`(256 核下 log₂256=8);merge 可结合⇒编译器随便搭树。**背压免费**:父给孩子留固定小 slot,buffer 复用点天然背压。**下游可融合**:partial 沿树冒泡时,根可对已到达部分立即做下游(reduce 不是 barrier,谁到合谁、往下推谁)。**4 核完整走查见 `wse_reduction_state_dataflow.md`。**
>
> **all-reduce(decode 默认)= 上面这棵 reduce 树 + 根 finalize 后沿同一棵树把结果广播回各核**(再一程 O(log K)),即得 `repl`。**reduce-scatter** 则在 merge 时按 n 散开、各核只留一段,不广播回。两者共用这套无 barrier 完成计数机制,只差"要不要广播回"。

### 5.4 核间通信的成本:S2 能不能藏到 S0 之下

跨核通信是 S2 流水(需求 §0.2)。**只要它藏得进 S0(权重流)的影子,就不进关键路径;一旦暴露(同步、量太大、树太深),就把 S0 顶到一边、屋脊线塌。** §5.3 的 notify 树 + 完成计数不是为了好看,正是为了让 S2 与 S0 重叠——这是性能要求,不只是延迟优化。具体地,跨核通信加在 cost model 的 `reduction_tail`(reduce 树 `O(log K)` × mesh hop 延迟)上;它该被 S0 盖住,盖不住就直接进**关键路径**。判定:

- **值得付(分布 reduction)**:归约轴绑定必须分布的大张量(KV_cache 的 S、被 shard 权重的收缩轴 inter)——数据本就分布,不通信无法得到结果。FFN down、MLA 跨核 merge 属此。
- **应避免(改用 replicate-and-recompute)**:归约对象是小激活(RMSNorm 的 Σx²)——可让每核 replica 输入冗余算,冗余算力被权重搬运隐藏(主导项之外),换掉关键路径上的跨核 reduce。

### 5.5 放置传播 → 集合通信:怎么推导出来的

集合通信不是手插的,是 **placement 传播的产物**。给定权重切分,每个 op 把输入 placement 映射到输出;`partial` 撞上"需要它被解析"的消费者时,**唯一地**插入解析它的那条 collective。

**(1) 传播规则(op 的 in → out)**

| op | 输入 | 输出 placement |
|---|---|---|
| matmul 切 n(列并行) | `repl × shard<n>` | `shard<n>`(无通信) |
| matmul 切 k(行并行) | `shard<k> × shard<k>` | `partial<k>`(欠 reduce) |
| 逐元素(silu/mul/add) | 同形 | 保持(`repl→repl`、`shard→shard`) |
| 沿 sharded 轴归约(RMSNorm/softmax over 被切轴) | `shard<axis>` | `partial<axis>`(欠 reduce) |
| 沿 repl 轴归约 | `repl` | `repl`(本地,无通信) |

`partial` 一旦出现,被当 dense 消费前必须解析(verifier §7 规则 2):`partial→repl` = all-reduce、`partial→shard<n>` = reduce-scatter。**解析成哪种由消费者要什么定**(§5.2)。

**(2) keep-shard 还是先 allgather?判据看下游怎么用那根 sharded 轴**

| 下游对 sharded 轴的消费 | 决策 |
|---|---|
| 沿该轴**收缩**(下一个 matmul 切 k) | **保持 shard**(被收缩吃掉,末端一次 reduce) |
| **逐元素 / 本地** | **保持 shard** |
| 需要该轴做**归约** | 不 gather,**走 reduce**(算术,partial→repl) |
| 需要该轴**每元素复制到每核**(下游要完整向量) | **先 allgather**(移动) |

decode 一层默认全部"保持 shard":up/gate 的 `shard<inter>` 被 down 收缩吃掉、attention per-head context 被输出投影的 head 收缩吃掉。**唯一会强制 allgather 的是主动选 split-n**(前端 gather 中间张量、末端无 reduce)。所以 "keep-shard vs allgather" = "split-k(末端 reduce)vs split-n(前端 gather)" —— 是 **reduce(算术,搬小结果)和 gather(移动,搬大中间量)之间的 cost-model 抉择**(§5.1)。decode 默认 split-k+reduce:中间量大、gather 贵且抢 L1/S0,结果小、reduce 便宜。

**(3) 用户放权重,编译器放激活**

这个决策落在**第二层(ddf IR)**,分两半:

- **能不能保持 shard(legality)= 类型系统 / placement 传播**:由 op 语义 + 生产者 placement 纯推导,无自由度。
- **该不该保持 shard(choice,reduce 与 gather 都合法时)= cost model**:比 gather 移动量 + L1 占用 vs reduce 的 partial 大小 + 关键路径。`cc.reduce` / `cc.allgather` 作为 lowering 产物只在这一层出现。

用户在**第一层**只用档1 注解给**权重**一个放置意图(`@shard("k")` vs `@shard("n")`)约束搜索,**永不手写 `allgather` / `gather` / `keep_shard`**——能手写就把命令式 send/wait 放回来了。**第三层完全看不到**(只拿本核切片,跨核早解析完)。

> 一句话:**激活的 placement(含 keep-shard 还是 gather)永远是 derived,不是 authored**;它是"权重放置 + op 语义"的确定性后果。用户唯一的杠杆是权重怎么切,激活怎么流是编译器的事。

### 5.6 DeepSeek decode 全层走查(残差流全程 `repl@l1`)

把 §5.5 规则跑遍一层(代表性 shape;MoE 取确定性 gated-MLP 路径,top-k 动态派发见 §8):

| 算子 | placement 传播 | collective |
|---|---|---|
| RMSNorm(pre-attn / pre-ffn) | `repl → repl` | **无**(Σx² 本地) |
| Q/KV 投影(下投影 + 上投影) | `repl → repl`(q 全头) | small:tiny all-reduce 或复制小权重,**不在关键路径** |
| 读 KV cache c_KV[S_c] | `shard<S>`@ldram → L1 | **无**(本核 S 段,走 S0) |
| attention over S(本核段在线 softmax) | q `repl` × KV `shard<S>` → **partial** | — |
| **跨 S 段合并** | partial → `repl` context | **① `cc.reduce`@online_softmax**(内在,躲不掉) |
| **输出投影** u = context·W^O | context `repl` × W^O split-k(over heads) → partial | **② `cc.reduce`@sum → all-reduce → `repl`** |
| residual x+u / router | `repl → repl` | **无**(router 见 §8) |
| 专家 gate/up(列并行) | `repl` × `shard<inter>` → `shard<inter>` | **无**(split-n) |
| silu·mul | `shard<inter>` 逐元素 | **无** |
| 专家 down(行并行) | `shard<inter>` → **partial<hidden>** | — |
| **down 归约(+ 专家加权合并)** | partial → `repl` f | **③ `cc.reduce`@sum → all-reduce → `repl`** |
| residual x+f / 层边界 | `repl@l1` → 下一层 | **无额外通信** |

**关键路径上只有 3 处结构性 collective**:① MLA online-softmax S 段合并(**内在**,softmax 不能换 gather)、② MLA 输出投影 reduce、③ FFN down(+ 专家合并)reduce。**三处都解析成 `repl` ⇒ 残差流全程 `repl`、层间零通信。** MLA 的归约是内在的、FFN 的是放置选择(切收缩轴的代价,可改但会让核闲);小 latent 投影严格说还有 tiny all-reduce(数据 KB 级、不在关键路径),其余全靠放置消掉。**这就是"放置决定 partial,partial 决定通信"作为根决策的威力。**

## 6. 完整 worked example:DeepSeek V4 decode 一层,三层层层分解

把同一层从 init 放置,经第一层 DSL、第二层 ddf IR、降到第三层 tile IR,完整走一遍。(MoE router/top-k 属一期范围外的动态 dispatch;此处 FFN 取"已选定 expert / dense"的确定性权重计算路径,即 gated-MLP。)

### 6.0 init / 放置(部署系统写,编译器读)——根决策

```mlir
ddf.placement @deepseek_decode {
  weights    : shard    @ldram   // 切存储:W_q/kv/o · gate/up/down · expert → 各核 local DRAM,经 S0 流入(weight-stationary)
  kv_cache   : shard<S> @ldram   // 切存储:MLA 压缩 latent c_KV[S,512],沿 S 切,local DRAM,经 S0 流入
  activation : repl     @l1      // 单 token x[7168] / normed / router logits → 每核 L1 一份,常驻不 spill
}
// 注:weights/kv 是 shard(完整片段、无需归约),partial 只在 split-k 输出 / 跨核 attention state 处涌现。
// 一切 partial / 跨核通信由此推出:weights 收缩轴 shard ⇒ down 出 partial ⇒ 末端 cc.reduce;
// kv_cache shard<S> ⇒ MLA 沿 S 跨核 ⇒ online_softmax merge;activation repl ⇒ RMSNorm 零通信。
```

### 6.1 第一层:用户 DSL(完整一层,只写算法 + 少量档1 hint)

```python
@wse.decode_layer(target="single_token", placement="deepseek_decode")
def deepseek_layer(x, kv_cache, w, out):
    # —— attention 块 ——
    h = wse.rmsnorm(x, w.attn_norm)                          # repl;核内退化 sum;零通信
    a = wse.mla_attention(h, kv_cache, w.q, w.kv, w.o,
                          softmax="streaming")               # 沿 S online softmax;KV shard<S> ⇒ 跨核 merge
    x = x + a                                                # residual(repl,本地)
    # —— FFN 块 ——
    h = wse.rmsnorm(x, w.ffn_norm)
    u = wse.matmul(h, w.up)   @wse.shard("n")                # split-n ⇒ shard<inter>,纯 map
    g = wse.matmul(h, w.gate) @wse.shard("n")
    m = wse.silu(g) * u                                      # stream<inter>,不落地
    f = wse.matmul(m, w.down) @wse.shard("k")                # split-k ⇒ partial<inter> ⇒ 自动 reduce(all-reduce→repl)
    out.store(x + f)
```
用户**没写**任何 send/wait/reduce/allgather:`@wse.shard("k")` 让收缩轴 sharded,partial 与 reduce(decode 默认 all-reduce→repl)由 placement propagation **自动推出**(需求 §5)。档1 可加 `@wse.stream(axis=S, depth=3)`、`@wse.reduce(tree=binary)` 收紧搜索空间,不改通信结构。

### 6.2 第二层:ddf IR(编译器生成;同一层,逐算子)

```mlir
ddf.kernel.persistent @deepseek_layer(
    %x:dtensor<[7168],bf16,repl,l1>, %kv:dtensor<[S,512],bf16,shard<0:S>,ldram>,
    %out:dtensor<[7168],bf16,repl,l1>) {                      // 输入 x、输出 out 均在 L1、均 repl(batch_memory I/O 边界先忽略,需求 §3)

  // —— (a) RMSNorm:不 stream(H 装得下)、不 reduce(激活 repl)——
  %ss  = ddf.k.rowsum (ddf.k.mul %x, %x)                     // Σx² 本核单发;零 partial、零 cc.reduce
  %inv = ddf.k.rsqrt (ddf.k.add (ddf.k.mul %ss, 1.0/7168.0), %eps)
  %h   = ddf.k.mul (ddf.k.mul %x, %inv), %g_attn             // 归一 × gain → repl

  // —— (b) MLA attention:stream over S(容量)+ online_softmax merge(分布,KV 跨核)——
  %wq=lookup "q"; %wkv=lookup "kv"; %wo=lookup "o"
  %q  = ddf.k.matmul %h, %wq                                 // 单 token q,本地小
  %st = ddf.stream axis=S, tiles=%ns, reduce=@online_softmax(%q) {
  ^stage(%i,%s): %c=ddf.counter
     %kj,_=ddf.move.dram_to_l1 %kv[%i],incr %c; ddf.wait %c,1
     ddf.yield (ddf.reduce.update @online_softmax, %s, %kj, %q) }   // 核内沿 S 流
  %sm = ddf.cc.reduce %st, reduce_op=@online_softmax, out=repl      // ① KV 跨核 ⇒ S 段合并(online-softmax,§5.3)→ repl context
  %ap = ddf.k.matmul (finalize %sm), %wo                            // 输出投影:W^O 行并行(split-k over heads)⇒ partial
  %a  = ddf.cc.reduce %ap, reduce_op=@sum, out=repl                 // ② 输出投影 reduce ⇒ all-reduce → repl
  %x1 = ddf.k.add %x, %a                                            // residual(repl@l1,本地)

  // —— (c) FFN:up/gate split-n(纯 map)→ silu·mul → down split-k(partial → all-reduce→repl)——
  %ss2=ddf.k.rowsum(ddf.k.mul %x1,%x1); %h2=ddf.k.mul(ddf.k.mul %x1,ddf.k.rsqrt(...)),%g_ffn  // 第二个 RMSNorm
  %wu=lookup "up"; %wg=lookup "gate"; %wd=lookup "down"
  %yp = ddf.l1.alloc [7168], f32                             // partial(inter)累加器
  ddf.stream axis=inter, tiles=%n {                          // 沿 inter 流权重(容量)
  ^stage(%i): %c=ddf.counter
     %bu,_=dram_to_l1 %wu[:,%i],incr %c; %bg,_=dram_to_l1 %wg[:,%i],incr %c; ddf.wait %c,2
     %mi = ddf.k.ew (ddf.k.act(ddf.k.matmul %h2,%bg,dequant),"silu"),
                    (ddf.k.matmul %h2,%bu,dequant), "mul"    // stream<inter>,不落地
     %cd=ddf.counter; %bd,_=dram_to_l1 %wd[%i,:],incr %cd; ddf.wait %cd,1
     %yp = ddf.k.matmul %mi,%bd, acc=%yp, dequant            // split-k:核内累加进 partial
  }
  %y = ddf.cc.reduce %yp, reduce_op=@sum, out=repl@l1        // ③ all-reduce → repl(decode 默认;非 reduce-scatter,免层间 gather)
  %out = ddf.k.add %x1, %y                                   // repl@l1,直接喂下一层(残差流全程 repl)
  ddf.kernel.complete group=all
}
```
一层里,§5.6 走查兑现:RMSNorm(a)零 `cc.*`;MLA(b)**两处**(① online-softmax S 合并、② 输出投影 sum all-reduce);FFN down(c)一处 `cc.reduce`@sum all-reduce。**共 3 处、全解析成 repl ⇒ 残差流全程 repl、层间零通信**。其余全是核内 `k.*` + `stream`。

**三流水视角(需求 §0.2)**:这段 IR 里 `dram_to_l1` 是 S0(权重 / KV 流入)、`k.*` 是 S1、`cc.reduce` 是 S2;输入 `%x`、输出 `%out`、以及 `%h / %h2 / %yp` 等中间值全程 `l1`,无一回 `ldram`(不偷 S0)——整个计算图活在 L1,唯一离开 L1 的是 S0。FFN 的 `ddf.stream` 循环体把 `dram_to_l1`(S0)与 `k.matmul`(S1)交织、多 outstanding 预取,使 S0 始终有流量;三处 `cc.reduce`(S2)各自挂在 stream 尾、与下一段权重流重叠。**调度目标一句话:S0 一路打满,S1 / S2 全程躲在它影子里**——这就是把屋脊线钉在 S0 上的兑现。

### 6.3 第三层:PTO-like tile IR(复用 CATLASS + AscendC;每个 `ddf.k.*` / `update` 降到这里)

第二层的算子降到现成的核内 tile 库,**不新造**。三个代表:

**(1) `ddf.k.matmul` → CATLASS `BlockMmad`**(核内 GEMM,L1/L0 tile + ping-pong 流水):
```cpp
using L1TileShape = GemmShape<128, 256, 256>;   using L0TileShape = GemmShape<128, 256, 64>;
using AType = Gemm::GemmType<bf16, layout::RowMajor>;       // h
using BType = Gemm::GemmType<f8e4m3, layout::ColumnMajor>;  // W_down(mx<32> dequant 融合在 epilogue/load)
using BlockMmad = Gemm::Block::BlockMmad<MmadAtlasA2Pingpong<true>, L1TileShape, L0TileShape, AType, BType, CType>;
```
**split-k 的关键对照**:CATLASS 现成的 `SplitkMatmul<BlockMmad, Epilogue, Scheduler, SplitkReduceAdd>` 本就是"matmul 出 partial → `SplitkReduceAdd` 累加"。普通设备上 `SplitkReduceAdd` 走 **workspace(全局内存)**;**WSE 无全局内存,于是这一步的累加原地搬到第二层 `ddf.cc.reduce` 的跨核 notify 树**(§5.3)。同一个"split-k = partial + reduce",reduce 落点从 workspace 迁到 mesh。这是三层分工的最干净例证:**切分语义(第二层)/ 核内 GEMM(第三层)分离,reduce 归属随内存模型而变。**

**(2) `update`@online_softmax / `ddf.k.rowsum` → AscendC 流式 softmax tile**(`softmax_v2` recompute 模板):
```cpp
TPipe pipe; TQue<VECIN,1> xQueue; TBuf<> xMaxBuffer, xSumBuffer, cacheBuffer;   // 32B max/sum + 二分 cache
pipe.InitBuffer(xQueue, /*TRIPLE_BUFFER*/3, ubFactor*sizeof(Tx));               // 三级流水输入
// 三趟流式(把 reduction_state 三个洞落到 tile):
//  pass1  update.max  : 沿 UB 块 Max → ReduceMax,xMaxBuffer 恒 32B          ← state.m
//  pass2  update.sum  : Sub→Exp 后 UB 间二分累加(GetCacheId/UpdateCache) → xSumBuffer  ← state.l
//  pass3  finalize    : Sub→Exp→Div(除 xSum)写回                            ← acc/l
for (UB block) { DataCopyPad(...); Max/Sub/Exp/ReduceSum via MicroAPI::RegTensor; }
```
reduction_state 的 `(m,l,acc)` ↔ `xMaxBuffer/xSumBuffer/cache`(恒定大小、L1 驻留,正是 §3 "state 不 materialize 整轴");`update` ↔ 每个 UB 块的一趟;**二分累加树(`GetCacheId` 用 `idx^(idx+1)` 的位运算定 cache 层)= 核内版的"可结合 merge"**,与 §5.3 跨核 notify 树同构,只是发生在单核 UB 之间。

**(3) `ddf.k.rsqrt/mul`(RMSNorm)→ AscendC 向量 tile**:`Mul→ReduceSum→Rsqrt→Mul`,全程 `LocalTensor` 核内,无 `DataCopy` 跨核、无 Que 跨核——印证 RMSNorm 在第三层就是纯本地 vector,核间无痕。

**三层各司其职**:第一层说**算什么**(算法 + 放置意图);第二层说**怎么分布与协调**(placement / partial / stream / cc.reduce / 完成计数);第三层说**每核怎么算一块**(CATLASS GEMM tile + AscendC 向量)。跨核通信只活在第二层;第三层永远是单核。

## 7. Verifier 规则(死锁自由 by construction;主要查合法性)

1. 计算只写本核 L1;`matmul` 输入 `l1`;`dram_to_l1` 源 `ldram`/目标 `l1`;`handoff via=ldram` 不得跨核。
2. **placement 闭合**:`partial` 被当 dense 消费前必须经 `cc.reduce`/`cc.allgather` 解析;`stream<axis>` 只能顺序消费。
3. **沿归约轴必须经 `reduce_op`**(试图先 materialize 整轴再读则报错——禁止 non-streamable 算子)。
4. `reduce_op`:state 恒定大小;`merge` 标 `@associative` 才允许重排树。
5. carried state L1 驻留,不可被 double-buffer 轮换。
6. **完成计数配平**:每个 `wait(ctr,N)` 的 ctr 恰由 N 个 producer 累加;父入站 slot 数=孩子数。
7. shard 覆盖完整不重叠;batch 多核写 slice 不重叠;融合后活跃 buffer ≤ L1;collective/route ≤ 虚通道/color 预算。
8. **dataflow 图无环**(含 reduce 树)⇒ KPN 确定性 + 无死锁。
9. **驻留闭合(屋脊线,需求 §0.2 / §6)**:标 `l1` 的激活 / 中间值 / reduction state,在 mega-kernel 全程不得降到 `ldram`(spill 偷 S0 带宽、抬高屋脊线);唯一例外是 cost-model 证明 spill 后 S0 仍主导。`ldram` 只承载经 S0 流入的权重 / KV。

性能 hint(algo/tile/fusion)**不得改通信结构、不得把 `l1` 中间值打到 `ldram`**,否则拒绝或退回重验。

## 8. 待定

1. `reduce_op` 开放注册边界(倾向开放,档2:声明式可结合归约,受 verifier 约束,非命令式通信)。
2. 两遍流式算子(RMSnorm/标准 softmax)是否需显式 `two_pass_stream`,还是编译器从 reduce_op 自动识别回扫。
3. reduce 树与 stream 尾段重叠(榨 reduction_tail):靠后核能否预发已稳定部分状态(online softmax 的 m 仍会变,只能分段提交);建议先 profile。
4. `token` 与 `counter` 是否合并成单一"异步值"概念以减 IR 噪声。
5. MoE router / top-k 动态 dispatch(一期范围外):静态 expert 放置 + indexed lookup 已就绪,动态选路与 `cc.*` 的交互待定。
