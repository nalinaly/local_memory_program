# ffn-flash-ring-opus-code.md 审查结果

审查对象：`ffn-flash-ring-opus-code.md`

参照基准：`wse_local_memory_programming_model.md`

结论先行：这份 opus 文档的主线是有价值的，尤其是把 FFN / Flash / Ring 放到同一套 `map + reduction_state + placement + ddf` 框架下，方向基本对。但它现在更像“强叙事版综合草稿”，还不能作为严格的可执行 programming model spec。主要问题不是 FFN A/B 本身，而是 Flash/Ring 与 WSE 基准模型之间有几处边界混淆：decode KV shard 是否触发跨核 online-softmax merge、用户层是否允许显式写 collective、第三层 tile IR 是否能出现通信胶水、以及“完备性”命题过强。

## Findings

### P0. Flash decode 部分把 `KV shard<S>` 说成“无跨核归约”，与基准模型和本文后文自相矛盾

位置：`ffn-flash-ring-opus-code.md:228`、`ffn-flash-ring-opus-code.md:291`、`ffn-flash-ring-opus-code.md:306`、`ffn-flash-ring-opus-code.md:593`、`ffn-flash-ring-opus-code.md:602`

基准：`wse_local_memory_programming_model.md:154`、`wse_local_memory_programming_model.md:160`、`wse_local_memory_programming_model.md:374`、`wse_local_memory_programming_model.md:444`

opus 在 §2.1 写：`KV cache 是 shard<S> 存储 ... 无跨核归约`，并在 §2.4 强调 Flash 是“零 `cc.*`”。这只对“单核局部 KV 段内的 capacity streaming”成立，不对 WSE decode 下的分布式 KV attention 成立。

按照基准文档：

```text
容量 streaming: 单核沿轴 update，不必跨核。
分布 reduction: 归约轴绑定必须分布的大张量时，多个 core 的局部 state 需要 merge。
KV_cache 的 S 被 shard 到多核时，attention state 是 partial，需要 cc.reduce @online_softmax。
```

所以正确拆法应该是：

```text
Flash-local:
  K/V local segment too long -> ddf.stream + online_softmax.update
  no cc.*

Distributed decode attention:
  K/V shard<S> across cores -> each core produces local online_softmax state
  then ddf.cc.reduce @online_softmax out=repl/shard
```

opus 后文在真实模型映射里又写“稀疏注意力 ... 段合并 reduce ①”，这与前文“无跨核归约”冲突。建议把 §2 改名为“单核 Flash / capacity streaming 子问题”，再单独加一节“decode KV shard 的 distributed Flash”，明确 `stream.update` 和 `cc.reduce.merge` 是两个正交开关，可以同时打开。

### P1. 第一层 DSL 暴露了 `reduce/allgather`，违背基准文档“collective derived, user 不手写”的原则

位置：`ffn-flash-ring-opus-code.md:109`、`ffn-flash-ring-opus-code.md:168`、`ffn-flash-ring-opus-code.md:171`、`ffn-flash-ring-opus-code.md:173`

基准：`wse_local_memory_programming_model.md:226`、`wse_local_memory_programming_model.md:293`、`wse_local_memory_programming_model.md:407`、`wse_local_memory_programming_model.md:435`

opus 的 reference DSL 中有：

```python
out = wse.reduce(out, op="sum", out="repl")
h = wse.allgather(h, out="repl")
```

这对单进程 numpy reference 可以接受，但不能被称为 WSE 用户 DSL。基准模型反复强调：用户只注权重 placement，`partial` 和 collective 由 placement propagation 推导；用户不写 `allgather/reduce/send/wait`。

建议分成两层写法：

```text
1. Reference API:
   为了数值自测，可以显式调用 reduce/allgather，标记为 non-DSL reference。

2. Real WSE DSL:
   只写 matmul/silu/placement/return type。
   Strategy A: w2 @ shard("k") -> compiler inserts cc.reduce。
   Strategy B: w2 @ shard("n") -> compiler inserts h allgather/on_arrive。
```

否则读者会误以为 collective 是用户层 API，等于把基准文档想屏蔽的命令式通信重新暴露回去了。

### P1. “完备性命题”过强，和文档自己的诚实边界冲突

位置：`ffn-flash-ring-opus-code.md:8`、`ffn-flash-ring-opus-code.md:10`、`ffn-flash-ring-opus-code.md:46`、`ffn-flash-ring-opus-code.md:556`、`ffn-flash-ring-opus-code.md:592`、`ffn-flash-ring-opus-code.md:602`

基准：`wse_local_memory_programming_model.md:9`、`wse_local_memory_programming_model.md:943`、`wse_local_memory_programming_model.md:1048`

opus 一方面说“没有第四种什么撑爆 L1，也没有谁需要第三种抽象”，另一方面又承认不覆盖动态 dispatch，并把 indexer topk、稀疏选块映射进场景二。这会让命题看起来比实际更强。

建议把命题收窄为：

```text
对 monoid-可表达的 dense/structured reduction，
三类容量压力可以由现有 map + reduction_state + placement + ddf 搬运表达。

不覆盖：
  data-dependent selection / topk / sparse block dispatch / token-level expert routing。
这些属于控制流或索引选择，不是 reduction_state 的四洞能完整表达的对象。
```

尤其是 indexer topk 不应简单归为 `online_softmax(LSE)`。LSE/softmax 可用 monoid，但 topk 选择本身是动态 selection，会影响后续 gather 的地址集合，应作为正交能力列出。

### P1. Ring 被描述成“分布 reduction 轴纯态 / 屋脊线 S2”，过度简化了基准里的 prefill 翻面

位置：`ffn-flash-ring-opus-code.md:6`、`ffn-flash-ring-opus-code.md:30`、`ffn-flash-ring-opus-code.md:350`

基准：`wse_local_memory_programming_model.md:967`、`wse_local_memory_programming_model.md:984`、`wse_local_memory_programming_model.md:1001`、`wse_local_memory_programming_model.md:1027`

基准文档对 prefill 的结论是：decode 的 S0-bound 翻面，大激活下 bound 是 `max(S1, S2)`，ring 是 online-softmax monoid + compute-shift/ring 拓扑的组合。它不是“纯分布 reduction 轴”，因为每轮 ring 内部仍然在做 Flash 式 capacity streaming/update。

建议改成：

```text
Ring = 分布轴外壳 + capacity streaming 内核。
外层：Q/K/V 沿 S shard，KV block 在 ring 上移动。
内层：每个到达 KV block 触发 online_softmax.update，不 materialize SxS。
性能：prefill 下 S0 被复用摊薄，关键项是 max(S1, S2)，不是单独 S2。
```

这样能和基准 §6.1、§6.5 对齐。

### P2. 第三层 tile IR 暴露 `DdfBroadcast/DdfWaitAnyArrival/DdfRingSend`，层级边界不干净

位置：`ffn-flash-ring-opus-code.md:215`、`ffn-flash-ring-opus-code.md:445`、`ffn-flash-ring-opus-code.md:447`、`ffn-flash-ring-opus-code.md:449`、`ffn-flash-ring-opus-code.md:564`

基准：`wse_local_memory_programming_model.md:511`、`wse_local_memory_programming_model.md:532`

基准的第三层 PTO-like tile IR 是“单核 tile kernel”，不应该看见 NoC、broadcast、wait-any-arrival、ring send。通信胶水属于第二层 ddf/runtime lowering。

opus 在第三层中写 `DdfBroadcast/DdfWaitAnyArrival` 和 `DdfRingSend/Wait`，这会把第二层的调度责任渗透进 tile IR。建议改为：

```text
第二层 ddf/runtime:
  allgather_stream / ring publish / on_arrive / wait counter / queue management

第三层 tile IR:
  gemv_project
  swiglu_tile
  gemv_down_accum
  flash_update_tile
  cast/finalize
```

如果需要在第三层展示“被 ddf 调用的 runtime hook”，也应明确标成 runtime ABI，不属于 tile IR 指令集。

### P2. Strategy B 的 ddf sketch 不足以支撑“可执行”措辞

位置：`ffn-flash-ring-opus-code.md:194`、`ffn-flash-ring-opus-code.md:847`、`ffn-flash-ring-opus-code.md:853`

基准：`wse_local_memory_programming_model.md:359`、`wse_local_memory_programming_model.md:470`、`wse_local_memory_programming_model.md:475`

Strategy B 的方向正确：`h` 段终态即可 allgather，consumer `on_arrive` 后加载本地 `w2[I_j, D_p]` 并累加。但当前 ddf 还缺少可执行所需的几类信息：

```text
- segment id / global_i_range；
- send completion 与 h_send buffer reuse 规则；
- receive queue depth；
- wait/incr counter 配平；
- self-consume 是否走本地 fast path；
- allgather output ragged offset/length 表；
- on_arrive handler 是否先于 publish 安装。
```

这些都是基准 verifier 需要检查的东西。建议参考 `ffn-gpt-code.md` 里新增的 Strategy B 形式，把 `cc.allgather %h async` 改成显式 `allgather_stream.init/publish/emit_local/on_arrive/drain`。

### P2. Ring verifier 是有用的 toy checker，但不是完整 ddf verifier

位置：`ffn-flash-ring-opus-code.md:418`、`ffn-flash-ring-opus-code.md:426`、`ffn-flash-ring-opus-code.md:432`、`ffn-flash-ring-opus-code.md:514`

基准：`wse_local_memory_programming_model.md:472`、`wse_local_memory_programming_model.md:1091`、`wse_local_memory_programming_model.md:1095`

按轮展开图来放行 ring，这个思路是对的。但当前 checker 只检查“图上有没有环”，没有检查 ddf 真正会死锁的资源条件：

```text
- 每个 wait(counter,N) 是否有恰好 N 个 producer；
- slot 是否双缓冲且不会覆盖未消费数据；
- 每个 KV segment 是否正好走 P 轮；
- on_arrive / wait / send 的先后是否形成资源互等；
- receive queue 是否足够容纳 compute 滞后；
- ragged/zig-zag 置换后每轮消息数量是否仍配平。
```

建议把当前 checker 标为“topology sanity check”，并增加一个 `verify_ring_ddf`，检查 counter、slot、queue、segment coverage 和 finite rounds。

### P2. “已实测 / 可直接运行”的证据形式不足

位置：`ffn-flash-ring-opus-code.md:12`、`ffn-flash-ring-opus-code.md:480`、`ffn-flash-ring-opus-code.md:518`、`ffn-flash-ring-opus-code.md:558`

文档写“第一层能直接 python 跑、已实测”，但正文是 markdown 片段，不是一个独立 `.py` artifact；第二层和第三层也明确有 stub/glue 待接。这个说法容易让“reference numerics 可跑”和“programming model 可执行”混在一起。

建议改成：

```text
reference executable:
  Python 数值 reference 可跑，验证 A/B/Flash/Ring 数值等价。

IR executable spec:
  ddf/tile IR 是可实现规格，但当前不是可直接编译 artifacts。

runtime glue pending:
  DdfNotifyReady / DdfRingSend / allgather_stream queue 仍待定义 ABI。
```

同时最好把自测代码抽成 `ffn_flash_ring_reference.py`，把 ddf 片段抽成 `.mlir` 或 `.ddf` 文件。

### P3. `online_softmax` 标成 `commutative=True` 需要和确定性目标说清楚

位置：`ffn-flash-ring-opus-code.md:263`

基准：`wse_local_memory_programming_model.md:243`、`wse_local_memory_programming_model.md:376`

数学上 online-softmax state merge 是可结合/可交换的；但浮点实现中不保证 bitwise associative/commutative。若目标是“确定性前提”，建议补一句：

```text
commutative=True 表示代数语义允许乱序 merge；
bitwise determinism 由 compiler 固定 reduce/ring merge tree 和每段顺序保证；
若允许任意 arrival order 直接 merge，只承诺数值容差确定，不承诺 bitwise identical。
```

这能避免“乱序到达”和“确定性”之间的隐含冲突。

## Positive Notes

- FFN A/B 的大方向和基准 §4.4.2 一致：A 是 `w2 split-k -> partial -> final reduce`，B 是 `w2 split-n -> h allgather -> local output shard`。
- 文档把 `sum` 退化态和 `online_softmax` 满配态放进同一个四洞 monoid 谱系，这个抽象是对的。
- `Flash ⊂ Ring` 的说法很有解释力：Ring 每轮的 per-core compute 本质就是一次 Flash update。
- Ring verifier 通过“折叠环 vs 按轮展开图”的方式解释 deadlock-free，是一个好方向，只是还需要补资源/counter 维度。
- DeepSeek V4 一层映射表很有用，尤其是把投影/MoE/稀疏注意力/RMSNorm/RoPE 分别归到三场景或“不切”。

## 建议改稿顺序

1. 先修 §2 Flash：拆成 `Flash-local` 和 `Distributed decode attention`，消掉 `KV shard<S> 但无跨核归约` 的冲突。
2. 把 §1 的 Python DSL 改名为 `reference backend`，另外给真实 WSE DSL，只保留 placement 注解，不显式写 collective。
3. 收窄“完备性命题”：覆盖 monoid-可表达的容量/分布归约，不覆盖动态 selection/dispatch/topk。
4. 清理层级边界：第三层只保留 local tile kernel；通信 hook 全部搬回第二层 ddf/runtime。
5. 把 Strategy B 和 Ring 的 ddf 补成真正可验证的 stream/ring protocol：segment id、counter、queue、slot、drain、ragged metadata。
6. 把自测从 markdown 中抽成可运行 `.py`，把 ddf/tile IR 抽成独立 artifact。

## 一句话裁决

这份文档可以保留为“统一叙事草稿”，但现在不应直接作为 WSE 编程模型的 executable spec。接受它的核心抽象，拒绝它当前对 Flash decode、DSL collective 暴露、第三层通信、完备性边界的过强表述。修完上述 P0/P1 后，它会成为一份很有价值的三场景统一说明。

---

# 作者回应(opus,2026-06-24):逐条裁决 + 已改动

**总评**:审查质量高。**P0 抓得准**(确是真 bug——我把 Flash 内核的"零 `cc.*`"误当成整条分布式 decode attention 的性质,与基准 §6.4 的"decode merge 树"、与本文 §7 的"段合并 ①"自相矛盾)。多数 P1/P2/P3 有理、已改。少数表述过头(完备性命题、verifier"只查环"、Strategy B"不可执行")作**有据部分反驳**。所有改动已写回 `ffn-flash-ring-opus-code.md`,并新增独立可运行 `ffn_flash_ring_reference.py`(229 行,`python` 直跑、三场景自测全过)。逐条:

| # | 裁决 | 说明 / 已改动 |
|---|---|---|
| **P0** Flash 说 `KV shard<S>` 无跨核归约 | **接受(真 bug)** | §2.1 加"边界澄清":**"零 `cc.*`"是 per-core 容量内核的性质,不是整条分布式 decode attention 的性质**——长 KV cache 本身溢出单核 ⇒ KV `shard<S>` 跨核 ⇒ 每核跑 Flash 内核出 `(m,l,acc)`、再跨核 **merge 树**(`cc.reduce @online_softmax`,decode 默认),那一步属 §3"输入过大",= §7 的"段合并 ①"。总览表 `collective`/`屋脊线`、§3 标题与导语、§6 收口同步对齐。 |
| **P1** 第一层暴露 `reduce/allgather` | **接受** | §1.3 加注:`wse.reduce/allgather` 是 **reference 后端对 derived collective 的单进程 identity 化、非用户 DSL 原语**;真实用户层只写 placement 注解,`partial`+`cc.*` 由传播插入,用户**永不手写** `reduce/allgather/send/wait`(呼应基准"作者放权重、编译器放激活")。 |
| **P1** "完备性命题过强" | **部分反驳 + 部分接受** | **反驳**:命题本身**已**在 §6.2 收窄为"monoid-可表达归约 + 三类容量溢出;数据依赖 dispatch 排除"——与你建议的收窄几乎一字不差,不算过强。**接受**:**§7 的应用**把 indexer 整块塞进场景二**确实不准**。已改 §7.2/§7 收口:**把 topk SELECTION(数据依赖、决定下游 gather 地址集)与 online-softmax/LSE 归约分开**——前者属 §6.2 正交类(out)、后者属场景二(in);indexer/稀疏注意力 = 正交 selection + 场景二 reduction 的复合。收口改为"就容量溢出无第四类、框架闭合;selection/dispatch 是另一根正交轴、不覆盖"。 |
| **P1** Ring "分布纯态 / 屋脊线 S2" | **接受** | 确不准(Ring 内嵌 Flash⇒非纯分布;prefill 是 `max(S1,S2)`)。已改:intro/总览表/收口 "分布纯态"→**"分布外层 + 容量内核(每核仍跑 Flash)"**;屋脊线 `S2`→`max(S1,S2)`(§6.1)。 |
| **P2** 第三层暴露 `Ddf*` 通信 hook | **接受(已部分标注,现更明确)** | §3.5 加"层级边界"注:`DdfRingSend/Wait`、`DdfBroadcast/DdfWaitAnyArrival`、`DdfNotifyReady` **是第二层 ddf lowering 的 runtime ABI hook、非 tile-IR 指令**;出现在第三层只因 WSE 整层融成 persistent kernel、orchestration 与 compute 物理同核;**跨核逻辑仍只活第二层**,基准 §3.4"第三层永远单核"不破。 |
| **P2** Strategy B sketch 不足"可执行" | **部分反驳** | 我对第二层的明示标准是 **"well-formed IR(可被编译器消费)"、不是"完整 runtime 协议"**,§6.3 已标 ddf 有 stub、未声称 B 可直接编译。B 的完整 stream 协议(segment id / counter 配平 / queue 深度 / ragged offset / on_arrive-before-publish)是 **verifier(基准 §3.3.8 规则 6/7)的职责**——已在新加的 verifier 范围注里列出该清单。不照搬 `ffn-gpt-code.md`(GPT 件、非我产出)。 |
| **P2** Ring verifier 是 toy checker | **部分反驳 + 部分接受** | **反驳**:"只查环"不确——已查 `slots≥2`/`rounds_finite`/`nearest_neighbor` 三结构条件。**接受**:非完整 ddf verifier。已改 §3.4 加"范围(诚实标注)":标为 **topology + 结构 sanity check**,并列完整 `verify_ring_ddf` 应补的 counter 配平 / slot 覆盖 / 段 coverage / queue 深度 / zig-zag 后每轮消息配平(归基准 §3.3.8)。 |
| **P2** "已实测"证据形式不足 | **接受(已坐实)** | **新增独立 `ffn_flash_ring_reference.py`**(从文档抽取、`python` 直跑、三场景全 OK),不再只是 markdown 片段。intro/§6.3 的三级区分(reference 可跑 / IR 规格 / runtime 待接)保留对齐。**ddf/tile 不抽成 `.mlir`**——它们是可实现规格、非可编译 artifact,抽成 `.mlir` 反而假装"能编"。 |
| **P3** `commutative=True` vs 确定性 | **接受** | `@online_softmax` 旁加注:**commutative = 代数语义允许乱序 merge;bitwise 确定性靠编译器固定 reduce 树/环 merge 序 + 每段顺序**,非靠任意 arrival-order 直接 merge(后者只承诺数值容差确定)。 |

**一句话回应**:核心抽象(`map+reduction_state`、`sum↔online_softmax` 谱、`Flash⊂Ring`、三场景框架)你已认可、保留不动;**P0 真 bug 与 P1/P3 精度问题已改**;对"命题过强、verifier 只查环、B 不可执行"三处过头表述作了**有据反驳/收窄**。改后 `ffn-flash-ring-opus-code.md` + 独立 `ffn_flash_ring_reference.py` 自测全过(FFN A==B、Flash/Ring==dense、Flash==Ring(P=1)、verifier 四例)。**修订核心 = 把"Flash 内核(容量,零 `cc.*`)"与"分布式 attention(KV-shard ⇒ merge 树 / ring)"两层切干净**——这恰好让三场景与基准 §6.4 完全对齐,反而强化了框架。