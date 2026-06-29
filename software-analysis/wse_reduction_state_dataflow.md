# `reduction_state` = online reduction monoid(在线归约 / 无 barrier 跨核合并 / reduce 树拓扑自由)

> WSE 的架构硬约束"所有归约必须在线 / 流式"落成一个语言一等抽象:`reduction_state` 就是一个 **online reduction monoid**。本文证明跨核归约可由它 lowering 成**纯点对点 `write_notify` + 完成计数、全程无 barrier** 的 reduce 树。
> 关联:主文档 §2.2(thesis)、§3.3.4–3.3.8(IR);v2 §0.5 / §7.3。

名字里两个词钉死它的含义,后文不再解释:

- **monoid**:一个满足**结合律 + 单位元**的合并。结合律是 license——它让 reduce 树/环可自由重排、乱序到达、无 barrier。
- **online**:**增量 / 恒定 state / 不物化整轴**(承 online softmax)。对立面 offline(先把整条归约轴 materialize 出来再算)在 WSE 上**非法**:L1 极小、无全局内存,整轴根本放不下。

---

## 0. 为什么它是核心抽象

去 op 化 + 强制在线归约,推到底是一句话:

> **任何"必须看完整条轴才能出第一个结果"的算子,在这门语言里非法。**

这条规则改造了 softmax、layernorm/RMSnorm、`softmax(x)@V` 这类"先归约再用"的链。让它们重新合法的唯一方式,是把归约写成一个 online reduction monoid——一个可结合、可增量的状态:

- online softmax:`(m, l, acc)`(running max / running sum / running weighted output)
- RMSnorm:`(count, sum_sq)`
- 普通 sum-reduce:`(sum)`(退化态:无 rescale、无 finalize)

一个抽象同时解决三件事,且都落成 verifier 可静态检查的规则(§6)——它因此同时是执行模型、同步模型、合法性规则:

| 问题 | 机制 |
|---|---|
| softmax/layernorm 流式化 | `update` 增量吃 tile,state 恒定,永不 materialize 整轴 |
| 跨核归约无 barrier | `merge` 可结合 ⇒ 沿点对点 reduce 树两两合并,无全员栅栏 |
| reduce 树拓扑自由 | `merge` 可结合 ⇒ 编译器随便搭树贴 mesh,结果不变 |

---

## 1. 接口:一个归约 = 一个 online reduction monoid(四个 operation)

```mlir
ddf.reduce_op @online_softmax {
  state  = (m: f32, l: f32, acc: !ddf.l1buf<[d_v], f32>)   // 恒定大小,L1 驻留

  init()                  -> state        // 单位元
  update(state, tile)     -> state        // 吃一块输入(本核流式遍历调用)
  merge(state, state)     -> state        // 合并两个局部状态(跨核 / 跨 tile-group);必须可结合
  finalize(state)         -> result       // 收尾(softmax 的 acc/l;sum 无)
}
```

注册一个 online reduction monoid,必须满足:

- `merge` **可结合**(标 `@associative`),verifier 据此允许编译器任意重排合并树;**可交换**(`@commutative`)进一步允许乱序到达(完成计数天然乱序,§5)。
- `state` **恒定大小**(不随归约轴长度增长)——"永不 materialize 整轴"的硬保证。
- 四个 operation 的 body 是核内 tile 计算,降第三层 tile IR(`ddf.k.*`)。

作者只实现这四个 operation;"流式 + 树形可合并 + 无 barrier + 拓扑无关"由语言这个模具强制给出,不靠纪律。

**`update` 与 `merge` 按输入类型分,不是核内/核间的硬绑定:** `update` 吃**原始 tile**(K/V tile、score tile、matmul tile)推进 state;`merge` 合**两个已成形的 state**。核内/核间只是 lowering 位置——常见落法是 `update` 核内流式、`merge` 核间合并(§3 / §4),但都能反过来:单核把一个大 KV block 切成 sub-block、各 `update` 出小 state 再核内 `merge`(向量 lane / tile-group 的 tree reduction 就是核内 `merge`,§2 的 merge 注释"跨 tile-group"即此);`update` 也能吃已写到本核 L1 的远端 tile(数据来源跨核、计算仍在本核)。所以记成 **`update`/`merge` 是语义角色、核内/核间是 lowering 位置;容量 streaming 轴主要用 `update`、分布 reduction 轴主要用 `merge`**,而非"`update` 永远核内、`merge` 永远核间"。

---

## 2. online softmax 实例化(四个 operation 怎么写,`softmax(QKᵀ)V`)

数学(单 query 沿 key 轴流式遍历 key/value tile):

```
init:    m = -inf,  l = 0,  acc = 0[d_v]

update((m,l,acc), (K_j, V_j)):       # 吃第 j 块 key/value
    s      = Q · K_jᵀ                # 本块分数 [tile]
    m'     = max(m, rowmax(s))
    c      = exp(m - m')             # 旧累积的修正因子
    p      = exp(s - m')             # 本块概率(未归一)
    l'     = l·c + rowsum(p)
    acc'   = acc·c + p · V_j         # 旧 acc 先 rescale 再加本块贡献
    → (m', l', acc')

merge((m_a,l_a,acc_a), (m_b,l_b,acc_b)):    # 合并两核/两段的局部状态
    m   = max(m_a, m_b)
    c_a = exp(m_a - m);  c_b = exp(m_b - m)
    l   = l_a·c_a + l_b·c_b
    acc = acc_a·c_a + acc_b·c_b
    → (m, l, acc)                    # 可结合 ✓ 可交换 ✓

finalize((m,l,acc)):  out = acc / l   # [d_v]
```

`merge` 可结合可交换是关键:key 轴怎么切核、按什么顺序合并都不改结果——这是它能映射成无 barrier reduce 树的数学根据。

ddf 写法:

```mlir
ddf.reduce_op @online_softmax @associative @commutative {
  state = (m: f32, l: f32, acc: !ddf.l1buf<[d_v], f32>)
  init()  { ddf.ret (-inf, 0.0, ddf.k.zero [d_v]) }
  update((%m,%l,%acc), (%Kj,%Vj), %Q) {
    %s  = ddf.k.matmul %Q, %Kj                     // → PTO TMATMUL
    %mn = ddf.k.max %m, (ddf.k.rowmax %s)
    %c  = ddf.k.exp (ddf.k.sub %m, %mn)
    %p  = ddf.k.exp (ddf.k.sub %s, %mn)
    %ln = ddf.k.add (ddf.k.mul %l, %c), (ddf.k.rowsum %p)
    %an = ddf.k.add (ddf.k.mul %acc, %c), (ddf.k.matmul %p, %Vj)
    ddf.ret (%mn, %ln, %an)
  }
  merge((%ma,%la,%aa), (%mb,%lb,%ab)) {
    %m  = ddf.k.max %ma, %mb
    %ca = ddf.k.exp (ddf.k.sub %ma, %m);  %cb = ddf.k.exp (ddf.k.sub %mb, %m)
    %l  = ddf.k.add (ddf.k.mul %la,%ca), (ddf.k.mul %lb,%cb)
    %a  = ddf.k.add (ddf.k.mul %aa,%ca), (ddf.k.mul %ab,%cb)
    ddf.ret (%m, %l, %a)
  }
  finalize((%m,%l,%acc)) { ddf.ret (ddf.k.div %acc, %l) }
}
```

`sum` 退化:state=`(sum)`、merge=加、无 finalize;RMSnorm:state=`(count,sum_sq)`、finalize=`x/sqrt(mean+eps)`。三者走完全相同的 lowering,只是 `merge` 不同。

**`finalize` 与 `update`/`merge` 正交,别混。** `update`(核内)和 `merge`(跨核)**只累加未归一化的分子 `acc` 和分母 `l`,全程不除**;`finalize` 在最末端做唯一一次 `acc/l` 归一化。除法不能塞进 update/merge,两个原因:① 分母 `l` 必须等整条 key 轴累完才定,中途除用的是 partial 分母、结果错;② 除法破坏结合律,隔离到 finalize 才能让 `merge` 保持可结合、reduce 树才能自由重排。所以单核 Flash(没有跨核 merge)同样有 finalize——它是 softmax 归一化本身,不是跨核合并的尾巴。

---

## 3. `ddf.stream`:带 carried state 的流式循环

触发 streaming 的是**容量**:中间分数 / 归约轴装不下 L1 就流式过 tile——这是**单核**的事,不涉及跨核(对照:KV 操作数装不下单核,才触发 §4 的跨核切分)。上一版 `ddf.stream` 只表达"流过 tile",补上"边流边累积可结合状态":

```mlir
%final = ddf.stream axis=key, tiles=%n, reduce=@online_softmax(%Q) {
^stage(%i: index, %st: state):              // %st 是 carried state,跨迭代携带
    %cj = ddf.counter
    %Kj,_ = ddf.move.dram_to_l1 %K[%i], incr %cj   // 异步搬本块 key
    %Vj,_ = ddf.move.dram_to_l1 %V[%i], incr %cj
    ddf.wait %cj, 2
    %st' = ddf.reduce.update @online_softmax, %st, (%Kj,%Vj), %Q
    ddf.yield %st'                            // 传给下一迭代
}                                             // 循环出口:本核局部 state(尚未 finalize)
```

- carried state 整个 stream 生命周期 **L1 驻留且可重写**(`acc` 后期要 rescale),**不能被 double-buffer 轮换掉**——verifier 单独对待(§6 规则 4)。state 很小(`m,l` 标量 + `acc:[d_v]`),L1 压力可忽略。
- `update` 之外的搬运/计算照常 overlap;每核**独立推进自己的 key tile**,无核间同步——这就是"独立 streaming"。

---

## 4. 跨核:key 轴切到多核时,谁来 merge?

**前提是容量**:KV(归约轴操作数)装不下单核,才把 key 轴(或 FFN 的收缩轴)`shard` 到 mesh 的 K 个核;每核 §3 流式算出**自己那段的局部 state**,再沿 reduce 树两两 `merge`。下面把这棵树展开成纯 `write_notify` + 完成计数,逐核证明全程无 barrier。

**先分清两个层次(`merge` 和 `cc.reduce` 不是一个东西):**

- `merge` 是 monoid 的一个 **operation**——纯算术,合两个 state,不涉通信、不涉拓扑。
- 把 `merge` 沿 reduce 树/环铺开 + `write_notify`/完成计数 = **`cc.reduce @online_softmax`**(跨核 collective)。
- 即:`merge` 是算术**零件**,`cc.reduce` 是把零件铺到拓扑的通信**框架**;K 核二叉树 = (K−1) 次 `merge` + (K−1) 段 `write_notify`。§4.2 的逐核 `ddf.reduce.merge` 就是这个铺开。

### 4.1 树形(编译器据 mesh 拓扑选,举 4 核二叉树)

```
c0 ← c1            (level 1: c1 把 S1 写给 c0)
c2 ← c3            (level 1: c3 把 S3 写给 c2)
c0 ← c2            (level 2: c2 把合并后的 S23 写给 c0)
c0 finalize        (根)
```

### 4.2 逐核程序(由 dataflow 图投影到每核**涌现**,非声明)

**叶子 c1**(只依赖自己的 stream):
```mlir
%S1 = ddf.stream axis=key ... reduce=@online_softmax(%Q1) { ... }   // 本核局部 state
ddf.move.write_notify %S1 -> core(c0).slot[1], incr core(c0).ctr0   // 点对点写给父 + 通知
// c1 完事,不等任何人
```

**叶子 c3**:同理 `write_notify %S3 -> core(c2).slot[1], incr core(c2).ctr2`,完事。

**内部核 c2**(既算自己,又收 c3,再转发):
```mlir
%S2  = ddf.stream axis=key ... reduce=@online_softmax(%Q2) { ... }
%ctr2 = ddf.counter
ddf.wait %ctr2, 1                                   // 只等 c3 这一个孩子(点对点)
%S23 = ddf.reduce.merge @online_softmax, %S2, core.slot[1]
ddf.move.write_notify %S23 -> core(c0).slot[2], incr core(c0).ctr0
// c2 完事
```

**根核 c0**(收两个孩子,合并,finalize):
```mlir
%S0  = ddf.stream axis=key ... reduce=@online_softmax(%Q0) { ... }
%ctr0 = ddf.counter
ddf.wait %ctr0, 2                                   // 等 S1(来自c1) 和 S23(来自c2),任意顺序到达
%S01  = ddf.reduce.merge @online_softmax, %S0,  core.slot[1]
%S0123= ddf.reduce.merge @online_softmax, %S01, core.slot[2]
%out  = ddf.reduce.finalize @online_softmax, %S0123  // 只有根 finalize
```

只有**根核** finalize:`acc/l` 的分母 `l` 要等全树合完才是全局值,中间核只 `merge`、不 `finalize`(§2 的正交在跨核这一层的体现)。

### 4.3 为什么没有 barrier(逐条)

1. **每个 `wait` 只盯自己的 counter,counter 只被该核的直接孩子累加。** c0 等 `ctr0==2`,这个 2 只来自 c1 和 c2;mesh 上其它核(隔壁列做别的事的)**完全不参与、不被等待**。点对点,不是"全员到齐"。
2. **完成计数 ⇒ 到达顺序无关。** c1 早到、c2 晚到都行,`wait(ctr0,2)` 只看**数量**到没到 2——兼容硬件"不保证提交顺序"。
3. **依赖结构 = 树,不是栅栏。** c2 晚是真依赖 c3 的数据,不是人造同步点。关键路径 = 树高 `O(log K)` 次 merge + 通信,没有核为"无关的核"等待。
4. **`merge` 可结合 ⇒ 树编译器随便搭。** 想贴 mesh 物理邻接、想换 ring,monoid 保证结果不变,cost model 自由选最贴拓扑的树。

reduce 树是纯点对点 notify 链——"独立 streaming + record/wait + 不 barrier"的执行模型,在最容易塞 barrier 的归约算子上成立。

### 4.4 背压

父核为孩子的入站 state 准备 `slot[1..n_children]`。因为 state 恒定且小(`m,l,acc`),这些 slot 是 L1 里的廉价固定开销,不会像无界 streaming buffer 那样涨爆 L1。孩子复用自己 stream buffer 前,double-buffer 的 slot 复用点天然形成背压(要等"发走了/被读了"的 notify 才能覆写)。背压在这套机制里免费,但 IR 要显式表达 slot 生命周期(verifier 规则 5)。

---

## 5. 这一切在 L0(算子作者界面)是什么样

作者**不写**上面任何 `write_notify`/`wait`/树/slot,只写:

```python
@wse.fused_kernel(target="single_token")
def attention(q, k, v, ...):
    # 沿 key 轴在线归约;reduce 用内置的 online reduction monoid
    o = wse.streaming_reduce(
            over="key",
            reduce=wse.online_softmax,      # 内置 online reduction monoid
            inputs=(q, k, v))
    return o
```

或直接给融合 primitive:
```python
o = wse.flash_attention(q, k, v)            # 内部就是 streaming_reduce(online_softmax)
```

编译器看到 `streaming_reduce(over="key")` + key 轴被 `shard` 到多核,就:① 每核生成 §3 的带 carried-state stream;② 据 mesh 拓扑 + cost model 搭 §4 的 merge 树;③ 展开成 `write_notify`+完成计数;④ verifier 证无死锁(树无环 ⇒ KPN 确定性 + deadlock-free by construction)。

**作者视角只有三件事**:over 哪条轴、用哪个 online reduction monoid、喂什么输入。在线化、跨核、无 barrier、拓扑选树——全在底下。

---

## 6. Verifier 规则(把"禁止 non-streamable 算子"落地)

1. **沿 sharded/归约轴的消费,必须经 online reduction monoid。** 若程序先 materialize 完整归约轴再读(如显式 `gather` 整条 key 轴到一个核再 softmax),报错——这是"禁止非流式归约"的拦截点。
2. **`merge` 必须 `@associative`** 才允许编译器重排树;否则退化成固定顺序链(慢,但仍无 barrier)。可选 `@commutative` 才允许完成计数的乱序到达优化。
3. **`state` 恒定大小**:state 类型不得依赖归约轴长度。违反 ⇒ 不是真在线算法,拒绝。
4. **carried state L1 驻留**:`ddf.stream` 的 carried state 全程不可被 double-buffer 轮换/丢弃;与普通流式 tile buffer 区别分配。
5. **背压/slot 生命周期**:父核入站 slot 数 = 直接孩子数;孩子 `write_notify` 与父 `wait` 的 counter 阈值必须配平(= 孩子数)。
6. **树无环**:reduce 树(及整个 kernel 的 dataflow 图)无环 ⇒ KPN 保证确定性 + 无死锁。verifier 做环检测。

---

## 7. 开放问题

1. **内置闭集 vs 可扩展——已定:开放注册。** 内置 `sum/max/online_softmax/rmsnorm` 覆盖第一/二优先级;性能专家可注册自定义 online reduction monoid(实现四个 operation),合法当且仅当 state 恒定、`merge` 标 `@associative`、四个 operation **纯本地**(不含 I/O、不引用别的核、不分配无界 state)。它是档2"声明式可结合归约",非命令式通信——能写"怎么合"、写不了"发给哪个核",跨核 lowering 归编译器。与"一套语言 + 递进旋钮、不要第二套低层语言"一致。
2. **两遍流式算子(标准 softmax 完整分布、layernorm)——待定。** 需 stream 两次(pass1 求 `(m,l)`/norm,pass2 应用)。语言显式 `two_pass_stream`,还是编译器从 monoid 自动识别"需 finalize 后回扫"?attention 的 `(m,l,acc)` 是一遍的、不卡;RMSnorm 卡。
3. **merge 树尾段重叠——建议先不做。** 最后一块 key 算完才能 `write_notify` 给父;靠后的核能否"分段提交"已稳定的部分状态?`m` 还会变、不能预发 acc。等 profile 出来再看。

---

## 8. 一句话总结

`reduction_state` 是一个 **online reduction monoid**:用四个 operation 把**在线归约、跨核无 barrier 合并、reduce 树拓扑自由**统一成一个抽象,并让"哪些算子合法"变成 verifier 规则。online softmax 实例化它后,跨核归约被证明是纯 `write_notify` + 完成计数的 KPN 树。
