# Code review · `wse.attend` 应当展开,并给出"第一层动词的准入判据"(attention / softmax / rmsnorm 同理)

> **一句话**:我同意要展开 `attend`,但**真正的理由不是"参数会膨胀"(那是前瞻的实用主义),而是 `wse.attend` 与它内部的 `os_update` 是整个三层栈里唯一一处把文档自己的 thesis(`map + reduction_state`)在代码层面推翻的地方**——打分(score)是 map,却被藏进了 reduction_state 的 `update` 里。展开不是给 DSL 加糖,而是把文档已经在第三层做到、却唯独在第一层放弃的"map 与 reduce 分离"补回来(§1–§6)。
>
> **更进一步**,本文把这条具体批评推广成**第一层动词的准入判据**(§7):**能当第一层动词的只有 map;reduction 必须注册成 `reduction_state`、按名引用;movement 必须作拓扑;三者的组合(attention/ffn/conv)由用户组合出来,不作内建动词;selection(top-k/indexer)是正交 dispatch、更不能伪装成 reduction。** 判据有**两条独立的腿**——硬件合法性 + 抽象可扩展——`rmsnorm` 是证明第二条腿独立于内存的干净范例(§8),并顺带揭示 `reduction_state` 与 `placement` 正交:同一个 monoid,replicate 放置就是核内 `update`、shard 放置才是跨核 `merge`。
>
> 本文是对 `ffn-flash-ring-opus-code.md` §2.3 / §3.3 的评审,与 `ffn-flash-ring-opus-code-review-gpt.md` 同向但更进一步;增量见 §9。

---

## 0. 结论(直接回答"该不该展开 / 第一层该不该写 attention·softmax")

**赞成展开;第一层不该有 `attention` / `softmax` / `rmsnorm` 这种动词。** 把理由从"`attend` 太高阶、迷惑、变种表达不了"收紧成三条可证伪的断言:

1. **内部矛盾(最强)**:文档 thesis = "一切算子 = map + reduction_state"(设计文档 §2.1)。`attend` 把 attention 呈现成一个**一等大算子**,而它内部的 `os_update` 把打分 `Q·Kᵀ`(一个纯 map)**焊进了 reduction_state 的 `update`**。这是全栈唯一一处 map 被藏进 reduce 的地方——**正文用代码反驳了自己的标题**。
2. **第三层已经拆开了,第一层反而更耦合**(§2)。文档自己的 §2.5 在 pypto / AscendC 两面都把 score(`pl.matmul`/`BlockMmad`)与 reduction(`merge_online`/`SoftmaxFlashV2`)写成**两个分开的 op**。**第一层比它所 lower 到的第三层更耦合——抽象层级是反的。**
3. **今天就已不完备**(§3)。`attend` 的 `schedule` 只有 `{stream, ring}`,**写不出 §7.4 亲口称为"WSE vs MP=8 分野核心"的 decode merge 树**;`over` 是从不被引用的死参数;`scale` 硬编码、`causal` 是唯一 mask。

这条具体批评其实是一条**通则**的特例——通则见 §7(准入判据)、§8(RMSNorm 范例 + placement 正交)。

---

## 1. 最强论据:`attend` / `os_update` 是全栈唯一一处推翻 thesis 的代码

文档反复声明(设计文档 §2.1 / 本文件 §0.2、§6.1):**attention 不是例外,它只是 `score map + online reduction_state + placement + 数据运动`**。但第一层的代码恰恰把它写成例外:

```python
# 现状(ffn-flash-ring-opus-code.md line 119–135)
def attend(self, q, k, v, reduce, over, schedule, causal=False, P=1, kv_tile=None):
    ...
    st = mono.update(st, Q, K[j:ke], V[j:ke], scale, mask)   # ← update 吃的是 Q/K/V/scale/mask
```
```python
def os_update(st, Qb, Kb, Vb, scale, mask=None):   # line 285
    s = (Qb @ Kb.T) * scale                        # ★ 打分:纯 map、只依赖 (Q,K),与 state 无关 —— 却住在 update 里
    if mask is not None: s = np.where(mask, NEG, s)# ★ mask:elementwise map —— 也住在 update 里
    m_new = np.maximum(st['m'], s.max(-1, ...))    # 这一行起才是真 reduction(依赖 running state)
    ...
```

**`s = Q·Kᵀ·scale` 不依赖任何 reduction state**——它是教科书意义上的 map,本该在 `update` 之外、`update` 之前。把它焊进 `update`,等于宣布"attention 的 reduction 必须知道怎么打分",这正是 thesis 要否定的耦合。文档 §2.3 给的辩护是:

> "注意力在 WSE DSL 里**写不成** `matmul→softmax→matmul`(那会 materialize `[M,Sk]`);唯一合法表达 = 把 map(打分)折进注册的 `online_softmax` reduction_state。"

**这个辩护偷换了概念。** 它把两件事混为一谈:

- **(真)打分必须与 reduction 在同一根流式轴上、逐 tile 交替**——否则 materialize 整条 `[M,Sk]`。
- **(假)因此打分必须是 reduction_state `operation` 的一部分。**

逐 tile 交替**不需要**把 score 焊进 monoid:让 `score_fn` 作为**一个独立的 map、在流式循环体内逐块施加**,产出**有界的** logits tile `[M, tile]` 喂给 `update` 即可。整个循环始终只持有 `[M, tile]`、永不 materialize `[M, Sk]`——§2.3 的硬约束**照样满足**。§2.3 把"score 必须 tiled"错推成"score 必须进 monoid",而这一步错推,正是 attention 在第一层看起来像黑盒的根源。

---

## 2. 杀手锏:文档自己在第三层已经把 score 和 update 拆开了

最有力的证据不在外部,在文档**自己的第三层代码**(§2.5)。第三层 lower 的就是第一层的 `attend`,而它**两面都把打分和在线归约写成两个分开的 op**:

```python
# pypto 面(§2.5,line 360–364)
s  = pl.mul(pl.matmul(q, kb, b_trans=True, out_dtype=pl.FP32), scale)  # ← score:一个独立 pl.matmul
mi = pl.row_max(s); ex = pl.exp(pl.row_expand_sub(s, mi)); li = pl.row_sum(ex)
oi = pl.matmul(pl.cast(ex, pl.BF16, mode="rint"), vb, out_dtype=pl.FP32)
merge_online(o_state, mi, li, oi)                                      # ← reduction:merge_online
```
```cpp
// AscendC 面(§2.5,line 371–373)
BlockMmad(sUb, Q, Kb, true);  Muls(sUb, sUb, scale);                   // ← score:BlockMmad #1 + scale
SoftmaxFlashV2<...>(sUb, sumUb[cur], maxUb[cur], ...);                 // ← reduction:在线 m/l
RescaleAccByExp(accUb, expUb[cur]);  BlockMmad(accUb, sUb, Vb, true);  // ← value map:BlockMmad #2(P·V)
```

**结论刺眼**:`score`(`pl.matmul` / 第一个 `BlockMmad`)在第三层是和 `SoftmaxFlashV2`/`merge_online` **并列的、可单独替换的 op**。**唯独第一层把它们揉进了 `os_update`。** 这意味着:

> **第一层(算子作者表达意图的地方)比它所编译到的第三层(机器执行的地方)更耦合、更不可组合。抽象层级是反的。**

展开第一层,不是引入新东西,是**让第一层至少和第三层一样可分解**——把 §2.5 已经存在的 `pl.matmul | SoftmaxFlashV2` 边界,如实搬回第一层。

---

## 3. 三个今天就成立的不完备(不靠"未来变种")

用户说"做其他变种压根表达不了"——对,但更狠的是:**不必等变种,attend 在文档自己的场景集里就已经漏。**

**(a) `over` 是死参数 —— 配置性是假象。** `attend(..., over, ...)` 的 `over` 出现在签名、注释、两处调用(`over="Skv"`),却**从不被函数体引用**(已 grep 核实:body 里归约轴硬编码为 `Sk = K.shape[0]`)。一个暗示"reduce over 哪根轴可配"的参数,实际轴是写死的——**这正是黑盒抽象的典型气味:用参数名冒充能力。**

**(b) `scale` 硬编码、`causal` 是唯一 mask。** `scale = 1.0/np.sqrt(d)` 写死在 body(line 121),MLA 的非标准缩放、softcap `tanh(s/c)·c`、logit soft-cap 全都塞不进;mask 只有一个 `causal` 布尔,window / block-sparse / sink 各需再加一个参数。**签名已经是一个 grab-bag,且只长不消。**

**(c) 写不出 decode merge 树 —— 而 §7.4 称它为"WSE vs MP=8 分野的核心"。** `attend` 的 `schedule ∈ {stream, ring}`,`else: raise ValueError`。但文档 §3 / §7.4 反复强调**第三种拓扑**:decode 时 KV `shard<S>` 跨核,每核出 per-core `(m,l,acc)`,再 `cc.reduce @online_softmax` 上 **merge 树**(§7.2 的"段合并 reduce ①")。§7.4 原话:

> "WSE 256 核复制不起 128K 压缩 KV ⇒ 必须沿 S `shard<S>` ⇒ 多出 ① 段合并……**WSE 把 KV 推向 `shard<S>`,注意力就从 MP=8 的纯本地变成本文场景二/三的 reduction**。"

**这条被文档判定为整个 WSE 注意力最关键的路径,在第一层 `attend` 里没有任何表达面**——它只活在第二层 ddf。`attend` 连文档自己最看重的场景都写不出。这是"压根表达不了"最硬的实例,且**今天就成立**。

---

## 4. 一处比 GPT 评审更精确的地方:score map 可分离,value map(P·V)不可分离

GPT 评审把 `update` 写成 `wse.reduce_update("online_softmax", st, logits=logits, values=vt)`——**方向对**(吃 logits 而非 Q/K),但它没说清两件事,而这两件事决定签名是否正确:

**(1) `update` 必须同时吃 `values`,因为它拥有第二个 matmul `P·V`,且这个 matmul 不可外提。** 看 `os_update` 的归约段:`p = exp(s - m_new)`、`acc = acc·c + p @ V`。`p` 依赖 **running max `m_new`**(reduction state),所以 `p @ V` **不能**像 `Q·Kᵀ` 那样提到循环外——提出去就要先有全局 `p`,即 materialize `[M,Sk]`。于是诚实的分解是**非对称**的:

| 部件 | 依赖 state? | 能否提出 `update` | 归属 |
|---|---|---|---|
| `s = Q·Kᵀ·scale`(score) | 否 | **能**(纯 map) | `score_fn`(独立 map) |
| `mask(s, i, j)` | 否 | **能**(elementwise map) | `mask`(独立 map) |
| `m_new / c / p / l` | **是** | 否 | `reduction_state.update` |
| `acc += p · V`(value map) | **是**(p 依赖 m) | **否** | `reduction_state.update` **拥有它** |

**所以正确签名是 `update(state, logits, values)`**——它吃**已打分已 mask 的 logits** 与 **values**,内部仍做 `p@V`。GPT 那句"`reduction_state` 不负责 score 怎么算"对一半:它不负责 `Q·Kᵀ`,**但它必须负责 `P·V`**。把这点说清,才不会把签名设计错成 `update(state, logits)`(漏了 values)或 `update(state, q, k, v)`(退回现状)。

**(2) `merge` 与 `finalize` 现状已经是干净的**(`os_merge`/`os_finalize` 只吃 state、不碰 Q/K/V/score)。**手术只需动 `update` 一个 operation 的签名 + 把 score/mask 两个 map 提到循环体**——改动面很小,不是重写。

---

## 5. 改进方向:四件可替换部件(认同 GPT,但收紧两处)

认同 GPT 的四分,但收紧边界:

| 部件 | 是什么 | 关键澄清(opus 收紧) |
|---|---|---|
| **`score_fn`** | `Q·Kᵀ·scale`、MLA latent 解压、ALiBi/bias、RoPE 后打分、softcap、kernelized | 纯 map;`scale` 属这里,**不是 `update` 的硬编码常量** |
| **`mask` vs `select`** | mask:causal/window/block/sink(elementwise map);select:top-k/indexer(数据依赖 dispatch) | **二者必须分开**:mask 是 map,select 是 §6.2 排除的正交 dispatch——`attend(reduce=online_softmax)` 恰恰把这个复合藏起来,而 §7.2 自己花一段强调"**选择 ≠ 归约**" |
| **`reduction_state`** | `online_softmax` / `sum` / linear-attn state / max-LSE | monoid 是 **(logits tile, value tile) → state**;`update` **拥有 `P·V`**(§4),`merge`/`finalize` 只碰 state |
| **`movement` 拓扑** | `stream` / `ring` / **`tree_merge`** / `allgather` / `broadcast_q` | **一等暴露**,因为 S0/S1/S2 屋脊线全靠它解释;**causal 的负载均衡(striped/zig-zag,§3.3 `causal_work_per_core`)属 movement、不属 mask**——它改的是 S 怎么分配到核,这是又一条"movement 必须一等"的理由 |

**展开后的第一层(示意 API;`update` 签名是真改):**

```python
# ① reduction_state 只动 update 一个 operation:吃 (logits, values),不再吃 Q/K/scale/mask
@wse.reduction_state("online_softmax")
class OnlineSoftmax:
    associative = True; commutative = True
    init = staticmethod(os_init)
    @staticmethod
    def update(st, logits, values):                 # ★ logits 已打分+已 mask;values=本块 V
        m = np.maximum(st['m'], logits.max(-1, keepdims=True)); safe = m > (NEG/2); ms = np.where(safe, m, 0.0)
        p = np.exp(logits - ms); c = np.exp(np.where(safe, st['m'], 0.0) - ms)
        return dict(m=np.where(safe,m,st['m']), l=st['l']*c + p.sum(-1,keepdims=True), acc=st['acc']*c + p @ values)
    merge = staticmethod(os_merge); finalize = staticmethod(os_finalize)   # 二者本就干净,不动

# ② score / mask 是独立 map(可整段替换 = 变体的落点)
def score_dot(q, kt, scale):      return (q @ kt.T) * scale                          # MLA/ALiBi/softcap 在此换
def mask_causal(logits, qi, ki):  return np.where(ki[None,:] > qi[:,None], NEG, logits)  # window/sink/block 在此换

# ③ Flash 与 Ring 共享【字面同一个】step;唯一差异 = 外层迭代器
def attn_step(st, q, qi, kt, vt, ki, scale, causal):
    logits = score_dot(q, kt, scale)                       # map
    if causal: logits = mask_causal(logits, qi, ki)        # map
    return OnlineSoftmax.update(st, logits, vt)            # reduction.update(logits, values)

def flash_attention(Q, K, V, kv_tile, causal=False):       # 容量轴
    q = wse.tensor(Q, wse.replicate()); scale = 1.0/np.sqrt(Q.shape[1]); st = OnlineSoftmax.init(Q.shape[0], V.shape[1])
    for kt, vt, ki in wse.stream(K, V, axis="S", tile=kv_tile):          # ← = ddf.stream
        st = attn_step(st, Q, np.arange(Q.shape[0]), kt, vt, ki, scale, causal)
    return OnlineSoftmax.finalize(st)

def ring_attention(Q, K, V, P, causal=False):              # 分布轴:逐核本地 Q 段 + 外层 ring 供 KV
    for c, (q_loc, qi) in wse.shards(Q, axis="S"):
        st = OnlineSoftmax.init(len(qi), V.shape[1]); scale = 1.0/np.sqrt(Q.shape[1])
        for kt, vt, ki in wse.ring(K, V, axis="S", origin=c, rounds=P, slots=2):  # ← = ddf.ring(唯一与 Flash 不同的一行)
            st = attn_step(st, q_loc, qi, kt, vt, ki, scale, causal)
        yield c, OnlineSoftmax.finalize(st)
```

**`attend` 写不出、展开后只是 `merge` 一行的 decode merge 树:**

```python
# decode KV-shard:每核先 Flash 出 per-core state,再 cc.reduce @online_softmax 上树(= §7.4 段合并①)
def decode_sharded(Q, kv_shards, kv_tile, causal=False):
    states = [flash_state(Q, ks, vs, kv_tile, causal) for ks, vs in kv_shards]   # 各核局部 (m,l,acc)
    return OnlineSoftmax.finalize(reduce_tree(states, OnlineSoftmax.merge))      # ★ 第三种拓扑,attend 无此 schedule
```

**变体只改 `score_fn`/`mask`,reduction 与 movement 一字不动**(逐一对照用户的担心):

```python
def score_mla(q, latent, scale, W_uk): return (q @ (latent @ W_uk).T) * scale          # MLA:多一步解压
def mask_window(logits, qi, ki, w):    return np.where((ki[None,:]>qi[:,None])|(ki[None,:]<=qi[:,None]-w), NEG, logits)  # 滑窗
# sink:init 里加一个虚拟 key,或 finalize 分母 += exp(sink - m) —— 落在 reduction_state,不污染 attend 参数
# linear-attn/retention:换 reduce="linear_state"(另一个 monoid)—— 这恰是文档"换 reduction_state"的强项
```

---

## 6. 关键:展开**强化**而非削弱完备性命题(回应"但我们会丢掉一行 diff")

`attend` 的辩护是它让 §2.4「Flash vs Ring = 一个注解对」**视觉上一行**。这是真价值,不能无视。但**展开做对了,完备性命题更强**:

1. **第一层变成第二层的恒等像,§2.4 的翻译表塌成恒等。** 现状 §2.4 需要一张表把 `schedule="ring"` 翻译成 `ddf.ring`——这张表存在,本身就证明 `attend` 是个**只活在第一层、第二层无对应物的漏抽象**。展开后 `wse.stream`/`wse.ring` 直接是 `ddf.stream`/`ddf.ring` 的像,**翻译表变恒等**,三层对应更紧。
2. **`Flash ⊂ Ring` 从"信一个 flag"变成"看见同一段 body"。** §4.2 现在靠 `schedule="stream"→"ring"` 一个开关声称同构;展开后 Flash 和 Ring **字面共享 `attn_step`**(§5),只差 `for ... in wse.stream` vs `wse.ring` 一行——**同构是肉眼可见的代码事实,而非需要信任的参数。证明强度反而上升。**
3. **一行 diff 的"punch"用糖保住,但不承重。** 保留 `attend` 作为 desugar 明示的便利包装:

```python
def attend(q, k, v, *, reduce, schedule, score=score_dot, mask=None, **opts):   # 便利糖,非核心原语
    feed = {"stream": wse.stream, "ring": wse.ring, "tree": wse.tree_merge}[schedule]
    # ... 用 feed 供 KV、score/mask 作 map、reduce 作 monoid —— 正文展示这段 desugar
```
正文主表达用展开版(它**才**证明"attention 不是例外");`attend` 退到附录/脚注,**标注"convenience wrapper、非一等原语",并附 desugar**。一行 punch 留着,但它现在是被展开版**支撑**的结论,而不是掩盖关键路径的入口。

---

## 7. 推广:第一层动词的准入判据(`attend` 只是一个特例)

把 §1–§6 的批评抽象一层,就得到一条**适用于全部算子**的规则——它回答的不是"attend 该不该展开",而是"**什么东西根本就没资格当第一层动词**"。

### 7.1 文档其实已经替你回答了:它没把 FFN 写成 `wse.ffn`

看 §1.3 的 FFN:**没有 `wse.ffn(...)` 这个动词**。FFN 是用户函数 `expert_ffn`,用 primitives **组合**出来的——

```python
g  = wse.matmul(x, w1) @ wse.shard("n")      # map
h  = wse.mul(wse.silu(wse.clamp(g)), u)      # map
out= wse.matmul(h, w2) @ wse.shard("k")      # map,收缩轴被切 → partial
out= wse.reduce(out, op="sum")               # reduction_state("sum") 消解
```

关键:当 matmul 的收缩轴必须跨核归约时,文档**没有把归约焊进 `matmul`**,而是把它**抬出来**成 `reduction_state("sum") + shard("k") + cc.reduce`。`matmul` 始终只是个 tile-local 的 **map 动词**。**文档对 FFN 做对了(authored),只在 attention 破了自己的例(invoked)**——

> **`softmax` 之于 attention,正是 `sum` 之于 FFN**:一个**注册的 reduction_state、按名引用,永不作动词**。
> **`attention` 之于 `attend`,正是 FFN 之于那个(正确地不存在的)`wse.ffn`**:一个**用户组合出来的算子**。

### 7.2 判据:什么能当第一层动词(是分类,不是"高 vs 低")

| 想进第一层的东西 | 是什么 | 判据 | 第一层怎么待它 |
|---|---|---|---|
| `matmul`/`silu`/`scale`/`score`/`mask`/RoPE | **map** | 出第一个结果**不需看全轴**、**不跨核** | ✅ 作动词 |
| `sum`/`online_softmax`/layernorm/**rmsnorm** | **reduction** | **必须看全轴**才出结果 | ⚠️ 注册成 `reduction_state`、**按名引用**,不作动词 |
| `stream`/`ring`/`tree`/`allgather` | **movement** | **跨核供数** | ⚠️ 作拓扑,不折进算法动词 |
| `attention`/`conv`/`ffn` | 上三者的**组合** | = map+reduce+move | ❌ 用户**组合**,不作内建动词 |
| `topk`/`indexer` | **selection = 数据依赖 dispatch**(≠reduction) | 决定地址集合 | ❌ §6.2 正交类,**更不能伪装成 reduction** |

**判据一句话**:**高阶 map**(`matmul`、甚至一个融合的 `score`)当动词没问题;真正不能当动词的是**全轴归一化**(softmax/layernorm/rmsnorm)和**组合算子**(attention)。`silu/matmul` 能进、`softmax/attention` 不能进——**分界不是高度,是类别**:它需不需要看全轴(reduction)、跨不跨核(movement)、是不是上述的组合。

### 7.3 `softmax` 是更深的"不该"——判据有两条独立的腿

`attention` 当动词只是**遮蔽了 map+reduce+move 的分解**;`softmax` 当动词错得更根本:

1. **它就是第一层词汇的原子,不是原子之上的动词。** §2.2 整篇立论是"softmax 必须**重写**成 online reduction monoid"。把 `softmax(x, axis)` 做成 builtin,等于把**全文据以成立的那个抽象**藏进黑盒,用户从此无法写任何变体归一化(sink、softcap、温度、换 monoid),除非你再加 builtin。
2. **在这台机器上,full-axis softmax 根本不可实现 → 动词化是对硬件撒谎。** 无全局内存、bound 在 S0,扫整轴需要 materialize 整条——硬件做不到。组合式词汇的价值恰恰是**让非法程序写不出来**(§2.3 那句"DSL 层把切 reduction 轴逼出来"其实是个通则)。

于是判据有**两条独立的腿**,后面 §8 会用 rmsnorm 证明第二条腿不依赖第一条:

| 腿 | 内容 | 对 softmax/attention | 对 rmsnorm |
|---|---|---|---|
| **硬件合法性** | full-axis 不可 materialize ⇒ 动词是对硬件撒谎 | ✅ 强(Sk 可达 1M) | ❌ 不成立(H 装得下) |
| **抽象/可扩展** | 动词会**藏起 reduction_state、冻结 finalize** ⇒ 变体写不出 | ✅ | ✅ **同样成立** |

### 7.4 唯一合法的"高阶":registry 命名 + 明示 desugar 的糖

不是说这些名字永远不能出现,而是它们必须**透明**:作 **registry 条目**(`reduce="online_softmax"`,和 `sum` 并排、对用户开放注册兄弟项,= §3.0 档2)、或作 **desugar 明示的糖宏**(§6)——**绝不是 opaque builtin 动词**。

### 7.5 落点:这是 §3.0 的立身之本

builtin `attention`/`softmax`/`rmsnorm` 会让 WSE **塌回它定义自己所反对的那一档**:§3.0 说 Groq/Cerebras = "导图编译(用户从已知算子菜单里选、**不写算子**)",WSE = "半自动算子授权(用户**写算子语义**、编译器 derive 分布)"。一旦第一层有 `attention` 动词,用户就是在**从菜单里点 attention**——正是 §3.0 划清界限要避免的。**保住"用户写算子"这条命,第一层就不能有这些动词。**

---

## 8. 第二个范例:RMSNorm —— 证明判据的第二条腿,并揭示 placement 正交

RMSNorm 是检验 §7 判据的**干净案例**:它能把"硬件合法性"和"抽象可扩展"两条腿**分开**。

### 8.1 RMSNorm 同样是组合,且**零新 primitive**

RMSNorm = `x / sqrt(mean(x²)+eps) · g`,拆开:`x²`、`·g`、rescale 是 **map**;`mean(x²)=Σx²` 是 **reduction**。最强的形式是它复用 §1 FFN 那个**已注册的 `sum`**,一个新原语都不加——

```python
def rmsnorm(x, g, eps):                              # 用户函数,组合;无 wse.rmsnorm 动词(正如无 wse.ffn)
    x2  = wse.mul(x, x)                              # map(平方)
    ss  = wse.reduce_over(x2, reduce="sum", over="H")# reduction_state("sum") —— 复用 §1 FFN 同一个 monoid
    inv = wse.rsqrt(wse.scale(ss, 1.0/H), eps)       # finalize 标量(map)
    return wse.mul(wse.scale(x, inv), g)             # finalize-map:逐元素 rescale × gain
```

`square` 是 map、`sum` 是现成 reduction_state、`rescale×gain` 是 map——**zero 新原语,和 FFN 一样**。名字 `rmsnorm` 可作用户函数或 desugar 明示的糖,**就是不能作 opaque builtin**。注意它的 `finalize` 需回看原始 `x` 才能逐元素 rescale ⇒ 正是 §3.3.4 的**两遍流式**,编译器自动识别。

### 8.2 RMSNorm 证明判据的第二条腿独立于内存

上面 §7.3 对 softmax/attention 用了"full-axis 装不下、动词化=撒谎"这条腿。**这条对 RMSNorm 不成立**——单 token 的 hidden(7168)**装得下** L1,Σx² 本地两遍就能算,没有 materialize 不下的问题。

可它**仍然**不该作动词,理由是**另一条腿**:`wse.rmsnorm(x)` 一旦黑盒化,LayerNorm(多减均值)、QK-norm、加 learned bias、换 eps 位置、norm-and-scale 融合……每个变体都得加新 builtin。**所以"不该作动词"的根本原因不是"流式/装不下",而是"不藏 reduction_state、不冻结 finalize"。** RMSNorm 把第二条腿单独拎出来证明了这点。

### 8.3 四件套**优雅降级**:RMSNorm 只用三件、跳过 movement

| 算子 | score/elementwise map | reduction_state | movement | placement | 用了几件 |
|---|---|---|---|---|---|
| **attention** | score-map | `online_softmax` | stream/ring/tree | shard/repl | **四件全用** |
| **FFN** | matmul-map | `sum` | cc.reduce/gather | shard | **四件全用** |
| **RMSNorm** | square/rescale-map | `sum` | **—(无)** | `replicate` | **只 map+reduction_state+replicate** |

同一套 `map + reduction_state + placement + movement` 词汇,**用得着几件就用几件**——这正说明第一层该提供的是**可降解的组合词汇**,而不是 `attention`/`softmax`/`rmsnorm`/`layernorm` 各自为政的动词(后者每加一个就是 §7.5 的"往菜单里塞一道菜")。

### 8.4 placement 正交:同一个 monoid,replicate 是核内 `update`、shard 才是跨核 `merge`

RMSNorm 还揭示一件 §2.4 早讲、但容易漏的事:**reduction_state 这个 monoid 对 placement 是无知的。** 归约跨不跨核,完全由**归约轴的放置**决定,不由 monoid 决定:

| 归约轴 placement | 产 partial? | 触发哪个 operation | 部署轴 | 例子 |
|---|---|---|---|---|
| **`shard`(切到多核)** | 是 | `merge`(跨核,S2) | 分布 reduction | attention KV `shard<S>`、FFN split-k |
| **`replicate`/装得下** | 否 | 只 `update`(核内) | 容量 streaming | **RMSNorm 的 H** |

`x` 一旦 `replicate()`,H 轴在每核都是整份 ⇒ 每核本地把 `Σx²` 算完 ⇒ **没有 partial、`merge` 永不触发、零 S2**。**同一个 `sum` monoid,换个 placement,就从"跨核 merge"退化成"核内 update"。** 这就是 §2.4 两个开关**独立**:`merge` 由 placement 开(shard 才开)、`update` 由容量开(装不下才多块流式)。

**精度**:RMSNorm 的 H(7168)装得下单核 ⇒ 连**多块流式 `update` 循环**都省了,一遍本地归约即出。monoid 四件里实际只点亮:

```
init → update(×1,单块=整轴) → ❌merge(不触发) → finalize
```

### 8.5 代价与门槛(别把 replicate 当免费午餐)

- **replicate 不是绝对免费**:每核冗余算一遍 `Σx²`。文档判它"稳赚",因为这点冗余花的是**空闲 S1**(本就藏在 S0 影子下),换掉的是会爬上关键路径的 **S2 跨核 reduce**(§2.4)。
- **"能不能 replicate"由容量卡死**:RMSNorm 的 H 装得下 ⇒ replicate 是**可选项** ⇒ 核内;attention 的 KV 可达 1M、装不下 ⇒ **被迫 shard** ⇒ 被迫跨核 merge。**同一个 reduction_state;容量决定 placement;placement 决定核内还是跨核**——差别不在 monoid,在归约轴能不能被复制。

### 8.6 这又一次说明 `rmsnorm` 不该是动词

"replicate 还是 shard"这个决定住在**正交的 placement 轴**上,本该由编译器按容量**自动 derive**(装得下就 replicate、哪天装不下就 shard)。一个 `wse.rmsnorm(x)` 黑盒会把这个决定**吞进去**(硬编码 replicate 则 H 一大就崩,或把选择藏起来)。把它写成 `square-map + sum-reduction_state + 一个正常放置的 DTensor`,placement 传播就和别处用同一套机制替它选。**保持 placement 可见且正交,正是组合式表达给你的、而动词会吞掉的东西。**

---

## 9. 与 GPT 评审的异同(便于两份并读)

**同向(认同,不重复):** 拆成 score/mask/reduction/movement 四件;`online_softmax` 与 `stream`/`ring` 保持一等;`attend` 降为 desugar 明示的糖;mask(map)与 top-k/indexer(dispatch)必须分开。

**opus 增量:**
- **把理由从"参数会膨胀"升级为"内部矛盾"**:`attend`/`os_update` 是全栈唯一推翻 thesis 之处(§1),论据从前瞻实用主义变成当下的一致性硬伤——更难被"现在还不需要那些变种"驳回。
- **杀手锏证据**:文档**第三层(§2.5)自己已经把 score 和 reduction 拆开**(`pl.matmul`/`BlockMmad` vs `SoftmaxFlashV2`/`merge_online`),第一层反而更耦合——抽象层级是反的(§2)。
- **精确化签名**:score map 可分离、**value map `P·V` 不可分离**,故 `update(state, logits, values)`、且 update **拥有** `P·V`;`merge`/`finalize` 已干净,手术只动 `update` 一处(§4)。GPT 漏了 values 的不可分离性。
- **当下不完备的三个实证**:`over` 死参数、`scale` 硬编码、**`attend` 写不出 §7.4 称为核心的 decode merge 树**(§3)。
- **反向论证**:展开**强化**完备性命题(翻译表塌成恒等、`Flash⊂Ring` 变肉眼可见),正面回应"丢掉一行 diff"的代价(§6)。
- **推广成准入判据(§7)**:从"展开 attend"上升到"**什么根本没资格当第一层动词**",以 FFN/matmul 现成纪律作锚,适用 layernorm/RMSNorm/conv/topk 全部;并指出判据有**两条独立的腿**(硬件合法性 + 抽象可扩展)。
- **第二个范例 RMSNorm(§8)**:证明第二条腿独立于内存(RMSNorm 装得下却仍不该作动词);揭示**四件套优雅降级**与 **placement 正交**(同一 monoid,replicate=核内 update / shard=跨核 merge),把"算子语义"与"分布决定"两个正交旋钮讲透——这恰是任何高阶动词做不到的。
- **校准用户措辞**:"压根表达不了"精确成立于 {新 score map、selection/dispatch、tree 拓扑};但 attend **仍能**换 monoid(linear attention)与施加纯 mask——把边界划准,论点才不被一个反例掀翻。

---

## 10. 落地清单(最小改动)

1. **`os_update` 改签名** `update(state, logits, values)`,把 `Q·Kᵀ·scale` 与 `mask` 移出为独立的 `score_dot` / `mask_causal` 两个 map(§5)。`os_merge`/`os_finalize` 不动。
2. **第一层新增** `wse.stream(...)` / `wse.ring(...)` / `wse.tree_merge(...)` 迭代器 + `wse.score.*` / `wse.mask.*` 示例;`flash_attention`/`ring_attention` 改写成共享 `attn_step` 的展开版,**正文优先展示展开版**。
3. **补 decode merge 树的第一层表达**(§5 的 `decode_sharded`),坐实 §7.4 那条"WSE vs MP=8 分野核心"在第一层有面可写。
4. **`attend` 降级**:删去死参数 `over`;移到附录/脚注,标注"convenience wrapper、非一等原语",附 §6 的 desugar。
5. **改 §2.3 的措辞**:把"打分必须折进 reduction_state"改成"打分必须与 reduction 在同一流式轴上逐 tile 交替(产出有界 `[M,tile]` logits),但**作为独立 map、不进 monoid**"——消除 §1 指出的概念偷换。
6. **改 §2.4 表**:`schedule` 行换成"movement 拓扑"行,并说明展开后此表塌为第一↔第二层恒等(§6)。
7. **改 §4.2 的同构论证**:从"一个 `schedule` 开关"改为"共享字面同一个 `attn_step`、只差外层迭代器一行"(§6)。
8. **新增一节"第一层动词的准入判据"(本文件 §7)进设计文档**(建议并入 §2.1 thesis 之后或 §3.2 第一层 DSL 之前):给出 map / reduction_state / movement / 组合 / selection 的分类表 + 两条腿,把"用户写算子"从口号变成可检查的准入规则。
9. **把 RMSNorm 作为第二个 worked example 写进正文**(§8):用 `square-map + sum-reduction_state + rescale-map` 组合、零新 primitive,顺带演示 placement 正交(replicate=核内 / shard=跨核)与四件套降级——证明判据不止管 attention。
10. **明确"placement 是 derived、不进算子动词"**(§8.6):凡 reduction 类算子(softmax/rmsnorm/layernorm),输入按普通 DTensor 放置、replicate-vs-shard 交编译器按容量传播,**不得**在任何动词里硬编码放置。

> **一句话收口**:`attend` 不该作正文主表达——不是因为它不方便,而是因为它在代码层面**伪证**了文档的标题命题;展开是把命题**真正证出来**的唯一方式,而文档自己的第三层早已示范了怎么拆。把这条批评推广,就得到**第一层动词的准入判据**:**只有 map 配当动词,reduction 注册成 reduction_state、按名引用,movement 作拓扑,组合算子由用户组合**——`attend`/`softmax`/`rmsnorm` 同理。判据有两条独立的腿,RMSNorm 证明了第二条(不藏抽象)不依赖第一条(装不下),并揭示算子语义与 placement 是两个正交旋钮——**这正是组合式第一层给你、而任何高阶动词吞掉的东西**。
