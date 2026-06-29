# 三种切分场景的可执行推导 —— L1 放不下什么就切什么;兼证编程界面完备性

> **一句话**:L1 SRAM 是硬约束。**某类操作数撑爆 L1,就沿某根轴切分 + 用 `map + reduction_state` 消解**。三类操作数 → 三个场景,本文各做"业务溢出 → 切哪根轴 → 三层编程界面"的**可执行**推导,并整合证明:**同一套界面机制覆盖全部三类溢出**。
> - **场景一 FFN(权重过大)**:weight-stationary 但单核装不下整块权重 ⇒ 切权重——沿收缩轴 k(`split-k`→`partial`→`cc.reduce`)或输出轴 n(`split-n`→`shard`→`gather`);reduction_state = **`sum` 退化态**。
> - **场景二 Flash(中间值过大)**:对长 KV 的中间分数 `S=QKᵀ`[M,Sk] 装不下 ⇒ 切 **reduction 轴 Sk**、online-softmax 流式不 materialize;reduction_state = **`online_softmax` 满配态**,§2.4 **容量 streaming 轴纯态**。
> - **场景三 Ring / merge 树(输入过大)**:Q/K/V(或长 KV cache)装不下单核 ⇒ 切 **seqlen 轴 S** 到多核、跨核合并 per-core 状态;reduction_state = **同一 `online_softmax` 满配态**,§2.4 **分布 reduction 轴(外层)+ 容量内核(每核仍跑 Flash)**;两 topology:**merge 树(decode,query 复制)/ ring(prefill,Q&KV shard)**。
>
> **完备性命题**:三场景共享 `map + reduction_state(online reduction monoid)+ placement + ddf 搬运`,**只在三处取值不同**——① 切什么张量的什么轴;② monoid 是 `sum` 退化态还是 `online_softmax` 满配态;③ 部署在**容量轴**(核内流)还是**分布轴**(核间搬)。**没有第四种"什么撑爆 L1",也没有谁需要第三种抽象**(FFN 零新原语、Flash 零新原语、Ring 仅 `ddf.ring`+verifier 补丁,皆既有原语组合)⇒ 界面对"三类操作数溢出 × 两根部署轴"张成的空间完备。
>
> **诚实边界**:完备性**只就上述空间 + monoid-可表达的归约**而言;**不**覆盖数据依赖的动态 dispatch(MoE top-k、稀疏选块)——正交第三类(控制流,非归约切轴),§8.5.2 已声明"机制已定、一期不下硅"。
>
> **可执行标准**:第一层能直接 `python` 跑、三场景数值各 == 参考(FFN A==B==朴素ref、Flash/Ring==dense);第二层 well-formed ddf MLIR;第三层**仿真实库**(Stream-K 切 K GEMM / 在线-softmax flash 向量核、pypto `pl.*` @ pypto-lib);Ring verifier 是能跑的检查器。**本文吸纳并取代 `ffn-opus-code.md` 与 `flash-ring-two-axes-opus-code.md`**。
>
> **与 `wse_local_memory_programming_model.md` 的分工**:那份是**设计文档**(设计理念 / 原理 / 要求);本文是其**实现补充**——可执行四场景 + 完备性证明 + 完整 ddf 指令集规范(§7)+ DeepSeek capstone(§9)+ helion 对照。**设计理念与原理(为什么 `map + reduction_state` / 三层为什么这么分 / 设计要求)见主文档 §2 / §3**;本文持规范全本与可执行实现。

---

## 0. 统一视角:L1 容量是硬约束,三类操作数溢出 → 三种切分

### 0.1 三场景总览

一个算子的三类操作数——**输入激活 / 权重 / 中间值**——任何一类撑爆本核 L1,都触发切分。三场景各是一类的代表:

| | **场景一 FFN** | **场景二 Flash** | **场景三 Ring** |
|---|---|---|---|
| **放不下的是** | **权重**(weight-stationary 单核装不下) | **中间值**(分数 `S=QKᵀ`[M,Sk]) | **输入**(Q/K/V 激活[S,d]) |
| **切哪根轴** | 权重收缩轴 k / 输出轴 n | reduction 轴 Sk(softmax 归约轴) | seqlen 轴 S |
| **reduction_state** | **`sum` 退化态** | **`online_softmax` 满配态** | **同一 `online_softmax` 满配态** |
| **§2.4 部署轴** | **分布 reduction**(+核内 inter 流式) | **容量 streaming**(核内) | **分布 reduction**(核间环) |
| **数据动?** | partial 上树 / h 环送(动) | 不动(本地 KV 流) | 动(KV 环流) |
| **collective** | `cc.reduce`(A)/ `cc.allgather`(B) | **无(per-core 内核;KV cache 溢出→shard\<S\>→§3 merge 树)** | merge 树(decode)/ `ddf.ring`(prefill) |
| **屋脊线** | **S0**(权重 stream) | **S0**(KV stream) | **max(S1,S2)**(prefill S0 被复用摊薄,§5.1;非单 S2) |
| **典型 regime** | decode 默认(纯权重) | decode + 长 kv_cache | prefill(长 seq) |
| **落界面的新增** | 零新原语 | 零新原语 | `ddf.ring`+verifier 补丁 |

> 这三场景落到一个真实模型(DeepSeek V4 一层)的**逐算子映射**见 **§9**(每个真实算子归哪个场景 / 哪些装得下不切)。

### 0.2 同一套机制,只三处取值不同

三场景跑的是**同一套** `map(本地产出,可能是 partial)+ reduction_state(消解)+ placement(shard/replicate/partial)+ ddf 搬运`(§2.1 thesis)。差异只在:

1. **切什么轴**:FFN 切权重的 k/n;Flash 切分数的 reduction 轴 Sk;Ring 切输入的 seqlen S。**判据归属不同**:权重/输入的切分由 **placement** 决定(切存储 `shard`),中间值的切分由 **容量/cost-model** 决定(切流式 `update`)。
2. **monoid 退化↔满配谱**(§2.2):**`sum` 是退化态**(`update`=核内累加、`merge`=两两加、**`finalize`=无**),FFN split-k 的归约;**`online_softmax` 是满配态**(`update`/`merge` 带 running-max rescale、`finalize`=`acc/l`),Flash/Ring 的归约。**同一 online reduction monoid,FFN 在退化端、attention 在满配端**——本文第一层把两者都 `@wse.reduction_state(...)` 注册进同一个 `wse`,§6.3 实测同时跑。
3. **部署在哪根轴**(§2.4):**容量 streaming**(核内沿一根轴流式 `update`,数据不动,藏 S0)vs **分布 reduction**(归约轴 shard 到多核产 `partial`,`merge` 上树/环搬,藏 S2)。FFN 主要在分布轴(权重 shard)+ 核内 inter 流式;Flash 纯容量轴;Ring 纯分布轴。

### 0.3 完备性命题 + 证法框架

**命题**:界面原语集 `{ map + reduction_state(online reduction monoid)+ placement + ddf 搬运(stream/notify 树/ring) }` 足以表达**三类操作数溢出 × 两根部署轴**的全部组合,无需任何第三种抽象。

**证法**(构造 + 归约):
1. **操作数只有三类**(输入/权重/中间值)——撑爆 L1 的对象基底封闭;**部署轴只有两根**(容量/分布,§2.4 正交)。
2. **三场景各构造性占据一类溢出**,且各落进既有机制:FFN(权重→分布 reduction,`sum`)、Flash(中间值→容量 streaming,`online_softmax`)、Ring(输入→分布 reduction,`online_softmax`)。
3. **无需第三抽象**(逐场景见 §1.6/§2.6/§3.6):FFN/Flash 落界面**零新原语**;Ring 只加 `ddf.ring`+verifier 补丁,二者**本身是既有 `write_notify`/`on_arrive`/`update`+DFS 的组合**。
4. **同一 monoid 跨场景**(§6.1/§6.3 实测):`sum`(FFN)与 `online_softmax`(Flash/Ring)是同一 online reduction monoid 的退化↔满配两端;`Flash ⊂ Ring`(P=1 退化,§6.2);FFN 的 `split-k→partial→cc.reduce` 与 attention 的跨核 online-merge 是**同一个"分布 reduction"**(只 merge 不同)。
5. **诚实边界**:数据依赖动态 dispatch 正交、不在内(§8.5.2)。

### 0.4 为什么 movement 必须一等暴露:helion/GPU 对照 + 三 movement 谱系

第一层把 attention 拆成四件(§2.3:`score`/`mask` map + `reduction_state` + `movement`),其中 **`movement` 是 WSE DSL 相对 helion/Triton(SIMT tile DSL)的本质增量**——其余三件 helion 本就有,唯独**跨核 movement** 是 WSE 独有、且必须一等。

**根因 = 有没有 global memory。** helion 的 flash attention 把 online softmax 写在 `hl.tile` 的 KV 内层循环里(`score=hl.dot`、`update`/`finalize` 用通用算子 + loop-carried `mi/li/acc`),但它**只能表达核内**:`hl.tile` 外层是 grid 并行,**所有归约在核内 loop-carried state、没有跨核 merge 的表达面**。GPU 的跨 block combine(split-KV / Flash-Decoding)落在 **kernel 之外**——各 block 的 partial `(O_i, lse_i)` 写到 **global memory 的 accum buffer**(`out_accum`/`softmax_lse_accum`,见 vendored `flash_attn/flash_api.cpp:326-356` 开 buffer、`torch/_inductor/kernel/flex/flex_decoding.py:433-460` 一趟 rescale-sum 读回),再起一个**独立 combine kernel** 归并。**DSL 里看不到这步,因为它靠 GM 接力两段 kernel。**

WSE **无 GM** ⇒ partial 不能 materialize 到 GM workspace、也没有"第二个 kernel 读回"这一说 ⇒ **跨核 merge 必须就地在 L1、在 DSL 里一等表达**。于是 movement 分三档(都喂字面同一个 `attn_step`,区别只在 KV 从哪来、要不要跨核动):

| movement | KV 从哪来 / state 怎么合 | 数据动? | 流水 | 范畴 | 场景 |
|---|---|---|---|---|---|
| **`wse.stream`** | 本核 KV 沿 `Sk` 切块、DRAM→L1 流过;state 在本核累积 | 不动(**S0**) | S0∥S1 | **核内容量流** | §2 Flash(decode per-core) |
| **`wse.ring`** | KV `shard<S>` 分持各核、沿核环路绕流;每核累积自己 Q 段 state | 绕环动(**S2**) | S0∥S1∥S2 | 跨核 **systolic dataflow**(每核不同输出、**无 merge**) | §3 Ring(prefill) |
| **`reduce_tree`** | 各核先 `stream` 出 per-core `(m,l,acc)`,再沿 merge 树两两归约 | state 上树(**S2**) | S0∥S1∥S2 | 跨核 **collective**(**有 merge**、归约到 `repl`) | §9 decode KV-shard 段合并 |

三档都是"**外层迭代器沿某根轴反复 `update` / `merge` 同一个 state**":`stream` 沿**核内容量轴**(`Sk` 切块、KV 不动)、`ring` 沿**核间分布轴**(轮次、KV 绕环动)、`reduce_tree` 沿**核间归约树**(已成形 state 两两合)——正是 §2.4 两正交轴(容量 streaming / 分布 reduction)在 movement 层的化身;`ring`(systolic、无 merge)与 `reduce_tree`(collective、有 merge)的范畴区别同 `ddf.ring` vs `cc.reduce`(§3.4 / §7)。

**判读**:helion/SIMT 只覆盖第一档(`stream` 的核内);第二、三档(`ring`/`reduce_tree`)正是 GPU 落到 GM workspace + 独立 kernel 的那部分,WSE 把它们**提进 DSL 一等**。所以同一个 `attn_step`,挂哪个 movement 决定 S0/S1/S2 屋脊线怎么走——这是 movement **不能藏进 `attend` 参数、必须一等**的根本原因(也是准入判据 §0.5"movement 作拓扑"那条的由来;GPU 实证的代码锚详见设计文档主文 §3.3.7)。

### 0.5 第一层动词准入判据:什么能当第一层动词、什么不能

§0.4 的 movement 一等是一个特例,背后是一条**适用全部算子**的准入规则——它回答的不是"`attend` 该不该展开",而是"**什么东西根本没资格当第一层动词**"。判据是**分类、不是高低**:看它需不需要看全轴(reduction)、跨不跨核(movement)、是不是上述的组合。

| 想进第一层的东西 | 是什么 | 判据 | 第一层怎么待它 |
|---|---|---|---|
| `matmul`/`silu`/`scale`/`score`/`mask`/RoPE | **map** | 出第一个结果**不需看全轴**、**不跨核** | ✅ 作动词 |
| `sum`/`online_softmax`/layernorm/`rmsnorm` | **reduction** | **必须看全轴**才出结果 | ⚠️ 注册成 `reduction_state`、**按名引用**,不作动词 |
| `stream`/`ring`/`reduce_tree`/`allgather` | **movement** | **跨核供数 / 合 state** | ⚠️ 作拓扑(§0.4),不折进算法动词 |
| `attention`/`conv`/`ffn` | 上三者的**组合** | = map+reduce+move | ❌ 用户**组合**,不作内建动词 |
| `topk`/`indexer` | **selection = 数据依赖 dispatch**(≠reduction) | 决定地址集合 | ❌ §8.5.2 正交类,**更不能伪装成 reduction** |

**判据一句话**:**高阶 map**(`matmul`、甚至一个融合的 `score`)当动词没问题;真正不能当动词的是**全轴归一化**(softmax/layernorm/rmsnorm)和**组合算子**(attention)——分界**不是高度,是类别**。**文档自己早把 FFN 做对了、只在 attention 破过例**:§1 的 FFN 没有 `wse.ffn` 动词,是 `matmul`-map + `sum`-reduction_state + `shard("k")` + `cc.reduce` 组合出来的;唯独 attention 之前用了 `wse.attend`(已在阶段一拆掉)。**`softmax` 之于 attention,正是 `sum` 之于 FFN**:一个注册的 reduction_state、按名引用、永不作动词。

**判据有两条独立的腿**(§4 的 RMSNorm 证明第二条不依赖第一条):

| 腿 | 内容 | 对 softmax/attention | 对 rmsnorm |
|---|---|---|---|
| **硬件合法性** | full-axis 不可 materialize ⇒ 动词是对硬件撒谎 | ✅ 强(`Sk` 可达 1M) | ❌ 不成立(H 装得下) |
| **抽象 / 可扩展** | 动词**藏起 reduction_state、冻结 finalize** ⇒ 变体写不出 | ✅ | ✅ **同样成立** |

第二条腿独立:`rmsnorm` 的 H(7168)装得下、full-axis 合法,但 `wse.rmsnorm` 黑盒一旦定死,LayerNorm / QK-norm / 换 eps 位置 / norm-scale 融合每个变体都得加 builtin——**所以"不该作动词"的根本不是"装不下",而是"不藏 reduction_state、不冻结 finalize"**(§4 用 RMSNorm 单独证这条腿,并揭示 placement 正交)。**唯一合法的"高阶"= registry 命名(`reduce="online_softmax"` 与 `sum` 并排、对用户开放注册)+ 明示 desugar 的糖(附录 §A),绝不是 opaque builtin 动词**——否则 WSE 塌回它定义自己所反对的那一档("从菜单点算子"而非"写算子语义",设计文档 §3.0)。

---

## 1. 场景一 · FFN:权重过大 ⇒ 切权重(`sum` 退化态)

### 1.1 业务场景:decode 默认,权重 weight-stationary 但单核装不下

decode 纯权重路径:激活极小(单 token),**痛点是权重**。DeepSeek V4 单 expert `w1/w3`[3072,7168]、`w2`[7168,3072],384 routed expert——权重总量远超单核 local DRAM 的可用份额,且要 weight-stationary 摊到 256 核 ⇒ **必须切权重**。切完每核一块**完整最终**的权重片段(`shard`,切存储、非 partial),沿收缩轴切则核内算出 `partial`(欠一次归约)。

### 1.2 溢出推导:权重沿 k / n 切;`sum` 退化态

`out = h · w2ᵀ`,`w2`[hidden,inter] 切到 256 核两种切法:
- **split-k(切收缩轴 inter,策略 A)**:每核持 `w2` 的一个 inter 段,算出 `out` 的**部分和** `partial<hidden>` ⇒ 末端一次 `cc.reduce`(`sum`)。
- **split-n(切输出轴 hidden,策略 B)**:每核持 `w2` 的一个 hidden 段,要 `repl` 的输入 `h` ⇒ `cc.allgather(h)`(mesh 上 = ring-forward 绕环、非前端一蹴),收缩 inter 在本核闭合、无末端 reduce。

归约是 **`sum` 退化态**:`update`=核内沿 k 累加,`merge`=跨核两两加,**`finalize`=无**(对照 online-softmax 满配态多一个 running-max rescale + `acc/l`)。A/B **只差 `w2` 一个 placement 注解**(`@shard("k")`↔`@shard("n")`),collective 由 §3.3.6 placement 传播自动 derive。

### 1.3 第一层 · WSE 用户 DSL(可执行;A/B 两策略)

下面 `wse` 后端**三场景共用**(§6.3 一次自测全验);`@` 重载成"挂 placement 注解",`placement` 不改数值(§3.2)。

```python
import numpy as np
from dataclasses import dataclass

# ---------- placement 名词系统(DTensor 代数,§3.3.2)----------
@dataclass(frozen=True)
class Placement:
    kind: str
    axis: str | None = None
    op:   str | None = None
def shard(axis): return Placement("shard", axis=axis)
def replicate(): return Placement("replicate")
def partial(axis, op="sum"): return Placement("partial", axis=axis, op=op)

class DTensor:
    def __init__(self, data, placement=None, storage="l1"):
        self.data = np.asarray(data); self.placement = placement or replicate(); self.storage = storage
    def __matmul__(self, p):                              # 复用 @ 做"挂 placement 注解"(faithful to 主文档 §4.4)
        assert isinstance(p, Placement), "@ 之后只接 placement 注解"
        return DTensor(self.data, p, self.storage)
    @property
    def shape(self): return self.data.shape

class _WSE:
    shard = staticmethod(shard); replicate = staticmethod(replicate); partial = staticmethod(partial)
    _reg = {}
    def tensor(self, data, placement=None, storage="l1"): return DTensor(data, placement, storage)
    # --- FFN map 动词(核内本地计算)---
    def matmul(self, a, w): return DTensor(a.data @ w.data.T)        # w 存 [out,in],y = x·wᵀ
    def silu(self, x):
        d = x.data.astype(np.float32); return DTensor((d/(1.0+np.exp(-d))).astype(x.data.dtype), x.placement, x.storage)
    def clamp(self, x, lo=None, hi=None): return DTensor(np.clip(x.data, lo, hi), x.placement, x.storage)
    def mul(self, a, b): return DTensor(a.data*b.data, a.placement, a.storage)
    def scale(self, x, s): return DTensor(x.data*np.asarray(s), x.placement, x.storage)
    # --- 跨核 collective(参考是单进程 ⇒ identity;真实 ddf 见各场景第二层)---
    def reduce(self, x, op="sum", out="repl"): return DTensor(x.data, replicate(), x.storage)
    def allgather(self, x, out="repl"): return DTensor(x.data, replicate() if out=="repl" else x.placement, x.storage)
    # --- 注册 online reduction monoid(§3.3.4;verifier 守门 §3.3.8)---
    def reduction_state(self, name):
        def deco(cls):
            assert all(hasattr(cls,h) for h in ("init","update","merge","finalize")), "四个 operation 必须填齐"
            self._reg[name] = cls; return cls
        return deco
    # --- movement 拓扑(场景二/三供 KV;= 第二层 ddf.stream/ddf.ring 的第一层像)---
    # 注意力 = score_fn(map) + mask(map) + reduction_state(注册) + movement(下面这三件),四件正交、各自可替换;
    # 不提供 attend 大动词(准入判据 §0.4:组合算子由用户组合;attend 仅作附录 desugar 糖 §A)。
    def stream(self, K, V, axis, tile):                   # 容量轴:单核沿 axis 流式供 KV 块(= ddf.stream)
        Sk = K.data.shape[0]
        for j in range(0, Sk, tile):
            ke = min(j + tile, Sk)
            yield DTensor(K.data[j:ke]), DTensor(V.data[j:ke]), np.arange(j, ke)
    def ring(self, K, V, axis, origin, rounds, slots=2):  # 分布轴:KV 段沿核环流 rounds 轮(= ddf.ring;slots=双缓冲)
        kr = np.array_split(np.arange(K.data.shape[0]), rounds)
        for r in range(rounds):
            ki = kr[(origin - r) % rounds]                # 第 r 轮看 origin 的第 (origin-r) 段(环邻接)
            yield DTensor(K.data[ki]), DTensor(V.data[ki]), ki
    def shards(self, Q, axis, P):                         # 沿 axis 把 Q 切到 P 核(每核一段 = shard<S>)
        qr = np.array_split(np.arange(Q.data.shape[0]), P)
        for c in range(P):
            yield c, DTensor(Q.data[qr[c]]), qr[c]
wse = _WSE()

# ---------- @sum 退化态(FFN split-k 的归约;§2.2)----------
@wse.reduction_state("sum")
class Sum:
    associative = True; commutative = True
    @staticmethod
    def init(shape):         return np.zeros(shape, np.float32)
    @staticmethod
    def update(state, tile): return state + tile      # 核内 k 累加(ddf.k.matmul acc=)
    @staticmethod
    def merge(a, b):         return a + b             # 跨核 notify 树两两 merge
    @staticmethod
    def finalize(state):     return state             # ★ sum 无收尾(online_softmax 才除 l)

# ---------- FFN 算子(A 默认 + B 对照;A/B 只差 w2 一个注解)----------
CLAMP_HI = 7.0
def expert_ffn(x, w1, w3, w2, route_w=1.0):              # 策略 A:split-k 行并行 → 末端一次 cc.reduce
    g = wse.matmul(x, w1) @ wse.shard("n")               # ColumnParallel:split-n → shard<inter>
    u = wse.matmul(x, w3) @ wse.shard("n")
    h = wse.mul(wse.silu(wse.clamp(g, hi=CLAMP_HI)), u)  # SwiGLU,shard<inter> 不落地
    h = wse.scale(h, route_w)                            # 门控乘一次
    out = wse.matmul(h, w2) @ wse.shard("k")             # RowParallel:split-k → partial<hidden>
    out = wse.reduce(out, op="sum", out="repl")          # 末端一次 all-reduce → repl
    return out
def expert_ffn_B(x, w1, w3, w2, route_w=1.0):            # 策略 B:仅 w2 改 split-n + 前端 gather h
    g = wse.matmul(x, w1) @ wse.shard("n")
    u = wse.matmul(x, w3) @ wse.shard("n")
    h = wse.mul(wse.silu(wse.clamp(g, hi=CLAMP_HI)), u)
    h = wse.scale(h, route_w)
    h = wse.allgather(h, out="repl")                     # ★ 前端 all-gather h(derive 自 w2 split-n)
    out = wse.matmul(h, w2) @ wse.shard("n")             # ★ 唯一改动:split-k→split-n,无 partial、无 reduce
    return out
```

**与界面对应**:`@wse.shard("n")` 出 `shard<inter>` 无 reduce(§3.3.5);中间 `h` 不 gather、被 `w2`(切 k)就地吃掉;**A 整段只末端一次 `cc.reduce`**。A/B 全部差异 = `w2` 的 `@shard("k")↔@shard("n")`(§3.3.6 传播 derive collective)。

> **collective 是 derived、不是 user-authored(P1,呼应基准"作者放权重、编译器放激活")**:上面的 `wse.reduce`/`wse.allgather` 是 **reference 后端把"由 placement 传播推导出的 collective"在单进程里显式化**(此处皆 identity、只为数值自测 + 让 A/B 的 collective 落点一眼可见),**不是用户 DSL 原语**。真实 WSE 用户层**只写 placement 注解**(w2 的 `@shard("k")`/`@shard("n")`),`partial` 与 `cc.reduce`/`cc.allgather` 全由编译器据传播插入——用户**永不手写** `reduce/allgather/send/wait`。

### 1.4 第二层 · ddf IR(A:`stream(inter)`+`cc.reduce` / B:`stream(inter)`+`cc.allgather`(async);两者源码都只一个 named collective)

```mlir
// 策略 A:沿本核 inter 段流式(S0∥S1),carry=partial,末端一次 cc.reduce(S2)。
ddf.kernel.persistent @ffn_expert(%x:repl@l1, %w1/%w3:shard<inter>@ldram, %w2:shard<inter>@ldram, %route_w) {
  %yp0 = ddf.reduce.init @sum : partial<inter,sum>@l1                  // L1 驻留累加器(规则7,不 spill)
  %yp = ddf.stream axis=inter, tiles=%niter, carry=%yp0 {
  ^stage(%i, %acc):
      %w1t,%w3t,%w2t = ddf.move.dram_to_l1 %w1[%i]/%w3[%i]/%w2[:,%i]   // S0:三块权重 tile 流入(双缓冲)
      %g = ddf.k.matmul %x, %w1t { dequant=mx<32> }                    // S1:列并行 GEMV
      %u = ddf.k.matmul %x, %w3t { dequant=mx<32> }
      %h = ddf.k.scale (ddf.k.ew (ddf.k.act (ddf.k.clamp %g),"silu"), %u,"mul"), %route_w   // SwiGLU
      %acc1 = ddf.k.matmul %h, %w2t { acc=%acc, dequant=mx<32> }       // S1:核内 k 累加进 partial
      ddf.yield %acc1                                                  // ≡ reduce.update @sum
  }
  %out = ddf.cc.reduce %yp, @sum, out=repl                             // S2:末端一次 all-reduce(notify 树)
  ddf.return %out
}
// cc.reduce lowering = partial<inter>(切 256 核)沿 mesh-aware 二叉树两两 merge(叶核整段即发→内核 merge 上送→根 finalize+broadcast 回),关键路径 O(log K)、叠进下段 S0。
```

**策略 B 展开(collective 怎么藏 = 看 regime;decode 默认 bulk 藏 S0、prefill 才细粒度流式)**:w2 改 `shard<hidden>` ⇒ down-proj 收缩 inter 要"全 h" ⇒ placement 传播(§3.3.6)插**一个** `cc.allgather`。**它要不要切碎,取决于有没有独立工作把它藏住**——这是本节最重要的判断,别一上来就细粒度:

**① decode(默认):collective 微小、藏 S0 之下、不切。** 一个 token:`gather h`(≈6KB)≪ down-proj 载 `w2`(S0,≈86KB/核)。⇒ **bulk 异步发 gather,与 down-proj 自己的 w2 加载(独立、且是瓶颈)并发**,等 w2 载完 gather 早跑完、matmul 不 stall。= §3.3.7 decode 默认("算完一次性发、藏进 S0"):

```mlir
// 策略 B · decode 默认:bulk 异步 gather,藏在 down-proj 的 w2 加载(S0)之下;不切碎(S2≪S0)。
ddf.kernel.persistent @ffn_expert_B(%x:repl@l1, %w1/%w3:shard<inter>@ldram, %w2:shard<hidden>@ldram, %route_w) {
  %h  = ddf.stream axis=inter, tiles=%niter, carry=%0 {            // 段1 up-proj 产本核 h 段(S0=w1/w3 ∥ S1)
  ^s(%i,%_): %w1t,%w3t = ddf.move.dram_to_l1 %w1[%i]/%w3[%i]
             %g=ddf.k.matmul %x,%w1t; %u=ddf.k.matmul %x,%w3t
             ddf.yield ddf.k.scale(ddf.k.ew(ddf.k.act(ddf.k.clamp %g),"silu"),%u,"mul"),%route_w) }
  %hf = ddf.cc.allgather %h { async } : repl@l1                    // ★ bulk 异步发起:与下面 w2 加载【独立】⇒ 并发、不等
  %y  = ddf.stream axis=inter, tiles=%niter, carry=ddf.zero {      // 段3 down-proj 沿 inter 流式(S0=w2 ∥ S1)
  ^t(%j,%acc): %w2t = ddf.move.dram_to_l1 %w2[hidden, inter[%j]]   // S0:载 w2(瓶颈)—— gather 此刻在 NoC 上并发跑
               ddf.yield ddf.k.matmul %hf[inter[%j]], %w2t { acc=%acc, dequant=mx<32> }  // S1:用已 gather 好的 h
  } : shard<hidden>@l1
  ddf.return %y
}
// 并发 = cc.allgather(S2,≈6KB)∥ w2 加载流(S0,≈86KB,瓶颈)⇒ 整个 collective 藏进 S0 阴影、无需切碎。
// 这【不是】allgather-then-barrier —— barrier 只在"等 gather 时无事可做"才发生;decode 有大块独立 w2 加载垫着,gather 早完。
```

**② prefill(变体):S2 大、藏不进 S0 ⇒ 才切碎、与消费者叠。** M 个 token 时权重被复用(reuse=M,§5.1 屋脊线翻面)⇒ S0 摊薄、S2(gather M×h)涨上关键路径 ⇒ 把 gather 沿 **inter** 切片作流式源、down-proj 逐片 fold(到达即算),或用 ring-forward(带宽最优):

```mlir
// 策略 B · prefill 变体(仅当 S2 上关键路径):cc.allgather 沿 inter 切片作流式源,down-proj 逐片 fold ⇒ S2∥S0∥S1 与消费者叠。
%hstream = ddf.cc.allgather %h { async } : stream<slice : inter>   // 沿 inter 切片(feature 轴;allgather 无归约⇒可切,Q13)
%y = ddf.stream over=%hstream, carry=ddf.zero : shard<hidden>@l1 {
^slice(%hs, %acc): %w2s = ddf.move.dram_to_l1 %w2[hidden, inter[%slice]]
                   ddf.yield ddf.k.matmul %hs, %w2s { acc=%acc } }   // 收一片即算一片 + 载对应 w2
```

**lowering + 第三层**:**collective 落硅由 cost model 按 regime 选**——decode = **bulk 硬件 collective**(`DdfHwAllgather`,映射 NoC multicast 引擎、藏 S0 下;**硬化 NoC 在此最值**:O(log P) 做掉小而延迟敏感的 gather、还把 PE 解放去啃权重流);prefill = **tiled/ring**(`DdfRingSend/Wait` 最近邻带宽最优,或广播形才 tiled-HW)。两者都是 **runtime ABI hook、非 tile 指令** ⇒ **到第三层 `allgather` 作为 op 消失**,只剩单核 `block_mmad`(本片 × 本核 w2 列)+ 收发 hook(主文档 §3.4"第三层永远单核")。**L2 不变**:都是一个 `cc.allgather { async }`,bulk-vs-tiled 是 lowering 的事。 **source-tag(prefill 必需)**:prefill 的 per-segment 收发**不是裸 counter**——down-proj 要按到达的 inter 段 `j` 去配 `w2[hidden, inter_j]`(上面 `^slice(%hs,%acc)` 的 `%slice` 就是这个段标签),所以底层 notify 必须带 `(src_id, seg_id, epoch)`:counter 只数"来了几个"、给不出"哪段",而按源配权重必须知道是哪段;`epoch` 防 persistent kernel 跨 token 复用 slot 时旧 notify 污染新轮。完整四点(source-tag / fold contract / ring 投递 / bitwise)见设计文档 §3.3.7「数据驱动 allgather」。

**对照 A**:A=末端 `cc.reduce`、B=前端 `cc.allgather`,**decode 下两者都藏进 S0**(A 藏下段 S0、B 藏 w2 加载 S0)、都不切;**prefill 下两者才上关键路径**,切自由轴软流水(A reduce-scatter chunk、B gather slice / ring)。**decode 默认仍是 A**(1 次 collective、搬小结果 7168;B 要 2 次)。**B↔Ring 同构是 prefill 变体的事**(都 ring-forward 流式、只 monoid `@sum`↔`@online_softmax`,§6.2)。

### 1.5 第三层 · tile IR(对接 CATLASS / AscendC 等价件,符号名示意、不逐字绑定)

第三层永远单核、降现成核内 tile 库(主文档 §3.4),不新造。三层分工的例证:Stream-K 的跨块 partial 合并,普通设备走 GM workspace(全局内存);**WSE 无全局内存 ⇒ partial 落点原地迁到 L1 + 触发第二层 `cc.reduce` 的 ddf counter**。

```text
// w1/w3(split-n):block_mmad,无跨块 partial,直接出本核 inter 段。
// w2(split-k):stream_k_matmul + 自定义 epilogue —— partial 从 workspace 迁到 L1、触发跨核 reduce。
// stream_k_epilogue_to_l1:取代写 GM workspace 的 stream_k_epilogue,partial 落 L1 累加器
stream_k_epilogue_to_l1(yp_l1, block_acc, unitflag, ddf_ctr):
    FINAL_ACCUMULATION = 3
    add(yp_l1, yp_l1, block_acc, N)                       // ★ L1 partial 累加器(取代 GM workspace);核内跨 K-block 累加
    if unitflag == FINAL_ACCUMULATION: DdfNotifyReady(ddf_ctr)   // ★ 整段 k 完 → 触发 cc.reduce 的 leaf write_notify
// SwiGLU 降 SwiGLU 向量核:clamp min/max + silu(mul→exp→sigmoid→mul) + ×up + ×route_w。
// 策略 B 的第三层(随 regime,L2 同一 cc.allgather):decode = w2 block_mmad + bulk DdfHwAllgather(NoC collective 引擎、藏 w2 加载 S0 下);prefill = DdfRingSend/DdfRingWait 环编排(= §3.5 Ring 同款,写槽≠算槽:S2 发段∥收段、S0 载 w2、S1 累加);w1/w3+SwiGLU 两 regime 逐字共用。
```

**核内双缓冲(S0:权重流)**:w1/w3/w2 的 `local_dram→L1` tile 搬运走同款通用双缓冲队列 `dbuf<depth=BUFFER_NUM=2>` ping-pong(对照 §2.5 通用双缓冲队列写法)——MTE 载第 i+1 个权重 tile(**S0**)∥ Cube 算第 i 个(**S1**)。FFN 的 S0 就是权重流(场景一 = 权重过大),双缓冲是它打满 S0 屋脊线的关键;Stream-K 切 K 的 `L0 ping-pong`(主文档 §3.4)是同一纪律落在 L0C 累加器上。完整 ping-pong 写法见 §2.5(`BUFFER_NUM=2` + `copy_in`/`compute` 生产-消费)。

### 1.6 A/B 抉择 + 完备性小结(场景一)

**decode 默认 A**(1 次 collective:reduce 搬小结果 7168;B 要 gather h 3072 + 可选尾端 gather = 2 次)。**B 的价值 = 显形 allgather 的并发范式**(send-as-produced + 到达即算),与 Ring 的 send-as-produced 环同范式(§6.2)。**完备性**:FFN 落三层界面**零新原语**——`sum` 退化态 monoid + `shard`/`partial` placement + `cc.reduce`/`cc.allgather`(既有);权重溢出这类需求,既有抽象原样覆盖。

---

## 2. 场景二 · Flash:中间值过大 ⇒ 切 reduction 轴(`online_softmax` 满配态)

### 2.1 业务场景:decode + 长 kv_cache,M=1

decode 每步 1 个 query token,要 attend 整条 KV cache(`Sk` 可达 128K~1M)。MLA 下 `num_kv_heads=1`,单 token 的 128 个 query head 都 attend 同一 latent ⇒ 归约对象是分数阵 `[M,Sk]`(M=128)。**本场景聚焦"中间分数 `[M,Sk]` 装不下核内"这一容量子问题** ⇒ 切 reduction 轴、online-softmax 流式——这是 **per-core 内核,零 `cc.*`**。

> **边界澄清(P0,呼应基准 §6.4 / 本文 §3 与 §9)**:长 KV cache 本身也溢出单核,**真实 decode 把 KV `shard<S>` 跨核** ⇒ 每核跑本 Flash 内核出 per-core 状态 `(m,l,acc)`,再跨核 **merge 树**(`cc.reduce @online_softmax`,decode 默认归约,基准 §3.3.7/§6.4)合并——那一步属 **§3"输入过大"(分布合并的 decode-树 变体)**,即 §9 的"段合并 reduce ①"。**所以"零 `cc.*`"是 Flash 内核的性质,不是整条分布式 decode attention 的性质**:§2 只推 per-core 容量内核,KV-shard 的跨核合并见 §3(与 prefill ring 同构、只换 topology)。

### 2.2 溢出推导:为什么切 reduction 轴 + 为什么是满配态 monoid

**(a) 中间 buffer 多大**(`[M,Sk]` fp32 = `M·Sk·4B`;UB≈192KB、L1 取 2MB 示意):M=1 时 Sk=128K→0.5MB(溢 UB)、Sk=1M→4MB(溢 L1);MLA M=128 时 Sk=128K→64MB 全面溢出 ⇒ 必须沿 Sk 分块、不 materialize 整条。

**(b) 为什么需要满配态(running rescale)**:softmax 分母要看完整 Sk,切块后每块 `exp` 要减全局 max ⇒ 维护恒定大小 `state=(m,l,acc)`,每来一块按新 max rescale 既往状态(`c=exp(m_old−m_new)`)。**`sum` 退化态不够**(它无 rescale、无 finalize);attention 要 `online_softmax` **满配态**——这正是 §0.2 monoid 谱系的满配端。

### 2.3 第一层 · WSE 用户 DSL(裸 numpy 参考 + DTensor/reduction_state 表达)

**关键**:注意力在 WSE DSL 里**写不成** `matmul→softmax→matmul`(那会 materialize §2.2 的 `[M,Sk]`);合法表达 = **`score_fn`(map)+ `mask`(map)+ `online_softmax` reduction_state + movement,逐 tile 交替**。**打分必须与 reduction 在同一根流式轴上逐块施加**——产出有界的 `[M,tile]` logits 即喂 `update`,整循环只持 `[M,tile]`、永不 materialize `[M,Sk]`;但它**作为独立 map、不进 monoid**(准入判据 §0.4:`score`/`mask` 是 map,`update` 只吃已打分已 mask 的 logits + values、内部拥有 `P·V`)。"切 reduction 轴"是 DSL 逼出来的容量约束,**不是把打分焊进 monoid**。**裸 numpy 参考保留**作 ground truth。

```python
NEG = -1.0e30
# ---------- (a) 裸 numpy 参考:四件分离「map(score/mask)」与「reduction(update/merge/finalize)」----------
# ★ score/mask 是独立 map、不进 monoid(准入判据 §0.4):update 只吃【已打分已 mask 的 logits】+ values,内部拥有 P·V。
def score_dot(q, kt, scale):     return (q @ kt.T) * scale                              # map:打分(可替换 = MLA 解压 / ALiBi / softcap / RoPE 后打分)
def mask_causal(logits, qi, ki): return np.where(ki[None,:] > qi[:,None], NEG, logits)  # map:mask(可替换 = window / sink / block-sparse)
def os_init(M, dv): return dict(m=np.full((M,1),NEG), l=np.zeros((M,1)), acc=np.zeros((M,dv)))
def os_update(st, logits, values):                     # update operation:吃 logits+values、在线 rescale(容量轴);★ update 拥有 P·V(p 依赖 running max、不可外提)
    m_new = np.maximum(st['m'], logits.max(-1, keepdims=True))
    safe = m_new > (NEG/2); m_sfe = np.where(safe, m_new, 0.0)
    p = np.exp(logits - m_sfe); c = np.exp(np.where(safe, st['m'], 0.0) - m_sfe)   # c = 旧状态 rescale 系数
    return dict(m=np.where(safe, m_new, st['m']), l=st['l']*c + p.sum(-1,keepdims=True), acc=st['acc']*c + p@values)
def os_merge(a, b):                                    # merge operation:合两段独立 state(分布轴:跨核/跨轮)
    m = np.maximum(a['m'], b['m']); safe = m > (NEG/2); ms = np.where(safe, m, 0.0)
    ca = np.exp(np.where(safe,a['m'],0.0)-ms); cb = np.exp(np.where(safe,b['m'],0.0)-ms)
    return dict(m=m, l=a['l']*ca+b['l']*cb, acc=a['acc']*ca+b['acc']*cb)
def os_finalize(st): return st['acc'] / np.maximum(st['l'], 1e-30)   # finalize operation:O = acc / l(满配态独有)
def attn_step(st, q, qi, kt, vt, ki, scale, causal):   # ★ Flash 与 Ring 字面共享的一步 = map(score)+map(mask)+reduction.update
    logits = score_dot(q, kt, scale)                   # map:打分
    if causal: logits = mask_causal(logits, qi, ki)    # map:mask
    return os_update(st, logits, vt)                   # reduction.update(logits, values)
def dense_attn(Q,K,V,causal=False):
    s = (Q@K.T)/np.sqrt(Q.shape[1])
    if causal: s = np.where(np.arange(K.shape[0])[None,:] > np.arange(Q.shape[0])[:,None], NEG, s)
    s = s - s.max(-1,keepdims=True); p = np.exp(s); p /= p.sum(-1,keepdims=True); return p@V
def flash_ref(Q,K,V,kv_tile,causal=False):             # 裸 flash:单核沿 Sk 流式,逐块 attn_step
    M,d = Q.shape; dv = V.shape[1]; Sk = K.shape[0]; scale = 1.0/np.sqrt(d); st = os_init(M,dv)
    for j in range(0,Sk,kv_tile):
        ke = min(j+kv_tile,Sk)
        st = attn_step(st, Q, np.arange(M), K[j:ke], V[j:ke], np.arange(j,ke), scale, causal)
    return os_finalize(st)

# ---------- (b) WSE DSL:注册 online_softmax 满配态 + Flash = movement(stream) × 共享 attn_step ----------
@wse.reduction_state("online_softmax")                 # 满配态;init/update/merge/finalize = (a) 裸参考;与 @sum 退化态并列
class OnlineSoftmax:
    associative = True; commutative = True   # merge 标可结合/可交换;bitwise 确定性靠编译器固定 reduce 树/环 merge 序(P3,非靠任意 arrival-order)
    init = staticmethod(os_init);  update = staticmethod(os_update)    # ★ update 吃 (logits, values),不再吃 Q/K/scale/mask
    merge = staticmethod(os_merge); finalize = staticmethod(os_finalize)

def flash_attention(Q, K, V, kv_tile, causal=False):   # Flash:KV shard<S>、Q repl、movement=stream
    q = wse.tensor(Q, wse.replicate())
    k = wse.tensor(K, wse.shard("S"), storage="ldram"); v = wse.tensor(V, wse.shard("S"), storage="ldram")
    scale = 1.0/np.sqrt(Q.shape[1]); st = OnlineSoftmax.init(Q.shape[0], V.shape[1])
    for kt, vt, ki in wse.stream(k, v, axis="S", tile=kv_tile):       # ← movement:容量轴流式(= ddf.stream)
        st = attn_step(st, Q, np.arange(Q.shape[0]), kt.data, vt.data, ki, scale, causal)
    return OnlineSoftmax.finalize(st)                                 # finalize:acc / l(只此一次除)
```

### 2.4 第二层 · ddf IR(`ddf.stream` + `reduce.update`,**零 `cc.*`**)

**Flash / Ring / decode-tree → ddf lowering 对照**(第一层换的只是 `wse.stream`/`wse.ring`/`reduce_tree` 一个 **movement**;`attn_step`(score+mask+`update`)字面共享 ⇒ 展开后第一↔第二层翻译表**塌成恒等**,不再是"schedule 神秘开关"):

| 第一层 movement | Flash(`wse.stream`) | Ring(`wse.ring`) | decode-tree(`reduce_tree`) |
|---|---|---|---|
| Q placement | `replicate()`→`repl@l1` | `shard("S")`→`shard<0:S>@l1` | `replicate()`(query 复制) |
| K/V placement | `shard("S")@ldram` | 同左 | `shard<S>@ldram`(KV 跨核) |
| `attn_step`(score+mask+update) | `ddf.reduce.update@online_softmax` | **字面同左** | **字面同左** |
| **movement 拓扑(唯一分叉)** | **`ddf.stream axis=Skv`** | **`ddf.ring axis=core rounds=P slots=2`** | **`ddf.cc.reduce @online_softmax`(merge 树)** |
| 流水 / collective | `counter`+`wait` 盯 KV load(**S0**),**无 `cc.*`** | `nbr_ctr`/`my_ctr` 环邻(**S2**)+双缓冲 | per-core state 上 notify 树(**S2**) |
| verifier | 无环 trivially | 折叠环→按轮展开放行(§3.4) | 树非环(§7) |

```mlir
ddf.kernel.persistent @flash_decode(%Q:repl@l1, %K/%V:shard<0:S>@ldram) -> (repl@l1) {
  %st0 = ddf.reduce.init @online_softmax                 // (m,l,acc) 恒定大小、L1 驻留(§5.1 唯一留存的铁律)
  %st = ddf.stream axis=Skv, tiles=%nblk, carry=%st0 {   // 沿 reduction 轴(Sk)流式(§2.4 容量行)
  ^blk(%j, %s):
      %Kb,%Vb = ddf.move.dram_to_l1 %K[%j]/%V[%j]         // S0:KV 块流入(双缓冲)
      %s1 = ddf.reduce.update @online_softmax, %s, (%Q,%Kb,%Vb), %scale   // S1:在线 m/l/acc 更新
      ddf.yield %s1
  }
  %O = ddf.reduce.finalize @online_softmax, %st          // O = acc / l
  ddf.return %O
}
// ★ 完备性证据(零新原语):整核【没有一条 cc.*】—— 容量轴纯态、数据不动(对照在线-softmax 单核 recompute 向量核)。
```

### 2.5 第三层 · tile IR(helion→pypto 真实链 + pypto/AscendC 面)

第三层永远单核,**两面都把「buffer 切分(KV 沿 Sk 分块流式=切 reduction 轴)+ online-softmax(running rescale)」摆明面**。

**helion → pypto 真实链(`attn_step` 的可跑化身)**:第一层的 `attn_step`(score map + online `update`)不是凭空设计——它字面就是真实 tile DSL **helion** 的 flash attention 内层(`inductor-pto/.../tests/helion/static/test_attention.py::_attn_online_kernel`,`@helion.kernel(backend="pto")` 已 a2a3sim 验证 vs `F.sdpa`)。helion 的 KV 内层循环 = `wse.stream`,逐句对上 score/update:

```python
@helion.kernel(backend="pto", static_shapes=True)        # backend="pto" ⇒ 真 lower 到下面的 pypto @pl.program(非仿真码)
def attn(q, k, v):
    m, d = q.shape; n = k.size(0); scale = 1.0/math.sqrt(d); out = torch.empty([m, d], dtype=q.dtype, device=q.device)
    for tile_m in hl.tile(m):                             # Q 行分块(grid 并行 = per-core)
        mi = hl.full([tile_m], float("-inf")); li = hl.full([tile_m], 0.0); acc = hl.zeros([tile_m, d])  # = OnlineSoftmax.init
        qi = q[tile_m, :]
        for tile_n in hl.tile(n):                         # ★ KV 内层 = wse.stream(沿 Sk 切块、KV 不动、零跨核)
            kj = k[tile_n, :]; vj = v[tile_n, :]
            scores = hl.dot(qi, kj.transpose(0, 1)) * scale          # ★ score = 独立 map(= score_dot;与下面 update 是分开语句)
            m_new = torch.maximum(mi, torch.amax(scores, -1))        # ┐
            p = torch.exp(scores - m_new[:, None]); alpha = torch.exp(mi - m_new)   # │ = os_update:running-max rescale
            li = li * alpha + torch.sum(p, -1)                       # │   inline 命令式、通用算子 + loop-carried
            acc = acc * alpha[:, None] + hl.dot(p.to(v.dtype), vj); mi = m_new   # ┘   acc 内部持 P·V(= update 拥有 P·V)
        out[tile_m, :] = acc / li[:, None]               # = OnlineSoftmax.finalize(acc / l)
    return out
```

**三点印证**(对齐分层决定 + review):① **核内 `update` 用 helion inline 风格**(通用 `torch.exp/maximum/sum` + loop-carried `mi/li/acc`)就够、无须把 monoid 写成注册类——和第一层 `attn_step` 同构;② `score`(`hl.dot`)与 reduction(`mi/li/acc`)是**分开语句**,印证"score 是独立 map、不进 monoid"(§2.3);③ `backend="pto"` 把它**真 lower 到下面的 pypto `@pl.program`**——"第一层 `attn_step` → 第三层 PTO"这条链**真能跑**。**但 helion 只到这一档(核内 `stream`)**:它没有 `wse.ring`/`reduce_tree` 的跨核表达(§0.4),那是 WSE 在 helion 之上提进 DSL 一等的部分。

```python
import pypto.language as pl   # 真实 DSL(pypto-lib/examples/intermediate/softmax.py)
@pl.jit.inline
def flash_decode(q, k, v, o, scale, KV_TILE):
    for blk in pl.pipeline(pl.cdiv(SK, KV_TILE), stage=2):       # 沿 Sk 双缓冲流式(= ddf.stream)
        kb = k[blk*KV_TILE:(blk+1)*KV_TILE,:]; vb = v[blk*KV_TILE:(blk+1)*KV_TILE,:]
        s  = pl.mul(pl.matmul(q, kb, b_trans=True, out_dtype=pl.FP32), scale)   # 真码:b_trans=True
        mi = pl.row_max(s); ex = pl.exp(pl.row_expand_sub(s, mi)); li = pl.row_sum(ex)   # qk_pv(update)
        oi = pl.matmul(pl.cast(ex, pl.BF16, mode="rint"), vb, out_dtype=pl.FP32)
        merge_online(o_state, mi, li, oi)                        # merge_norm(跨块在线合并)
    o[:] = pl.row_expand_div(o_state.acc, o_state.l)             # finalize
```

```text
// 向量核面(flash-attention 向量核):①buffer 切分(for loop 沿 Sk 流块,分数只存 [M,Skb])②online-softmax(running max/sum 显式 in→out + 累加器 rescale)。
for loop in 0 .. s_inner_loops:                                  // ①切 reduction 轴
    copy_kv_dram_l1(Kc, Vc, loop);  mma(s_ub, Q, Kb);  mul(s_ub, s_ub, scale)
    online_softmax_flash(s_ub, sum_ub[cur], max_ub[cur], s_ub, exp_ub[cur],
                         first?def_sum:sum_ub[prev], first?def_max:max_ub[prev]);   // ②在线 m/l
    rescale_acc_by_exp(acc_ub, exp_ub[cur]);  mma(acc_ub, s_ub, Vb, acc=true)       // acc rescale + PV
// 不藏在库里的手写版见 block-sparse online-softmax epilogue(block_reduce_max→gm, dm=exp(Δgm), block_reduce_sum→gl)。
```

**核内双缓冲(S0∥S1)摊开 = §6.4 通则在单核的落地**(上面 `copy_kv_dram_l1` / `pl.pipeline(stage=2)` 一句话的展开;对照通用双缓冲队列的 `BUFFER_NUM=2` + `process(){copy_in;compute;copy_out}`):

```text
// 通用双缓冲:深度 2 队列 + copy_in(产)/compute(耗) 分段;框架据深度自动让 copy_in(j+1) 叠 compute(j)
BUFFER_NUM = 2                                                // ★ 深度 2 = ping-pong
dbuf<depth=BUFFER_NUM> in_k, in_v                            // KV 块 L1 入队(MTE→L1,喂 Cube)
init_buf(in_k, BUFFER_NUM, KV_TILE*d*sizeof(T));  init_buf(in_v, BUFFER_NUM, KV_TILE*dv*sizeof(T))
process():
    for j in 0 .. s_inner_loops:  copy_in(j); compute(j)     // 切 reduction 轴 Sk;深度2 ⇒ 流水
copy_in(j):                                                  // —— S0 生产者(MTE 引擎)
    kb = alloc(in_k);  vb = alloc(in_v)                      // tile L1 槽
    dma_copy(kb, k_dram[j*KV_TILE*d], KV_TILE*d);  dma_copy(vb, v_dram[j*KV_TILE*dv], KV_TILE*dv)   // local_dram→L1
    enqueue(in_k, kb);  enqueue(in_v, vb)                    // 入队 ⇒ 本块就绪,下块可同时往另一 buffer 搬
compute(j):                                                  // —— S1 消费者(Cube+Vector),与下一轮 copy_in 并发
    kb = dequeue(in_k);  vb = dequeue(in_v)
    mma(s_ub, Q, kb);  mul(s_ub, s_ub, scale)
    online_softmax_flash(s_ub, sum_ub[cur], max_ub[cur], s_ub, exp_ub[cur], /*prev m/l*/...)   // 在线 m/l
    rescale_acc_by_exp(acc_ub, exp_ub[cur]);  mma(acc_ub, s_ub, vb, acc=true)
    free(in_k, kb);  free(in_v, vb)                          // 释放 ⇒ buffer 回收给后续块
```

```python
# pypto:pl.pipeline(stage=2) 即此双缓冲 —— 把循环体的 KV 载入标 S0、算标 S1,编译器分配 2 份 KV buffer 自动 skew
for blk in pl.pipeline(pl.cdiv(SK, KV_TILE), stage=2):   # stage=2 ⇒ load(blk+1) ∥ compute(blk),2 buffer ping-pong
    kb = pl.load(k[blk*KV_TILE:(blk+1)*KV_TILE, :])      # ← S0 阶段(DRAM→L1);pl.at(level=) 控驻留层
    vb = pl.load(v[blk*KV_TILE:(blk+1)*KV_TILE, :])
    s  = pl.mul(pl.matmul(q, kb, b_trans=True, out_dtype=pl.FP32), scale)   # ← S1 阶段:qk_pv + 在线合并(同前)
    # ... row_max / row_expand_sub / exp / row_sum / merge_online(o_state, ...)
```

**要点**:双缓冲不是手写"搬一半算一半",是 `BUFFER_NUM=2` / `stage=2` 这个**深度声明** + `enqueue/dequeue`(或 pipeline 的 stage 切分)这套**生产-消费纪律**——编译器/框架据此合成 ping-pong,让 MTE 搬第 j+1 块(S0)与 Cube/Vector 算第 j 块(S1)真并发。这正是 §6.4「第三层只剩核内 ping-pong、落成一个缓冲深度指令」的具体形态;**跨核那层(S2)不在这里、在第二层 ddf**(§2.4 的 `ddf.move.dram_to_l1`/无 `cc.*`)。

### 2.6 完备性小结(场景二)

Flash 落三层界面**零新原语**:`online_softmax` 满配态 monoid + `ddf.stream`(§2.4 容量行)+ 真实在线-softmax flash 向量核 / `qk_pv`;**容量轴纯态、只点亮 `update`、全程无 `cc.*`**。

---

## 3. 场景三 · Ring / merge 树:输入过大 ⇒ 切 seqlen 轴(同一满配态)

> **场景三 = 输入(Q/K/V 或长 KV cache)过大 ⇒ 沿 S 切到多核 + 跨核合并 per-core Flash 状态**,有**两种 topology**(基准 §6.4 "merge 树(decode)↔ ring(prefill)"):
> - **merge 树(decode)**:query 复制、仅 KV cache `shard<S>`,小状态 `(m,l,acc)` 上 notify 树合并(`cc.reduce @online_softmax`)= **§2 decode 长 KV 的"段合并 ①"**(§9);
> - **ring(prefill)**:Q&KV 双 `shard<S>`,KV 块沿核环流(本节细化)。
> 两者**外层是分布、内层每核仍跑 Flash(容量)**——所以场景三**不是"纯分布"**,而是 **分布外层 + 容量内核**(P1)。下面以 ring(prefill)为主线,decode-树是其同构姊妹(只换 topology、内核同为 Flash)。

### 3.0 容量临界:`S`(平方)先爆触发核内 streaming,`KV`(线性)后爆才触发跨核

中间分数 `S=[M,Sk]` 是 `O(seq²)`、KV 是 `O(seq·d)`——seq 一长,`S` 先撑爆、`KV` 后撑爆,中间留出一段"只 streaming、不 shard"的 regime。三种 attention regime 据此分野:

| 场景 | seqlen / KV | `S` 爆?(平方) | `KV` 爆?(线性) | KV 怎么处理 | 跨核 merge? |
|---|---|---|---|---|---|
| **短 prefill** | seq=1K | 爆 → 核内 streaming | 不爆 | 复制到每核 | **不要**(切 Q 纯并行) |
| **长 prefill** | seq=16K~1M | 爆 → streaming | 爆 | `shard<S>` + 环流(ring) | **不要**(ring 只 `update`) |
| **decode** | KV=128K~1M | 不平方爆(`M` 固定 → 线性于 `Sk`;MLA `S=[128,Sk]`) | 爆(历史累积) | `shard<S>` | **要**(Q 复制,partial `merge`) |

落点:**`S` 爆只触发单核 `update` 流式(= §2 Flash,零 `cc.*`);只有 `KV` 撑爆单核才 `shard<S>` 上跨核——且跨核再分两路:decode 的 per-core `partial` 上 `merge` 树(§3.4),prefill 的 KV 沿环只 `update`(ring 无 `merge`)。短 prefill 两者都不爆,KV 复制、切 Q 纯并行,退回 embarrassingly parallel、零跨核。** 所以"输入过大"这条触发线实质是 **`KV`(线性项)撑爆单核**,本节(场景三)正是它之后的处置;`S` 撑爆是上一节(场景二)的核内事,二者临界不同——这也呼应 `update`/`merge` 的分工(`update` 容量轴、`merge` 分布轴,见主文档 §3.3.4)。

### 3.1 业务场景:prefill,Q/K/V 整条大激活

prefill 一次处理整条 prompt:Q、K、V 都是 `[S,d]` 大张量,**Q 也大到没法复制**。痛点从中间值上移到**输入激活本身**:整条 KV 装不下单核 ⇒ 沿 **seqlen 轴 S** shard 到多核。KV 段成分布对象,每个 Q 段要见每个 KV 段 ⇒ 跨核归约。

### 3.2 溢出推导:切 seqlen 轴 + 为何环非 all-to-all + 嵌套

四条路里 **ring 最优**(主文档 §6.4):all-gather KV 不可行;merge 树有广播热点;**all-to-all(Ulysses)对 MLA 死路**(`num_kv_heads=1`,无 head 可切);**ring 纯最近邻、贴 mesh、comm 藏 compute 下**。**嵌套(完备性脊)**:每核每轮"对到达 KV 段做 online-softmax update"——**这一步就是 Flash**。所以 **Ring = 外层沿 S 跨核分片(分布轴)+ 内层每核每轮跑 Flash(容量轴)**;`Flash ⊂ Ring`(P=1 退化)。**长上下文 prefill = 中间值与输入同时溢出 = Ring 内嵌 Flash**。

### 3.3 第一层 · WSE 用户 DSL(裸 ring 参考 + 一个注解对翻成 Ring)

```python
# ---------- (a) 裸 numpy 参考:ring(沿核环流,每轮 = 一次共享 attn_step;内层每轮就是 flash)----------
def ring_ref(Q,K,V,P,causal=False):
    Sq,d = Q.shape; dv = V.shape[1]; scale = 1.0/np.sqrt(d)
    qr = np.array_split(np.arange(Sq),P); kr = np.array_split(np.arange(K.shape[0]),P); O = np.zeros((Sq,dv))
    for c in range(P):
        qi = qr[c]; st = os_init(len(qi),dv)
        for r in range(P):
            ki = kr[(c-r)%P]
            st = attn_step(st, Q[qi], qi, K[ki], V[ki], ki, scale, causal)   # ← 每轮 = 一次 Flash 步(嵌套;与 Flash 字面同一 attn_step)
        O[qi] = os_finalize(st)
    return O

# ---------- (b) WSE DSL · Ring:与 Flash【唯一差异】= Q repl→shard<S> + movement stream→ring(attn_step 一字不改)----------
def ring_attention(Q, K, V, P, causal=False):
    q = wse.tensor(Q, wse.shard("S"))                   # ★ Q 也 shard<S>(prefill 大,不能复制)
    k = wse.tensor(K, wse.shard("S"), storage="ldram"); v = wse.tensor(V, wse.shard("S"), storage="ldram")
    scale = 1.0/np.sqrt(Q.shape[1]); O = np.zeros((Q.shape[0], V.shape[1]))
    for c, q_loc, qi in wse.shards(q, axis="S", P=P):                     # 每核一段 Q(shard<S>)
        st = OnlineSoftmax.init(len(qi), V.shape[1])
        for kt, vt, ki in wse.ring(k, v, axis="S", origin=c, rounds=P):   # ← movement:KV 环流(= ddf.ring);【唯一与 Flash 不同的一行】
            st = attn_step(st, q_loc.data, qi, kt.data, vt.data, ki, scale, causal)   # ★ 与 Flash【字面同一】attn_step
        O[qi] = OnlineSoftmax.finalize(st)
    return O

# ---------- (c) decode KV-shard merge 树:attend 的 schedule∈{stream,ring} 写不出的第三种 movement(= §9.4 段合并①)----------
def flash_state(Q, K, V, kv_tile, causal=False):       # = flash_attention 但返回 per-core state(不 finalize)→ 喂跨核 merge
    scale = 1.0/np.sqrt(Q.shape[1]); st = OnlineSoftmax.init(Q.shape[0], V.shape[1])
    for kt, vt, ki in wse.stream(wse.tensor(K), wse.tensor(V), axis="S", tile=kv_tile):
        st = attn_step(st, Q, np.arange(Q.shape[0]), kt.data, vt.data, ki, scale, causal)
    return st
def reduce_tree(states, merge):                        # 两两 merge 上树(= cc.reduce 的算术零件;notify 树是框架,§7)
    while len(states) > 1:
        nxt = [merge(states[i], states[i+1]) for i in range(0, len(states)-1, 2)]
        if len(states) % 2: nxt.append(states[-1])
        states = nxt
    return states[0]
def decode_sharded(Q, kv_shards, kv_tile):             # ★ 每核先 Flash 出 per-core (m,l,acc),再 cc.reduce@online_softmax 上 merge 树
    states = [flash_state(Q, ks, vs, kv_tile) for ks, vs in kv_shards]    # 各核局部状态(KV 沿 S 跨核;decode query 复制)
    return OnlineSoftmax.finalize(reduce_tree(states, OnlineSoftmax.merge))   # tree_merge:同一 monoid 的 merge,换第三种 movement
def causal_work_per_core(P, contiguous=True):           # causal 负载:三角 vs zig-zag 拉平(Striped 2311.09431)
    if contiguous: return [c+1 for c in range(P)]
    return [(c+1)+(P-c) for c in range(P)]
```

**与 Flash 全部 DSL 差异 = 一个 movement + 一个 placement**(= FFN A/B 单 `@shard` 翻转的注意力版):Q `replicate()→shard("S")` + movement `wse.stream→wse.ring`;**`attn_step`(score+mask+`update`)字面共享、注册的 reduction_state 一字不改**。

### 3.4 第二层 · `ddf.ring` 拓扑 + verifier 补丁

本节 = `ring_attention`(`wse.ring` movement)的 lowering(对照表见 §2.4;与 `wse.stream` 只差 movement 拓扑一行)。`ddf.ring` body 全用既有原语(`write_notify`+`on_arrive`+`reduce.update`),组织成**环 + 双缓冲 + 有限轮**:

```mlir
ddf.kernel.persistent @ring_attention(%Q/%K/%V:shard<0:S>) -> (shard<0:S>@l1) {   // ★ Q 也 shard<S>
  %st0 = ddf.reduce.init @online_softmax                 // 同 Flash 的 state
  %st  = ddf.ring axis=core, rounds=%P, slots=2, carry=%st0, init_payload=%kvA {
  ^round(%r, %kv_cur, %s):
      ddf.move.write_notify %kv_cur -> next_neighbor, %slot[(%r+1)mod 2], incr %nbr_ctr  // ① send-as-produced
      %s1 = ddf.reduce.update @online_softmax, %s, (%Q_local,%kv_cur), %scale            // ② flash update(= §2.4 同一 op!)
      ddf.wait %my_ctr, 1;  %kv_next = ddf.slot_read %slot[(%r+1)mod 2]                  // ③ 取下一段(与①②重叠)
      ddf.yield (%kv_next, %s1)
  }
  %O = ddf.reduce.finalize @online_softmax, %st
}
// ★ 与 Flash 的 ddf 差异:把 §2.4 同一个 reduce.update 用 ddf.ring(环+双缓冲+有限轮)包起来。新增就这一件拓扑。
```

**verifier 补丁(可执行检查器)**:规则 8 要无环;ring 折叠图就是环(核 0→1→…→0)、原样误拒。补丁:检测 `ddf.ring` 改查**按轮展开图** + 三结构条件:

```python
def find_cycle(adj):
    WHITE,GRAY,BLACK = 0,1,2; color = {n:WHITE for n in adj}; path = []
    def dfs(u):
        color[u]=GRAY; path.append(u)
        for v in adj[u]:
            if color[v]==GRAY: return path[path.index(v):]+[v]
            if color[v]==WHITE:
                r = dfs(v)
                if r: return r
        color[u]=BLACK; path.pop(); return None
    for n in list(adj):
        if color[n]==WHITE:
            r = dfs(n)
            if r: return r
    return None
def folded_ring_graph(P): return {c:[(c+1)%P] for c in range(P)}          # 规则8 原样:含环
def unrolled_ring_graph(P, same_round_kv=False):                          # 按轮展开:(核,轮)
    adj = {(c,r):[] for c in range(P) for r in range(P)}
    for c in range(P):
        for r in range(P):
            if r+1<P: adj[(c,r)].append((c,r+1))                          # state carry(前向)
            if same_round_kv: adj[(c,r)].append(((c+1)%P,r))              # 误规约:同轮跨核 ⇒ 真环
            elif r+1<P: adj[(c,r)].append(((c+1)%P,r+1))                  # 正确:跨轮 ⇒ 前向
    return adj
def verify_ring(P, slots, rounds_finite, nearest_neighbor, same_round_kv=False):
    reasons = []
    if slots<2: reasons.append("slots<2")
    if not rounds_finite: reasons.append("rounds_inf")
    if not nearest_neighbor: reasons.append("not_nn")
    folded = find_cycle(folded_ring_graph(P))
    unrolled = find_cycle(unrolled_ring_graph(P, same_round_kv)) if rounds_finite else "N/A"
    return dict(deadlock_free=(not reasons) and (unrolled is None), folded_cycle=folded, unrolled_cycle=unrolled, reasons=reasons)
```

**补丁本质**:不弃"无环"铁律,只把判定对象**从折叠图换成按轮展开图** + 双缓冲/有限/最近邻三条件(= systolic/Cannon 死锁自由)。正确 ring 的环是跨轮、展开即消失;同轮成环的误规约仍被抓住。

> **范围(P2,诚实标注)**:本检查器是 **topology + 结构 sanity check**——除查环外**已检** `slots≥2`(双缓冲)、`rounds_finite`、`nearest_neighbor` 三条件(故"只查环"不确);但**未含**完整 ddf verifier 的资源检查:`wait(counter,N)` 恰 N 个 producer 配平、slot 不覆盖未消费数据、每 KV 段恰 P 轮 coverage、receive queue 深度、zig-zag 置换后每轮消息数配平。这些应由基准 §3.3.8 规则 6/7 在 ddf 层守门、另立 `verify_ring_ddf`——本文件只给 ring 死锁自由的**拓扑论证内核**。

### 3.5 第三层 · tile IR(per-core 在线核 + 双缓冲环编排)

**第三层 tile IR lowering 对照**(per-core 在线核两 movement **同一份** = `Flash ⊂ Ring` 在硅上):

| 第三层角色 | Flash(`wse.stream`) | Ring(`wse.ring`) |
|---|---|---|
| **per-core 在线核** | pypto `qk_pv` / 在线-softmax flash 向量核 + 块 GEMM tile | **同左,一字不改** |
| **外层循环** | Sk 流式 `pl.pipeline(cdiv(Sk,KV_TILE))` / `for loop<sInnerLoops` | 核环 `pl.pipeline(P)` / `for r<P`+`DdfRingSend/Wait` |
| **双缓冲源** | KV 块 DRAM→L1 ping-pong | KV 段环槽(写槽 `nxt`≠算槽 `cur`) |
| **数据移动** | 无跨核(**S0**) | 邻居环 `write_notify`/`DdfRingSend`(**S2**) |

per-core 就是 §2.5 的 Flash 在线核**原样复用**,外层套双缓冲环(`DdfRingSend/Wait`,写槽≠算槽 ⇒ 三流水重叠)。pypto 面仿 `prefill_attention_hca.py` 的 `pl.pipeline(stage=2)`。

**两级双缓冲摊开**(外层环槽 + 内层 §2.5 的 KV 队列;外层 = §2.4 `ddf.ring slots=2` 在单核的落地):

```cpp
// 外层:ring 段双槽(写槽≠算槽)—— 第二个深度-2 缓冲,包住内层 §2.5 的 KV 双缓冲
tile kvSlot[2];                                           // 本核当前段 + 邻居即将送来的下一段
for (uint32_t r = 0; r < P; ++r) {
    uint32_t cur = r & 1, nxt = (r + 1) & 1;
    DdfRingSend(kvSlot[cur], next_neighbor, /*slot=*/nxt, /*incr*/ nbr_ctr);  // ★ S2:产出即发,写邻居 nxt 槽
    FlashUpdateInner(st, Q_local, kvSlot[cur]);            // ★ S0+S1:对 cur 段跑 §2.5 内层 Flash(内部仍 dbuf<depth=2> KV)
    DdfRingWait(my_ctr, 1);                                // 等邻居把本核 nxt 槽写满(异步完成计数,非顺序栅栏)
}   // 写 nxt(S2)∥ 算 cur(S0/S1 内层 Flash)⇒ 三流水重叠;P 轮后 finalize = acc / l
```

注:`DdfRingSend/Wait` 是第二层 ddf 的 runtime ABI hook(P2 边界,下方),此处只为显形**外层环槽 = 第二个 depth-2 缓冲**;真正的跨核环流语义在第二层 `ddf.ring`(§3.4),第三层本体仍是 `FlashUpdateInner` 这个单核在线核。**所以 Ring 的并发是两级 ping-pong 嵌套:外层 S2 环槽(分布)× 内层 S0/S1 KV 队列(容量)——恰是 §6.4 四场景表里 Ring「全三流」的硅上写法。**

> **层级边界(P2)**:第三层 tile IR 本体 = **单核 compute tile**(`FlashUpdate`/`block_mmad`/SwiGLU);`DdfRingSend/Wait`、`DdfNotifyReady` **不是 tile-IR 指令,而是第二层 ddf lowering 的 runtime ABI hook**(persistent megakernel 调它们做跨核搬运;FFN-B 的 gather 与 Ring 同走 `DdfRingSend`,§1.5)。它们出现在第三层只因 WSE 把整层融成一个 persistent kernel、orchestration 与 compute 物理同核;**跨核逻辑仍只活在第二层**,基准 §3.4 的"第三层永远单核"不破。

### 3.6 完备性小结(场景三)

Ring 落三层界面只新增**两件、皆既有组合**:`ddf.ring` 拓扑(body=既有 write_notify+on_arrive+update)+ verifier 补丁(判定对象换按轮展开图)。**分布轴纯态;per-core 在线核与 Flash 同一份**。

---

## 4. 场景四 · RMSNorm:装得下 ⇒ 零 movement(退化到只 map + reduction)

> **第四个示例,与 FFN/Flash/Ring 并列、落在谱系退化端**:前三场景是"某类操作数撑爆 L1 ⇒ 切轴";RMSNorm 是**装得下 ⇒ 不切 ⇒ 零 movement**。它证两件事:① 准入判据 §0.5 的**第二条腿(抽象可扩展)独立于第一条(硬件合法性)**——RMSNorm 装得下却仍不该作动词;② **placement 正交**——同一个 reduction monoid,replicate 放置就是核内 `update`、shard 放置才是跨核 `merge`。

### 4.1 RMSNorm 也是组合,零新 primitive(helion 同款 inline)

`RMSNorm(x) = x / sqrt(mean(x²)+eps) · g`:`x²`、`·g`、rescale 是 **map**;`mean(x²)=Σx²` 是 **reduction**。最强形式复用 §1 FFN 那个**已注册的 `sum`**,一个新原语都不加——

```python
def rmsnorm(x, g, eps):                              # 用户函数、组合;无 wse.rmsnorm 动词(正如无 wse.ffn)
    ss  = wse.reduce_over(wse.mul(x, x), reduce="sum", over="H")   # square-map → reduction_state("sum")(§1 同一 monoid)
    inv = wse.rsqrt(wse.scale(ss, 1.0/H), eps)       # finalize 标量:map
    return wse.mul(wse.scale(x, inv), g)             # finalize-map:逐元素 rescale × gain
```

`square`/`rescale×gain` 是 map、`sum` 是现成 reduction_state——**零新原语,和 FFN 一样**;`finalize` 需回看原始 `x` 逐元素 rescale ⇒ **两遍流式**,编译器自动识别(设计文档 §3.3.4)。**helion 实证**(`tests/helion/static/test_rmsnorm.py`,inline、`codegen` 出 `pl.row_sum`/`pl.rsqrt`/`pl.row_expand_mul`、**无 rmsnorm builtin**):

```python
@helion.kernel(backend="pto", static_shapes=True)
def rmsnorm(x):
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        inv = torch.rsqrt(torch.mean(row * row, -1, keepdim=True) + 1e-5)   # square-map + mean-reduction + rsqrt-map,全 inline
        out[tile_m, :] = row * inv
    return out
```

### 4.2 placement 正交:同一 monoid,replicate=核内 update / shard=跨核 merge

RMSNorm 揭示一件 §0.2 早讲、易漏的事:**reduction_state 这个 monoid 对 placement 无知**。归约跨不跨核,完全由**归约轴的放置**决定:

| 归约轴 placement | 产 partial? | 触发哪个 operation | 部署轴 | 例子 |
|---|---|---|---|---|
| **`shard`(切到多核)** | 是 | `merge`(跨核,S2) | 分布 reduction | attention KV `shard<S>`、FFN split-k |
| **`replicate` / 装得下** | 否 | 只 `update`(核内) | 容量 streaming | **RMSNorm 的 H** |

`x` 一旦 `replicate()`,H 轴每核整份 ⇒ 每核本地算完 `Σx²` ⇒ **没有 partial、`merge` 永不触发、零 S2**。**同一 `sum` monoid,换 placement 就从"跨核 merge"退化成"核内 update"**——这正是 §0.2 两个开关**独立**:`merge` 由 placement 开(shard 才开)、`update` 由容量开(装不下才多块流式)。RMSNorm H(7168)装得下单核 ⇒ 连多块流式 `update` 都省,四个 operation 只点亮:`init → update(×1, 单块=整轴) → ❌merge(不触发) → finalize`(**零 movement**)。

### 4.3 四个 operation 优雅降级 + 准入判据的第二条腿

| 算子 | map | reduction_state | movement | placement | 用几件 |
|---|---|---|---|---|---|
| **attention** | score-map | `online_softmax` | stream/ring/tree | shard/repl | **四件全用** |
| **FFN** | matmul-map | `sum` | cc.reduce/gather | shard | **四件全用** |
| **RMSNorm** | square/rescale-map | `sum` | **—(无)** | `replicate` | **只 map+reduction+replicate** |

同一套词汇**用得着几件用几件**——这说明第一层该提供**可降解的组合词汇**,而非各自为政的动词。**replicate 不免费**(每核冗余算 `Σx²`),但花的是**空闲 S1**(藏 S0 影子下)、换掉会爬关键路径的 **S2 跨核 reduce**(§0.2 replicate-and-recompute,decode 稳赚);**能不能 replicate 由容量卡死**(H 装得下 ⇒ 可选核内;KV 可达 1M ⇒ 被迫 shard 跨核 merge)。**同一 reduction_state;容量决定 placement;placement 决定核内还是跨核**——`wse.rmsnorm` 黑盒会把这个本该编译器按容量 derive 的正交决定**吞进去**,所以即便装得下、full-axis 合法,仍不该作动词(§0.5 第二条腿)。

---

## 5. prefill 大激活区:屋脊线翻面 + batch 与 seq 分叉

> 一期(§0.1 "典型 regime")钉死 decode、batch=1、小激活;本节是它的**反面**。激活一大,decode 那套(钉 S0、把 S1/S2 藏进它影子、激活全程驻 L1)整个翻面。**两条把激活变大的路——batch 大、seq 长——在线性层里同构,在注意力里分叉**;长 seq 处的 ring 机制已在 **§3 详尽推导**(切 seqlen、KV 环流、`ddf.ring`+verifier 补丁),**本节不重复**,只补 §3 之外的整体图景:屋脊线为何翻、batch/seq 在哪分叉、落到 V4、对照 Groq/Cerebras、旧三层界面适配。**结论先行**:不需发明新抽象——§2 的 `map+reduction_state` + §0.4 的三档 movement 已够,缺的只是把"环拓扑 + 因果均衡 + S2 屋脊线"显式化。

### 5.1 屋脊线翻面:reuse=M ⇒ bound 从 S0 转到 S1/S2

decode 的根是 **reuse=1**(每权重字节每 token 只用一次)⇒ bound 在 **S0**(DRAM→L1 带宽)。大激活把 **M(= batch×seq 的 token 行数)**从 1 抬到几百几千,**每权重字节被复用 M 次** ⇒ 算术强度从 O(1) 升到 O(M)(Roofline 越过 ridge point,memory-bound→compute-bound)⇒ **S0 被摊薄、bound 转到 S1(算力)或 S2(NoC)**。这正翻转了 §0.1 / §8(裁决表)里所有"屋脊线=S0"的 decode 默认行:

| | decode(一期,§0.1) | prefill 大激活区(本节) |
|---|---|---|
| M = token 行 | 1 | batch×seq(几百~几千) |
| 算子形态 | GEMV,reuse=1 | GEMM,reuse=M |
| 算术强度 | O(1) | O(M) |
| **bound** | **S0**(DRAM→L1) | **S1 算力 / S2 NoC** |
| "激活驻 L1"铁律 | 成立(单 token 极小) | **破**——须 tile 激活;**只剩恒定大小 reduction state 驻 L1** |
| 屋脊线 | `Σbytes/BW_dram` | `max(S1,S2)`(S0 被复用摊薄,呼应 §3 表里 ring 行的 `max(S1,S2)`) |

**铁律唯一留存的部分**:online-softmax 的 state `(m,l,acc)` 恒定大小、L1 驻留(§2 满配态)——这是大激活下"还能不 materialize S×S"的根,也是 §3 ring 内核能成立的前提。

### 5.2 线性层(FFN / QKV / 输出投影):batch 与 seq 完全同构

对 FFN/投影,激活 `[M,hidden]` 的 M 是 batch、seq、还是 batch×seq **无区别**——每个 token 行独立穿过权重。把 §1 decode 的 GEMV 还原成它本就该是的 **GEMM**:

- **沿 M tile 进 L1**:外层流权重 tile(S0),内层让常驻 M-block 穿过累加(§1 的 `block_mmad` L1/L0 blocking 本就这么做,M=1 才退化 GEMV)。权重每字节复用 M_block 次 ⇒ S0 per-token 降 M×;M>1 喂满 systolic array(消掉 decode GEMV 的空间浪费)。
- **放置结构不变**:保留 §1 的 TP 权重 shard + 末端 `cc.reduce`(`@sum` 退化态);**M 是纯并行轴、不产生新的跨核 partial**,reduce 对象从 `[1,N]` 变 `[M_block,N]`、树照旧。
- **跨核形态 = compute-shift(Cannon)**:共享操作数沿核环最近邻循环移位、不复制、partial 原地累加(`√P×√P` mesh 上 skew + `2√P−2` 次移位,纯最近邻、比广播/SUMMA 低 O(log P) 延迟,贴 2D mesh)。这正是 **FFN-B 的"绕环搬大中间量"(§1 split-n / `cc.allgather` ring-forward)在大激活下的主场**——reuse 摊得起环移延迟。

所以线性层这半:**batch 大与 seq 长用同一套——M-tile GEMM + compute-shift 环,保 TP + `cc.reduce`,零新原语**(完全落进 §1 的 `@sum` 退化态)。差别只在注意力。

### 5.3 注意力分叉:batch 大走 batch-并行(无 ring)/ seq 长走 ring(§3)

激活变大的两条路在注意力里**分叉**——这是本节相对 §3 的关键补充(§3 只讲长 seq 一支):

| 分支 | 触发 | KV 处理 | 跨核归约 | 落哪节 |
|---|---|---|---|---|
| **batch 大、短 seq** | B 条独立序列 | 每核整份(短 seq KV 装得下) | **无 ring**——各核独立 Flash | **§2(per-core Flash)× B 份** |
| **单条 seq 长** | Q&KV 双 `[S,d]` 大 | `shard<S>` + KV 环流 | **ring**(纯最近邻) | **§3(Ring 全机制)** |

- **batch 大支(本节新增)**:B 条序列互相独立,注意力按 batch 切到核/核组,每核独立做自己几条序列的 online-softmax,**归约结构与 decode 一模一样**(只是 B 份)、无跨序列交互 ⇒ **不需要 ring**。真正痛点是**容量**:KV `[B,S,...]`,B 一大装不下(§3.0 容量临界的"短 prefill"行:`S` 爆触发核内 streaming、`KV` 不爆 ⇒ 复制、切 Q 纯并行)。**负载均衡**:B 不整除 256 核、或各序列 prompt 长度不齐时,**按 token 总数而非序列数摊核**(类 continuous batching),否则长序列拖尾、违反 §0.1 不让核闲。
- **长 seq 支**:四条路里 ring 最优、为何非 all-to-all(MLA `num_kv_heads=1` 把 Ulysses 判死)、KV 沿核环 online-softmax 增量 update、zig-zag 因果均衡、`ddf.ring`+verifier 补丁——**全在 §3.2–§3.6,本节不重复**。一句话定性:**§3 的 ring = §2 online-softmax monoid(满配态)沿 §0.4 的 `wse.ring` 环循环**,即 `Flash ⊂ Ring`(P=1 退化)。

### 5.4 落到 DeepSeek V4:稀疏 + MLA 把 dense ring 大半消解,真痛点在容量 / S2

V4 长 seq **不是教科书 dense attention**(据本仓 `deepseekV4-inference/`,逐算子归位见 §9):

- **MLA + 稀疏**:MLA 把每 token KV 投成单 512-d latent(`wkv`,1 共享 KV 头);Compressor 再把 ratio 个 latent 门控池化成 1 压缩块(降条目数、非维度)。每层只 attend **top-1152**(window 128 + 压缩/选中 1024)。`sparse_attn` 已是 FlashAttention 式 online-softmax + 只 gather 选中行 + sink ⇒ **注意力计算不随 S² 爆**,长 S 下每 query 仍只算 ~1152 个 key ⇒ **dense ring 的"每 Q 见全 KV"大半消解**。
- **确有 prefill 路径,但无 chunked prefill、无任何 seq/context parallel**:`forward` 按 `start_pos==0` 分支、`generate.py` 一次性灌整 prompt、MP=8 纯 TP(只切 head/expert/vocab),**全序列在每 rank 整算** ⇒ ring 是 **WSE 借 local DRAM 在片上自做 prefill 的方案、不在 V4 reference 里**(同 §9.2 场景三的诚实标注)。

所以 V4 长 seq 真痛点**不在 ring 本身(§3 已解),而在**:① **容量 / S0**(压缩 KV / indexer cache 随 S 线性涨,ratio=4 一层可达 `[262272,512]≈268MB`,沿 S/压缩块 shard 到各核 local DRAM);② **S2 升为一等约束**(prefill 下 S2 藏不进 S0,naive SPMD 阻塞 reduce 吃 ~49% NoC ⇒ 必须 §3 的 ring 重叠 + dimension-ordered tile-to-core);③ **ring 真正服务面** = prefill 阶段**构建压缩表征**(Compressor 对全 S 池化、indexer 对全压缩 cache 打分)这些"必须扫全 S"的步骤,选中后的 1152 是 sparse-gather 后的小密集块。

### 5.5 对照 Groq / Cerebras + 收敛裁决:有 local DRAM ⇒ 该自做 prefill

两家无 local DRAM ⇒ 无 S0、永远 fabric/SRAM-bound,且都用同一招:**把"all-gather 大激活"换成"小激活流过静止的算力"**(Groq 静态 streaming、Cerebras 空间 dataflow)。

- **Groq**:MXM systolic、数据 E-W 流/指令 N-S 流、无 cache ⇒ 片内本就是 compute-shift。prefill compute-bound,但纯 SRAM 装不下 ⇒ Llama-70B 要 ~576 片,权重/激活/KV 全在 SRAM、被聚合 SRAM 逼着 scale-out(软件调度 Dragonfly = rack 尺度 compute-shift);即便如此 prefill 仍有实测代价(64k prefill ≈ 一分多钟)。
- **Cerebras**:wafer = 数据触发空间 dataflow,**带宽富、FLOPs 贫**(dense FP16 仅 ~15.6 PFLOPS;125 PFLOPS 是 8:1 稀疏营销数)⇒ **天生是 decode 引擎**;off-wafer ~150GB/s 太窄("Island Problem")⇒ 对长上下文 prefill 正在**解耦**:AWS 集成里 **prefill 跑 Trainium、把 KV 交给 CS-3 做 decode** ⇒ 等于承认 prefill 是 wafer 的弱项。

**裁决——prefill 让 WSE 收敛向"治 fabric",但只收敛一半**:decode bound 在 S0;**prefill 下 reuse=M、S0 被摊薄 ⇒ bound 迁向片上算力 + S2,方向上收敛到两家"治 fabric"命题**。但三条结构差异是 WSE 优势:① **local DRAM 是容量泄压阀**(不被逼进 Groq 片数爆炸或 Cerebras 44GB 挤压,长上下文 KV / 全权重落 DRAM);② **fabric 是动态相干 NoC**(换灵活,代价是两家用静态消掉的运行期 sync/all-reduce,WSE 靠 §3 的 ring/striped + mesh-aware tree 把这笔 S2 重新藏好);③ **regime-dependent**(掉回 decode 立刻弹回 S0;两家无 DRAM 轴、永远 fabric-bound)。**落点**:prefill 路径应**像 SRAM 机器那样设计**(最大化片上激活复用、把跨核 fabric 的带宽+归约调度当设计中心 = compute-shift/ring),local DRAM 退居 decode 相 + 长上下文 KV 的泄压阀。**且 Cerebras 卸 prefill 反向印证:有 local DRAM 的芯片更适合自做 prefill ⇒ WSE 不该学 Cerebras 卸 prefill,而应在片上用 ring 把它做掉、把 S2 当设计中心。**

### 5.6 旧三层界面支不支持 prefill?——核心抽象原样成立,只两处真改

把 §0.4 / §1–§3 的三层界面逐层对 prefill 体检:**`map+reduction_state`、三层分工、KPN 原样成立**,增量集中在**两处真改 + 两处小扩展**:

| 层 / 机制 | prefill 支持度 | 增量 |
|---|---|---|
| **第三层 tile IR** | **天然支持、甚至更适配** | 核内 tile GEMM 本就是 M>1(decode M=1 才退化);`sparse_attn` 已在(§9)。**无改动** |
| **第一层 DSL** | 基本支持 | 激活多一根 M(batch/seq)轴;placement 代数(DTensor)本就能切任意轴，只需把 **M 轴 shard 列成一等放置**;online-softmax monoid 已注册。**小扩展** |
| **第二层 ddf IR** | 大体支持,缺一种拓扑 | `stream`/完成计数/`on_arrive`/send-as-produced 全 carry over;**唯缺最近邻"环"** ⇒ **真改①:`ddf.ring`**(§3.4，但只是组合既有 `write_notify`+`on_arrive`+`update`,非新机制) |
| **Verifier** | **被 ring 触发、要打补丁** | 规则 8 要无环、ring 折叠图就是环 ⇒ **真改②**:判定对象换**按轮展开图** + 双缓冲/有限/最近邻三条件(§3.4，= systolic/Cannon 死锁自由) |
| **cost model / 屋脊线** | 公式 carry over | `max(S0,S1,S2)` 结构不变;reuse=M 让 S0 摊薄、bound 自然滑到 S1/S2。"钉 S0""激活驻 L1"是 decode 建议、非结构约束 ⇒ **只换主导项**(§5.1) |

**一句话**:界面的**抽象层**(`map+reduction_state`、KPN、三层)对 prefill **零改动**;**实现层**只补 §3.4 的 `ddf.ring`(+ verifier 给有界环放行)、DSL 的 M 轴放置、cost-model 换主导项。而 ring 本身 = online-softmax monoid(§2)沿 compute-shift 环(§0.4 `wse.ring`)——两半都已是一等公民,所以"支持 prefill"本质是**把已有两半接起来 + 给环写一条死锁证明**,不是重做界面。

---

## 6. 三视角整合

### 6.1 三场景 = 同一 `map + reduction_state`,逐 operation 对照

| operation | **FFN(`sum` 退化态)** | **Flash/Ring(`online_softmax` 满配态)** | **RMSNorm(`sum` 退化 + `replicate`,§4)** |
|---|---|---|---|
| `init` | `zeros`(单位元) | `(m=-inf, l=0, acc=0)` | `zeros`(单位元) |
| `update` | `state += tile`(核内 k 累加) | 打分 + running-max rescale 吃一块 | `state += x²`(核内,单块=整轴) |
| `merge` | `a + b`(跨核两两加) | running-max rescale 合两段 | **不触发**(`replicate` ⇒ 无 partial) |
| `finalize` | **无** | `acc / l` | `rsqrt`·rescale·gain(除 std) |
| map | `matmul` tile(切 n=纯 map、切 k=出 partial) | 打分 `Q·Kᵀ·scale`(折进 update) | `x²` / `·g` / rescale |
| 切什么 | 权重 k/n | Flash:中间值 reduction 轴;Ring:输入 seqlen 轴 | **不切**(H 装得下) |
| 部署轴 | 分布 reduction(+inter 流式) | Flash:容量 streaming;Ring:分布 reduction | **核内 `update`**(`replicate`) |

**一句话**:三场景是同一 online reduction monoid 在「退化↔满配 × 容量↔分布」两根维度上的取值;`map` 都是"本地产出(可能 partial)",`reduction_state` 都是"消解"。

### 6.2 嵌套与同构(三场景互相是对方的变体)

- **`Flash ⊂ Ring`**:P=1 时 Ring 退化为 Flash(§6.3 实测 `max|Δ|=0`);Ring 每核每轮内层就是 Flash。
- **FFN 分布 reduction ≅ attention 跨核 online-merge**:FFN 的 `split-k→partial<hidden>→cc.reduce(@sum)` 与 Ring 的 `跨核 state merge(@online_softmax)` 是**同一个"分布 reduction"机制**,只 merge 函数不同(sum vs online-softmax rescale)——同一 notify 树/环拓扑。
- **FFN-B 楼梯 = Ring 环(同一个 `ddf.ring`)**:FFN-B 的 `cc.allgather` 在 mesh 上 lower 成 ring-forward(§1.4),与 Ring(§3.4)**复用同一 `ddf.ring` 拓扑 + `write_notify`/`wait` 环**(每核每轮发一段∥收一段∥载∥算),只 monoid 不同——**B=`@sum` 就地累加 / Ring=`@online_softmax` rescale 合并**。同一分布 reduction、只换 merge,不是"相似",是字面同构。
- **退化↔满配连续**:`sum`(FFN)与 `online_softmax`(Flash/Ring)走相同 lowering、只 merge 不同(§2.2);把 FFN 的 `@sum` 换成 `@online_softmax`、`matmul`-map 换成 `score`-map+`attn_step`,FFN 的 ddf 结构就变成 attention 的——**界面是连续的,没有断层**。

### 6.3 统一自测(可直接运行,**已实测**)

```python
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    # ===== 场景一 FFN:权重过大 ⇒ 切权重(sum 退化态;A/B 只差 w2 一个注解)=====
    H, I = 64, 32
    x  = wse.tensor(rng.standard_normal(H).astype(np.float32))
    w1 = wse.tensor(rng.standard_normal((I,H)).astype(np.float32)*0.02, storage="ldram")
    w3 = wse.tensor(rng.standard_normal((I,H)).astype(np.float32)*0.02, storage="ldram")
    w2 = wse.tensor(rng.standard_normal((H,I)).astype(np.float32)*0.02, storage="ldram")
    got = expert_ffn(x, w1, w3, w2, route_w=0.7).data
    g = np.clip(x.data @ w1.data.T, None, CLAMP_HI); ref = ((g/(1.0+np.exp(-g)))*(x.data @ w3.data.T)*0.7) @ w2.data.T
    eA = np.max(np.abs(got-ref)); eAB = np.max(np.abs(got - expert_ffn_B(x,w1,w3,w2,route_w=0.7).data))
    print(f"[FFN ]  A vs 朴素ref {eA:.2e}  A vs B {eAB:.2e}  -> {'OK' if eA<1e-5 and eAB<1e-12 else 'FAIL'}")

    # ===== 场景二/三 Flash/Ring:中间值/输入过大(同一 online_softmax 满配态)=====
    S, d, dv = 48, 16, 16
    Q = rng.standard_normal((S,d)); K = rng.standard_normal((S,d)); V = rng.standard_normal((S,dv))
    eF  = max(np.max(np.abs(flash_attention(Q,K,V,t,causal=True)-dense_attn(Q,K,V,causal=True))) for t in (8,16,S))
    eR  = max(np.max(np.abs(ring_attention(Q,K,V,P,causal=True)-dense_attn(Q,K,V,causal=True))) for P in (2,4,6))
    eFr = np.max(np.abs(flash_attention(Q,K,V,16,causal=True)-flash_ref(Q,K,V,16,causal=True)))
    eRr = np.max(np.abs(ring_attention(Q,K,V,4,causal=True)-ring_ref(Q,K,V,4,causal=True)))
    print(f"[Flash] vs dense {eF:.2e}  DSL vs 裸参考 {eFr:.2e}  -> {'OK' if eF<1e-9 and eFr<1e-12 else 'FAIL'}")
    print(f"[Ring ] vs dense {eR:.2e}  DSL vs 裸参考 {eRr:.2e}  -> {'OK' if eR<1e-9 and eRr<1e-12 else 'FAIL'}")

    # ===== 整合:嵌套 + 同一 monoid 跨场景 + verifier =====
    eN = np.max(np.abs(flash_attention(Q,K,V,S,causal=True) - ring_attention(Q,K,V,1,causal=True)))
    print(f"[嵌套] Flash == Ring(P=1) {eN:.2e}  -> {'OK' if eN<1e-12 else 'FAIL'}")
    print(f"[整合] 注册 reduction_state = {list(wse._reg.keys())}  (sum 退化态=FFN;online_softmax 满配态=Flash/Ring)")
    wc, wz = causal_work_per_core(4, True), causal_work_per_core(4, False)
    print(f"[Ring] causal 负载 contiguous={wc}({max(wc)/min(wc):.1f}×) zig-zag={wz}({max(wz)/min(wz):.1f}×)")
    for name, kw in [("正确",dict(slots=2,rounds_finite=True,nearest_neighbor=True)),
                     ("坏③同轮KV",dict(slots=2,rounds_finite=True,nearest_neighbor=True,same_round_kv=True))]:
        v = verify_ring(4, **kw); print(f"[verifier {name}] deadlock_free={v['deadlock_free']} 展开环={v['unrolled_cycle']}")
```

运行预期(**已实测**):`[FFN] A vs 朴素ref 1.18e-10  A vs B 0.00e+00 OK`、`[Flash] vs dense 8.88e-16  DSL vs 裸参考 0 OK`、`[Ring] vs dense 1.11e-15  DSL vs 裸参考 0 OK`、`[嵌套] Flash==Ring(P=1) 0 OK`、`注册 = ['sum','online_softmax']`、`zig-zag [5,5,5,5] 1.0×`、verifier 正确放行 / 坏③拒(展开真环)。**一个 `wse` 后端、两个 reduction_state、三个算子,数值全对**——这就是"三场景同一套机制"的可执行证明。

### 6.4 并发 / overlap 通则(`local_dram` ∥ 计算 ∥ 核间通信)

§6.1–6.3 证"三场景**算得对**、同一套机制";本节证它们在硅上**以同一个并发模板跑**——`local_dram→L1 搬运`、`核内计算`、`核间通信`三件事重叠。**通则:把三流切到同一根轴的同一节拍、多缓冲错相位、异步 `notify` 驱动,使串行和 `T_load+T_compute+T_comm` 压成 `max(三者)+ 填充/排空`。** 沿用文档既有记号(§1.4/§2.4):

| 流 | 是什么 | 引擎 | 锚点 |
|---|---|---|---|
| **S0** | `local_dram → L1` tile 搬入(权重 / KV) | LDRAM-DMA(MTE) | line 185 / 303 双缓冲 |
| **S1** | 核内 compute(`matmul` / online `update`) | Cube / Vector | — |
| **S2** | 核间通信(`cc.reduce` / `allgather` / `ddf.ring`) | fabric router | line 213 / 398 |

三流**共用同一 tile 颗粒**(锁在同一轴上,buffer 才对得齐),用 `slots≥2` ping-pong(写槽≠算槽,line 396/460)解耦,用 `write_notify`/`on_arrive`(line 391)异步发射——**通信不 barrier 计算**:把一道 monolithic collective 的依赖 `comm(all)→compute(all)` 降成 `comm(i)→compute(i)` 的流水。

**颗粒两端夹**(非越细越好):**下界** = per-message 固定开销(路由 header、`notify`/`wait` 同步)+ fabric 要够 burst 才打满带宽;**上界** = L1 双缓冲容量 + 填充/排空(prologue/drain)代价。判据是**本地屋脊线**(设计文档 §1.4/§6.1 屋脊线的逐 tile 版):`per-tile comm ≲ per-tile compute` 才藏得住,否则露通信(comm-bound)。

**两种藏法(关键:细粒度只为前者,别当默认)**:collective 藏法分两种——(a) **藏在它自己的消费者下**(`comm(seg)→compute(seg)`)⇒ **必须细粒度切**(上面这套);(b) **藏在独立工作下**(bulk collective ∥ 无关的 S0 权重流)⇒ **bulk 反而更好、不切**(省每 tile 的 setup,且硬化 NoC collective 在此最值)。**用哪种 = 有没有余量的独立流**:**decode** 是 S0(权重)bound、S2 微小(gather≈6KB ≪ w2 加载≈86KB)⇒ 用 **(b)** bulk 藏 S0(§1.4 B decode 默认、设计文档 §3.3.7);**prefill** 屋脊线翻面、S2 上关键路径、S0 无余量 ⇒ 用 **(a)** 切片/ring 叠消费者(§5)。**所以"颗粒两端夹"只在 (a) 适用;(b) 不进这个权衡。**

**许可证 = `reduction_state` 的结合律(+交换律)。** 通信能任意打散、随到随合、不必凑齐顺序——根上是 `merge` 结合律给的:`on_arrive { reduce.merge }` 来一个合一个,`wait(counter,N)` 只数"到齐 N 个"、不关心到达**顺序**。没有结合律就得有序/凑齐 → 退回 barrier → 无法重叠;这把细粒度异步并发从调度技巧升成被 online reduction monoid 代数保证的语义(4 核 reduce 树走查见 §7.5)。

**两点收紧(同步设计文档 §3.3.7,别过度承诺)**:① **source-tag ≠ counter**:`on_arrive` 若要**按源配权重**(FFN-B 按到达 inter 段配 `w2`、§1.4),底层 notify 必须带 `(src_id, seg_id, epoch)` 标签——裸 counter 只数"几个"、给不出"谁",`epoch` 防 persistent 复用 slot 污染;ring-attention 的 fold 对源均匀(只 masking 看段),按源配的是 FFN-B 这类。② **bitwise 确定性分两档**:"不关心到达顺序"对**合并值(数学)**与**固定二叉树**(每节点 2 入、fp `+`/online-softmax 2-路 merge **可交换** ⇒ bitwise)成立;但**按源到达序的 P-ary fold**(FFN-B `acc += h_j·w2_j` 按到达累加)因 fp **不结合**、括号化随到达序变 ⇒ **跨 run 不 bitwise 复现**——要复现则固定 drain 序(按 `src_id`)或留 per-source partial 走固定树。默认走到达序(正确 + 有界内存 + 满 overlap),要 bitwise 复现才付固定序代价。

**四场景 = 同一模板的取值**(回答"FFN 切 n 是否也要并发":**要,且 FFN-B 的并发 = Ring 的并发**):

| 场景 | 叠哪些流 | S2 位置 / 量 | 并发范式 |
|---|---|---|---|
| **FFN-A**(split-k) | **S0∥S1** 为主 | **尾端** `cc.reduce`、搬小结果(7168) | 主 `load∥compute`;尾 reduce 跨 output-tile / 树级轻叠 |
| **FFN-B**(split-n) | decode: **S0∥S2**(bulk gather 藏 S0)/ prefill: **S0∥S1∥S2** 四流 | decode: `cc.allgather` bulk 藏 w2 加载;prefill: 沿 inter 切片 / ring 叠消费者 | prefill 变体 **= Ring 环**(同 `ddf.ring`、只 `@sum`,§1.4/§6.2) |
| **Flash**(per-core decode) | **S0∥S1** | **无**(line 295,零 `cc.*`) | KV tile prefetch ∥ online `update` 两流 |
| **Ring**(分布 prefill) | **S0∥S1∥S2** 全三流 | 环流 `write_notify`(line 398) | **send-as-produced 环**(最近邻 + 双缓冲) |
| decode 分布(KV cache 溢出) | **S0∥S1∥S2** | merge 树、partial 上树 | per-core Flash + 树合并(send-as-produced) |

**判读**:跨核搬运**在关键路径上**(prefill / 无 S0 余量)且是"紧 producer-consumer 的**大**搬运"(Ring 环流、prefill FFN-B gather、prefill decode 树)才**必须** send-as-produced 细粒度化、三流全叠;**decode 下它被 S0 权重流藏掉、bulk 即可**(见上"两种藏法")。凡跨核搬运是**轻尾**(FFN-A reduce)或**无**(Flash per-core),退化成 `S0∥S1` 两流。所以 **FFN 一定要并发**:它的**主并发**(`local_dram 权重 ∥ 计算`)与 Flash 同型——场景一 = 权重过大,本就是 weight-streaming-bound,S0 一停 S1 就饿;它的**跨核并发** decode 下 bulk 藏 S0、prefill 下(B 的 gather)**就是 Ring**(同一 `ddf.ring`、只 monoid 换 `@sum`)。**两方向都要藏**:`recv-ahead`(预取下一 tile 输入,line 400 ③)藏输入通信;`send-as-produced`(产出即发,line 398 ①)藏输出通信。

**边界**(别过度承诺):① 只能藏到**填充/排空**那段串行尾(块越多越小则尾越短,但 per-tile 开销越高——回到颗粒两端夹);② 只能叠**无数据依赖**的 tile(最终 `merge` 的消费者必串在其后);③ 要引擎/端口 **disjoint**(LDRAM-DMA 与 fabric 若共享带宽或撞 L1 bank,三流并发打折、退两两叠)——硅上约束,软件调度藏不掉。**(本节是执行模型规约,与 ddf/tile 同属"谱非可编译":单进程 numpy 参考的 `cc.*`=identity,藏不出并发;并发正确性归 §3.3.8 ddf verifier。)**

---

## 7. 第二层 ddf IR 完整规范(参考章节)

> **定位**:本章是第二层 **Distributed Dataflow IR(`ddf`)** 的指令集参考手册——把 §0.4 复用边界图的第二层(placement / movement / 完成计数 / 点对点 notify 链 / streaming / residency 全部显式;核内 map 计算降第三层 PTO-like tile IR)的规范性定义集中一处。方言名 `ddf`,MLIR 风格,对接 PTO `.pto` + bisheng。
> **与三场景的分工**:§1–§3 已用 FFN / Flash / Ring 三场景**展示过**具体 ddf MLIR(FFN 的 `stream(inter)`+`cc.reduce`/`cc.allgather` 见 §1.4、Flash 的 `ddf.stream`+`reduce.update` 见 §2.4、Ring 的 `ddf.ring`+verifier 补丁见 §3.4)。**本章只给类型 / 指令 / 规则的规范性定义**,凡具体代码例子一律**引用对应场景节、不重复整段**。
> **核心思想(一句)**:一切算子 = `map`(本地产出,可能 partial)+ `reduction_state`(消解 partial);**唯一跨核原语是 reduction_state 的消解**(§7.5)。无 global memory ⇒ partial 不能 materialize ⇒ 整个 IR 的核心是高效表达 reduction_state。**性能主线**:执行钉在 `local DRAM→L1`(S0)屋脊线上,把指令分成三条并发流水——**S0 搬运** `move.dram_to_l1` / **S1 计算** `k.*` / **S2 通信** `cc.*`·`write_notify`——调度目标是 S0 主导、其余藏到 S0 之下(对照三场景屋脊线 §0.1、FFN 兑现 §1.4)。
> 执行模型 = KPN(每核独立 streaming、点对点完成计数、无 barrier、无环 ⇒ deadlock-free by construction);"MPMD"是 dataflow 图投影到每核**涌现**,非声明。**用户只在第一层写 DSL;所有 `ddf.*` 是编译器生成的第二层产物,专家读它诊断瓶颈、不手写**(命令式 send/wait 只是 reduction 的 lowering 产物)。

### 7.1 类型系统

```
!ddf.dtensor< SHAPE, DTYPE, PLACEMENT, STORAGE [, QUANT] >
```

- **SHAPE** = 全局逻辑形状;每核 local shape 由 `(SHAPE, PLACEMENT)` 推导(`[18432,7168]` + `shard<0:mx>` ⇒ 每核 `[18432/P,7168]`)。用户按全局 shape 写,编译器算切片。
- **DTYPE**:`f16 | bf16 | f8e4m3 | f8e5m2 | i8 | i32 | f32`。
- **QUANT**(一期即留位):`mx<block=32> | int<scale,zp,group>`,供 matmul 融合 dequant。

**PLACEMENT 与 STORAGE 是两个正交坐标**,可自由组合(`shard<k>@ldram` 权重、`shard<0:S>@ldram` KV、`repl@l1` 输入激活、`partial<k,sum>@l1` split-k 输出待归约):

| 轴 | 取值 | 含义 |
|---|---|---|
| **PLACEMENT**(跨核怎么分) | `repl` | 每核一整份 |
| | `shard<axis:mesh_dim>` | **切存储**:每核一块完整最终片段(concat 重建,无需归约) |
| | `partial<axis,op>` | **切计算**:每核一份欠一次 `op` 归约的部分和(reduce 重建,**必须归约**) |
| | `gathered<owner>` | 由某 owner 聚齐的完整副本 |
| | `stream<axis>` | 不 materialize、沿该轴流式消费(S0 的流式视图) |
| **STORAGE**(核内住哪层) | `l1` | 常驻:输入 / 激活 / 中间值 / 输出 / reduction state(**不得 spill 回 `ldram`**,否则偷 S0,verifier §7.6 规则 9 拒绝) |
| | `ldram` | 经 S0 流入的权重 / KV(weight-stationary) |
| | `batch` | 对外 I/O 出口(计算模型先忽略,假设 I/O 在 `l1`) |

**`shard` ≠ `partial`(类型系统最易混的一处,务必分清)**:

| | 含义 | 重建真值 | 谁是 | verifier |
|---|---|---|---|---|
| **`shard<axis>`** | 切存储:每核一块完整、最终片段 | concat,**无需归约** | 权重、KV_cache | 直接可用 |
| **`partial<axis,op>`** | 切计算:每核欠一次 `op` 归约的部分和 | reduce(op),**必须归约** | split-k matmul 输出、跨核 attention 局部 state | 当 dense 用前必经 `cc.reduce`/`cc.allgather`(§7.6 规则 2) |

> 权重 / KV 是 `shard`(切分轴写进类型即可,即"切分方式体现在维度上"),**不是** `partial`;若误标 `partial`,verifier 会要求归约权重——无意义。`partial` 专指"算出来但还没归约"的活动结果,是必须被消解的负债。

**激活的驻留 + 放置规则**:输入 / 中间激活默认 `repl@l1`(常驻、不 spill);matmul 切分改 placement 但**不改 residency**——split-n ⇒ `shard<n>@l1`、split-k ⇒ `partial<k,sum>@l1`,三者都 `l1` 常驻(§7.4)。DeepSeek 实例:`%x:<[7168],bf16,repl,l1>`(单 token 激活)、`%kv:<[S,512],bf16,shard<0:S>,ldram>`(MLA latent 沿 S 切)、`%w_down:<[18432,7168],f8e4m3,shard<0:mx>,ldram,mx<32>>`(权重 shard 在收缩轴)。**一个张量的 STORAGE 直接决定它在不在屋脊线分子里**:`ldram→l1` 的进 S0、`l1` 常驻的不进。

**句柄类型(`!ddf.*`,非 dtensor)**:

| 类型 | 含义 |
|---|---|
| `!ddf.counter` | 完成计数器(`wait` 等阈值;用户不可见) |
| `!ddf.wref` | 权重句柄(local DRAM base / packed / quant) |
| `!ddf.l1buf` | L1 buffer slot(bank / double-buffer 编译器定) |
| `!ddf.token` | SSA 异步依赖令牌 |

### 7.2 指令集

**记号约定 `ddf.<族>.<op>`**:指令按"族"前缀分类,前缀即角色 + 流水归属。异步 op 返回 `token` 并(需要时)累加 `counter`;`ddf.k.*`(map 计算)输出必须 `l1` 且本核作用域(硬件:计算只写本核 L1)。**八族总览**:

| 前缀 | 角色 | 流水 | 代表 op |
|---|---|---|---|
| `ddf.move.*` | 数据搬运(DRAM↔L1、L1→远端 L1) | S0 / S2 | `move.dram_to_l1`、`move.write_notify` |
| `ddf.k.*` | 核内 map 计算(**k**ernel,降第三层 tile IR) | S1 | `k.matmul`、`k.rowsum`、`k.mul` |
| `ddf.cc.*` | 跨核 **c**ross-**c**ore collective(消解 partial) | S2 | `cc.reduce`、`cc.allgather`、`cc.broadcast` |
| `ddf.stream` | 沿某轴流式消费(容量 streaming,携 state) | S0∥S1 | `stream axis=`、`stream over=` |
| `ddf.ring` | 跨核环流(systolic,无 merge;Ring 专用) | S0∥S1∥S2 | `ring axis=core rounds= slots=` |
| `ddf.reduce_op` / `ddf.reduce.*` | 注册可结合归约 monoid + 调用其 operation | — / S1 | `@online_softmax`、`reduce.update/merge/finalize` |
| `ddf.resident.*` | 权重驻留表 / 查表(不搬运) | — | `resident.table`、`resident.lookup` |
| `ddf.wait` / `on_arrive` / `kernel.*` | 完成计数同步 + kernel 生命周期 | — | `wait`、`on_arrive`、`kernel.persistent` |

**(1) `ddf.move.*`(Movement,显式异步、完成计数)**

| Op | 语义 | 流水 |
|---|---|---|
| `ddf.move.dram_to_l1 %src,%buf` | local DRAM→本核 L1,多 outstanding、与计算并发;incr counter | **S0** |
| `ddf.move.write_notify %src,%dst_core,%slot,%ctr` | 本核 L1→**远端 L1** + 完成累加远端 ctr(=NVSHMEM put-signal);**低层原语,用户碰不到,仅 reduction lowering 用** | **S2** |
| `ddf.move.batch_bcast %src` | Batch→mesh 硬件 broadcast,产 `repl`(算子入口分发输入) | — |
| `ddf.move.batch_store_slice %src,%dst,slice=` | 本核 L1→Batch 某 slice,多核并行写不同地址 | — |

> `batch_bcast` / `batch_store_slice` 是对外 I/O 边界原语;**decode 计算模型假设输入 / 输出已在 L1,这两条先不用**,保留供将来显式建模 I/O 边界。`move.dram_to_l1` 的"多 outstanding、与计算并发"是 S0∥S1 重叠的实现;FFN / Flash / Ring 的 stream 体里它与 `k.matmul` 交织预取(具体见 §1.4 / §2.4 / §3.4 循环体)。

**(2) `ddf.k.*`(Compute,map,降第三层,输出恒 `l1`)**:`k.matmul`(可带 `dequant=` / `acc=`)、`k.act/ew/add/max/exp/sub/mul/div/rowmax/rowsum/rsqrt/clamp/scale/epilogue`。**两类 k 累加分清**:核内 k 累加(`k.matmul acc=`,本核那段 k、不出核、无通信,= 第三层核内 tile GEMM 库的 L0 累加)vs 跨核 k 累加(k 切多核、每核只得 partial、核间再合,= `ddf.cc.reduce` §7.5)。降第三层对照见 §1.5 / §2.5。

**(3) `ddf.cc.*`(Cross-core collective,§7.5 专讲)**:`cc.reduce`(算术 combine,`partial→repl` 为 all-reduce / `→shard<n>` 为 reduce-scatter)、`cc.allgather`(移动 combine,`shard→repl`;可带 `{async}` + lowering 到 `stream<slice:axis>`)、`cc.broadcast`(分发,`*→repl`)。具体落点:FFN 的 `cc.reduce`(A)/ `cc.allgather`(B)见 §1.4,decode 全层三处 `cc.reduce` 走查见 §7.5(6)。

**(4) `ddf.stream`(容量 streaming,携 state)**:`ddf.stream axis=<轴>, tiles=%n[, carry=%st0]{ ^stage(%i,%st): ... ddf.yield ... }` —— 沿某轴流式消费、carry 一个 state,**容量轴**(核内、数据不动、藏 S0)。`stream over=%hstream`(以另一 collective 的流式输出为源,见 §1.4 prefill 变体)。**carried state 全程 L1 驻留可重写**(acc 后期被 rescale),不可被 double-buffer 轮换;小(`m,l` 标量 + `acc:[d_v]`)。完整 stream 体见 §2.4(Flash 沿 Sk)、§1.4(FFN 沿 inter)。

**(5) `ddf.ring`(跨核环流,Ring 专用)**:`ddf.ring axis=core, rounds=%P, slots=2, carry=%st0, init_payload=%kvA{ ^round(%r,%kv_cur,%st): ... }` —— **分布轴** systolic dataflow,每核累积自己 Q 段 state、KV 段沿核环绕流、**无 merge**(每核不同输出)。body 全用既有原语(`write_notify`+`wait`+`reduce.update`)组织成环 + 双缓冲 + 有限轮。完整 body + verifier 补丁见 §3.4。**`ring`(systolic,无 merge)vs `cc.reduce`(collective,有 merge)的范畴区别 = §0.4 movement 谱系的 `ring` vs `reduce_tree`**。

**(6) `ddf.reduce_op` / `ddf.reduce.*`(注册归约 monoid + 调其 operation)**:`reduce_op @name @associative [@commutative]{ state= / init / update / merge / finalize }` 注册(§7.3);`ddf.reduce.init/update/merge/finalize @name` 在 stream / ring / cc 体内调用对应 operation。`@sum`(退化态)、`@online_softmax`(满配态)是两端示例。

**(7) `ddf.resident.*`(Residency,不搬运)**:`ddf.resident.table @w {...}`(编译期已知地址);`ddf.resident.lookup @w[%leid],"up"` → `wref`(运行期传 id、查表拿 handle、不搬运;expert shard 同构 ⇒ indexed lookup,正合 DeepSeek 256 expert)。

**(8) `ddf.wait` / `on_arrive` / `kernel.*`(Sync + 生命周期,完成计数非顺序栅栏)**:

| Op | 语义 |
|---|---|
| `ddf.wait %c,%N` | 等 counter≥N,顺序无关、计数为准 |
| `ddf.on_arrive %c,%N {}` | 数据驱动,到达即触发(CSL wavelet-task 风格) |
| `ddf.kernel.persistent @f(...){... ddf.kernel.complete group=}` | persistent megakernel;complete = 组内 counter + 顶层稀疏全局 event(**不要全局 barrier**) |
| `ddf.kernel.handoff %src, via="ldram"\|"batch"` | 跨 kernel 交接:`ldram` 仅同核接力,跨核走 `batch` |

### 7.3 枢纽:`reduction_state`(IR 的核心)

**硬约束**:所有归约必须在线 / 流式——"必须看完整轴才能出第一个结果"的算子(softmax / layernorm / top-k)**非法**。让它们合法的唯一方式:把归约表达成可结合、可增量的状态 monoid,**填四个 operation**:

```mlir
ddf.reduce_op @online_softmax @associative @commutative {
  state = (m: f32, l: f32, acc: !ddf.l1buf<[d_v], f32>)   // 恒定大小,L1 驻留
  init()              -> state    // 单位元
  update(state, tile) -> state    // 流式吃一块(容量轴)
  merge(state, state) -> state    // 跨核/跨段合并;必须可结合(分布轴)
  finalize(state)     -> result   // 收尾(softmax rescale / RMSnorm 除 std;sum 无)
}
```

**注册要求**:`merge` 可结合(`@associative` ⇒ 编译器自由重排树;`@commutative` ⇒ 允许乱序到达);`state` 恒定大小(永不 materialize 整轴);四个 operation 的 body 降第三层 tile IR。

**`update` 与 `merge` 服务两个正交的轴**(为何这么分,详见 §0.2):

| operation | 轴 | 触发 | 由谁决定 | DeepSeek 实例 |
|---|---|---|---|---|
| `update` | **容量 streaming(核内)** | 要遍历的轴装不下本核 L1 | tiling / cost model | MLA 沿 S、FFN 沿 inter |
| `merge` | **分布 reduction(核间)** | 归约轴被 shard 到多核 → partial | placement | FFN down 切 k、MLA KV 跨核 |

> **streaming 的根因是容量,不是分布**(单核长序列 recompute 零跨核、仅因轴装不下 L1 就 streaming)。一个算子可**只 update**(单核长序列)、**只 merge**(短段跨核)、或**两者皆用**(长上下文 + KV 跨核)。编译器**独立**开两个开关:`ddf.stream`(容量轴)由"轴装不装得下 L1"触发、`ddf.cc.reduce`(分布轴)由"`partial` 是否存在"触发(`partial` 是否存在取决于归约轴是否绑定一个必须分布的大张量)。**decode 默认**:小激活归约(RMSnorm)用 **replicate-and-recompute** 而非 shard-and-communicate——冗余 vector 算花空闲 S1(被权重搬运 S0 隐藏),换掉会暴露到关键路径的 S2 跨核 reduce(`repl` 输入 + 仅 `update`、不产 `partial`、不插 `cc.reduce`;RMSNorm 走查见 §4.2)。

**一个抽象解决三件事**:在线化(去"看全轴"约束)、跨核无 barrier 合并(可结合 ⇒ 点对点树)、reduce 树拓扑自由重排。**`sum` 是退化态、`online_softmax` 是满配态,二者走相同 lowering、只 merge 不同**(§0.2 monoid 谱系;逐 operation 对照见 §4.1):

```
online softmax:  update: s=Q·Kⱼᵀ; m'=max(m,rowmax s); c=exp(m-m'); p=exp(s-m'); l'=l·c+rowsum p; acc'=acc·c+p·Vⱼ
                 merge:  m=max(mₐ,m_b); l=lₐe^(mₐ-m)+l_b e^(m_b-m); acc 同式;  finalize: acc/l
sum(matmul 切 k):update: acc+=tile;  merge: a+b;  finalize: —
```

`@sum` / `@online_softmax` 的可执行 Python 注册体(`@wse.reduction_state(...)`、四个 operation 填齐校验)见 §1.3 / §2.3;`reduce.update` 在 stream 体、`reduce.merge` 在 cc / ring、`reduce.finalize` 仅根核一次,各自落点见 §2.4 / §3.4。

### 7.4 matmul 三种切分 × partial × reduction

`Y[m,n]=Σₖ A[m,k]·W[k,n]`,沿哪根轴切性质完全不同(**钉死:不是 allgather-then-barrier**):

| 切 | 每核得 | 输出 placement | reduction? | streaming | DeepSeek 处 |
|---|---|---|---|---|---|
| **n(输出轴)** | Y 完整列段 | `shard<n>` | **无**,纯 map、结果就位 | weight tile 沿 k 内层流入、累加进**本核** acc、不出核 | FFN up/gate(出 `shard<inter>`)、QKV |
| **k(收缩轴)** | `partial<n>` | `partial<k,add>` | **sum**(reduction_state 退化态) | weight 流入 + partial 沿 notify 树流出 | FFN down(收缩 inter) |
| m(batch) | Y 完整行段 | `shard<m>` | 无 | 单 token m=1,不适用 | — |

**"allgather 与后续计算并发"的真身 = streaming reduce + 下游 fuse,不是 allgather-then-barrier**:down 切 k 后每核有 `partial<k>[n]`,沿 notify 树边到边合、根可对已到部分立即喂下游。**解析成什么 placement 由消费者定**(§7.5(2)):decode 残差流要 repl ⇒ all-reduce→repl;大张量 / 下游本就 sharded ⇒ reduce-scatter→shard。两者都不是"先 allgather 全量再 barrier"。第三层 split-k 对照(`splitk_reduce_add`(split-k reduce-add)的 workspace 累加在 WSE 无 global memory ⇒ 迁到第二层 `cc.reduce` 跨核 notify 树)见 §1.5。

### 7.5 核间通信(放置 / 切分引入)

**核间通信的唯一来源**:map 在一个**被 shard 的归约轴**上产生 `partial`。没有 partial 就没有核间通信——这就是 RMSNorm(激活 repl、无 shard 归约轴)零通信、FFN down(收缩轴 inter 被 shard)必须通信的根本区别。**放置决定 partial,partial 决定通信。**

**(1) 三种核间原语,三种角色**

| 原语 | combine 类型 | placement 变换 | 何时 | DeepSeek 处 |
|---|---|---|---|---|
| `ddf.cc.broadcast` / `batch_bcast` | —（分发） | `* → repl` | 一核值播到多核(reduce 的逆);**层入口 x[H] 已假设 repl@l1,decode 核内不触发** | I/O 边界(已忽略) |
| **`ddf.cc.reduce`**(`out=` 定形态) | **算术**(核上加 / online-softmax merge) | `partial<k>→repl`(all-reduce,decode 默认)/ `→shard<n>`(reduce-scatter,大张量) | 归约轴被 shard、partial 须消解 | MLA S 合并 / 输出投影、FFN down |
| `ddf.cc.allgather` | **移动**(无算术) | `shard→repl/gathered` | 想把 split-k 换成 split-n、或下游要完整向量 | FFN split-n 备选 |

> **算术 reduce vs 移动 gather 是同一件事("合 partial")的两种代价**:reduce 在末端做一次核上加法(数据量小、出 `shard`);gather 在前端搬一次完整张量(数据量大、出 `repl`)。FFN 可在二者间选(§1.6),**FA 的 online-softmax merge 强制是 reduce**(softmax 不能换 gather)。

**(2) `cc.reduce` 解析成什么:decode 默认 all-reduce→repl**

`cc.reduce` 把 `partial` 解析成消费者要的 placement,两形态由 `out=` 选:

- **`out=repl`(all-reduce)= decode 默认**:reduce 到根 + 沿同一棵树广播回(各 `O(log K)`)。单 token 残差流 repl 且小(hidden 7168≈14KB),解析成 repl 后下一层 RMSNorm/residual 直接可用、层间不用再 gather。
- **`out=shard<n>`(reduce-scatter)= 大张量变体**:合并同时按 n 散开、各核只留一段、省 L1;**但下游若要完整向量,reduce-scatter 后还得 all-gather 一次 = 等于把一次 all-reduce 拆两段**。只在"输出大 + 下游本就 sharded 在同一轴"(prefill / 大 batch)时才划算。

> **纠偏**:早期把 reduce-scatter 当默认是套了大张量优化;**单 token decode 的正确默认是 all-reduce→repl**——残差流保持 repl、零层间 gather。`allgather`(纯移动)只在主动选 split-n 时出现。

**(3) reduce 树的机制 = 纯 notify 链,无 barrier**

收缩轴切 K 核,每核算局部 state,沿编译器选的树(贴拓扑)两两 merge(具体 4 核走查见下):**每个 `wait` 只盯自己 counter、只被直接孩子累加,无关核不参与**;完成计数 ⇒ 到达顺序无关;依赖结构是树(真依赖)非栅栏,关键路径 `O(log K)`(256 核下 log₂256=8);merge 可结合 ⇒ 编译器随便搭树。**背压免费**(父给孩子留固定小 slot、buffer 复用点天然背压);**下游可融合**(partial 沿树冒泡时根可对已到达部分立即做下游)。**all-reduce(decode 默认)= 这棵 reduce 树 + 根 finalize 后沿同一棵树广播回各核**(再一程 `O(log K)`)得 `repl`;**reduce-scatter** 则 merge 时按 n 散开、各核只留一段、不广播回。两者共用这套无 barrier 完成计数机制,只差"要不要广播回"。

**先分清 `merge` 与 `cc.reduce` 两个层次**:`merge` 是 monoid 的一个 **operation**(纯算术、合两个 state、不涉通信、不涉拓扑);把 `merge` 沿 reduce 树铺开 + `write_notify`/完成计数 = **`cc.reduce`**(跨核 collective)。即 `merge` 是算术**零件**、`cc.reduce` 是把零件铺到拓扑的通信**框架**;K 核二叉树 = (K−1) 次 `merge` + (K−1) 段 `write_notify`。

**4 核走查(二叉树 c0←c1、c2←c3、c0←c2,只根 finalize)**——逐核程序由 dataflow 图投影到每核**涌现**(非声明):

```mlir
// 叶 c1:只依赖自己的 stream,算完即发、不等任何人
%S1 = ddf.stream axis=key ... reduce=@online_softmax(%Q1) { ... }
ddf.move.write_notify %S1 -> core(c0).slot[1], incr core(c0).ctr0
// 叶 c3:同理 write_notify %S3 -> core(c2).slot[1], incr core(c2).ctr2

// 内部核 c2:既算自己,又收 c3,再转发
%S2  = ddf.stream axis=key ... reduce=@online_softmax(%Q2) { ... }
ddf.wait %ctr2, 1                                   // 只等 c3 这一个孩子(点对点)
%S23 = ddf.reduce.merge @online_softmax, %S2, core.slot[1]
ddf.move.write_notify %S23 -> core(c0).slot[2], incr core(c0).ctr0

// 根核 c0:收两个孩子、合并、finalize
%S0   = ddf.stream axis=key ... reduce=@online_softmax(%Q0) { ... }
ddf.wait %ctr0, 2                                   // 等 S1(来自 c1)+ S23(来自 c2),任意顺序到达
%S01  = ddf.reduce.merge @online_softmax, %S0,  core.slot[1]
%S0123= ddf.reduce.merge @online_softmax, %S01, core.slot[2]
%out  = ddf.reduce.finalize @online_softmax, %S0123   // 只有根 finalize
```

**为什么无 barrier**:① 每个 `wait` 只盯自己 counter、counter 只被该核直接孩子累加 ⇒ 无关核完全不参与(点对点、非全员到齐);② 完成计数 ⇒ 到达顺序无关(c1 早到、c2 晚到都行);③ 依赖结构是树(真依赖)非栅栏;④ `merge` 可结合 ⇒ 树编译器随便搭贴 mesh。**只有根核 finalize**——分母 `l` 要等全树合完才是全局值,中间核只 `merge`(= update/merge 不除、finalize 末端一次除的正交,在跨核这层的体现)。

**(4) 成本:S2 能不能藏到 S0 之下**

跨核通信是 S2 流水。**只要藏得进 S0(权重流)的影子就不进关键路径;一旦暴露(同步、量太大、树太深)就把 S0 顶到一边、屋脊线塌。** notify 树 + 完成计数正是为让 S2 与 S0 重叠——这是性能要求、不只延迟优化。跨核通信加在 cost model 的 `reduction_tail`(reduce 树 `O(log K)` × mesh hop 延迟)上,该被 S0 盖住、盖不住就进关键路径。判定:

- **值得付(分布 reduction)**:归约轴绑定必须分布的大张量(KV_cache 的 S、被 shard 权重的收缩轴 inter)——数据本就分布、不通信无法得结果。FFN down、MLA 跨核 merge 属此。
- **应避免(改 replicate-and-recompute)**:归约对象是小激活(RMSNorm 的 Σx²)——每核 replica 输入冗余算、冗余算力被权重搬运隐藏(主导项之外)、换掉关键路径上的跨核 reduce。

**(5) 放置传播 → 集合通信:怎么推导出来**

集合通信不是手插的,是 **placement 传播的产物**。给定权重切分,每个 op 把输入 placement 映射到输出;`partial` 撞上"需要它被解析"的消费者时,**唯一地**插入解析它的那条 collective。

| op | 输入 | 输出 placement |
|---|---|---|
| matmul 切 n(列并行) | `repl × shard<n>` | `shard<n>`(无通信) |
| matmul 切 k(行并行) | `shard<k> × shard<k>` | `partial<k>`(欠 reduce) |
| 逐元素(silu/mul/add) | 同形 | 保持(`repl→repl`、`shard→shard`) |
| 沿 sharded 轴归约(RMSNorm/softmax over 被切轴) | `shard<axis>` | `partial<axis>`(欠 reduce) |
| 沿 repl 轴归约 | `repl` | `repl`(本地,无通信) |

`partial` 一旦出现、被当 dense 消费前必须解析(§7.6 规则 2):`partial→repl` = all-reduce、`partial→shard<n>` = reduce-scatter,**解析成哪种由消费者要什么定**。**keep-shard 还是先 allgather** 看下游怎么用那根 sharded 轴:沿该轴**收缩**(下一 matmul 切 k)/ **逐元素本地** ⇒ 保持 shard;需要该轴做**归约** ⇒ 走 reduce;需要该轴**每元素复制到每核** ⇒ 先 allgather。decode 一层默认全部"保持 shard",唯一强制 allgather 的是主动选 split-n。所以 "keep-shard vs allgather" = "split-k(末端 reduce)vs split-n(前端 gather)"的 cost-model 抉择(FFN A/B 即此,§1.4 / §1.6)。

> **用户放权重,编译器放激活**:能不能保持 shard(**legality**)= 类型系统 / placement 传播,纯推导无自由度;该不该(**choice**,reduce 与 gather 都合法时)= cost model。`cc.reduce` / `cc.allgather` 作为 lowering 产物只在第二层出现;用户在第一层只用档1 注解给**权重**放置意图(`@shard("k")` vs `@shard("n")`),**永不手写 `allgather`/`gather`/`keep_shard`/`send`/`wait`**;第三层完全看不到(只拿本核切片)。**激活的 placement 永远是 derived,不是 authored。**

**(6) DeepSeek decode 全层走查(残差流全程 `repl@l1`)**

把上述规则跑遍一层(代表性 shape;完整逐算子表 + 三层分解见 §9):**关键路径上只有 3 处结构性 collective**——① MLA online-softmax S 段合并(**内在**,softmax 不能换 gather)、② MLA 输出投影 reduce、③ FFN down(+ 专家合并)reduce。**三处都解析成 `repl` ⇒ 残差流全程 `repl`、层间零通信**;其余全是核内 `k.*` + `stream`。MLA 的归约是内在的、FFN 的是放置选择(切收缩轴的代价,可改但会让核闲);小 latent 投影严格说还有 tiny all-reduce(KB 级、不在关键路径)。**这就是"放置决定 partial,partial 决定通信"作为根决策的威力。**

### 7.6 Verifier 规则(死锁自由 by construction;主要查合法性)

1. 计算只写本核 L1;`matmul` 输入 `l1`;`dram_to_l1` 源 `ldram`/目标 `l1`;`handoff via=ldram` 不得跨核。
2. **placement 闭合**:`partial` 被当 dense 消费前必须经 `cc.reduce`/`cc.allgather` 解析;`stream<axis>` 只能顺序消费。
3. **沿归约轴必须经 `reduce_op`**(试图先 materialize 整轴再读则报错——禁止 non-streamable 算子)。
4. `reduce_op`:state 恒定大小;`merge` 标 `@associative` 才允许重排树。
5. carried state L1 驻留,不可被 double-buffer 轮换。
6. **完成计数配平**:每个 `wait(ctr,N)` 的 ctr 恰由 N 个 producer 累加;父入站 slot 数=孩子数。
7. shard 覆盖完整不重叠;batch 多核写 slice 不重叠;融合后活跃 buffer ≤ L1;collective/route ≤ 虚通道/color 预算。
8. **dataflow 图无数据依赖环**(含 reduce 树)⇒ KPN 确定性 + 无**数据依赖**死锁(无界 FIFO 语义)。**`ddf.ring` 的折叠图含环、原样误拒**:改查**按轮展开图** + 三结构条件(`slots≥2` 双缓冲、`rounds` 有限、最近邻)= systolic/Cannon 死锁自由;正确 ring 的环跨轮、展开即消失,同轮成环的误规约仍被抓住(可执行检查器 `verify_ring` 见 §3.4)。**注:无数据依赖环 ≠ 无资源死锁**——有界 buffer 的循环占用另由规则 10 守。
9. **驻留闭合(屋脊线)**:标 `l1` 的激活 / 中间值 / reduction state 在 mega-kernel 全程不得降到 `ldram`(spill 偷 S0、抬高屋脊线);唯一例外是 cost-model 证明 spill 后 S0 仍主导。`ldram` 只承载经 S0 流入的权重 / KV。
10. **资源(buffer/slot)死锁自由**:有界 slot 下,即便无数据依赖环,KPN 仍可能因 buffer 循环占用人为死锁(producer 等下游腾 slot、下游等 producer 数据,形成等待环)。守法两条:① 每 slot 编译期 `depth ≥ 最大 outstanding`(规则 6 counter 配平 + 父给孩子留固定小 slot 已给底座);② **slot 等待图无环**——reduce 树 / allgather 的 slot 依赖天然是树、`ddf.ring` 按轮展开 + 双缓冲消环 ⇒ 无循环占用。**静态查、非 runtime credit**(§3.3.7 ④)。
11. **epoch 闭合(跨 token 复用,全局)**:persistent mega-kernel 逐 token 复用同一批 slot/counter,旧轮 notify 不得被新轮消费 ⇒ 所有跨核 slot/counter 带 `epoch`、寻址 `slot[·][epoch%depth]`,verifier 静态查 `depth ≥ 最大跨 epoch outstanding`。**全局适用**(reduce 树 / ring / allgather 皆然),非仅 §3.3.7 流式 allgather 的局部规则。

性能 hint(algo / tile / fusion)**不得改通信结构、不得把 `l1` 中间值打到 `ldram`**,否则拒绝或退回重验。

---

## 8. 裁决表 + 完备性收口

```
L1 装不下哪类操作数?
├─ 权重(weight-stationary 单核装不下) ──► 【FFN 式】切权重:
│     ├─ 下游沿该轴收缩 ──► split-k → partial → cc.reduce(A,搬小结果,decode 默认)
│     └─ 下游要 repl 输入 ──► split-n → shard → cc.allgather ring-forward(B,绕环搬大中间量)
├─ 中间值(分数 S=QKᵀ[M,Sk]) ──────────► 【Flash 式】切 reduction 轴 Sk:online-softmax 流式,核内、零 cc.*
└─ 输入(Q/K/V 整条激活[S,d]) ──────────► 切 seqlen 轴 S 到多核:
      ├─ batch 大、各序列独立 ──► batch 并行,各核独立 Flash,无 ring(§5.3)
      └─ 单条 seq 长、Q&KV 双大 ──► 【Ring 式】沿 S shard + KV 环流;每核每轮内层仍是 Flash(嵌套)
   长上下文 prefill = 中间值 + 输入同时溢出 = Ring ⊃ Flash
```

| 放不下的 | 切哪轴 | monoid | 部署轴 | collective | 屋脊线 |
|---|---|---|---|---|---|
| 权重(split-k) | 收缩轴 k | `sum` 退化态 | 分布 reduction | `cc.reduce` | S0 |
| 权重(split-n) | 输出轴 n | —(本核闭合) | 分布(gather) | `cc.allgather` | S0 |
| 中间值 | reduction 轴 Sk | `online_softmax` 满配态 | 容量 streaming | 无 | S0 |
| 输入 | seqlen 轴 S | `online_softmax` 满配态 | 分布 reduction | `ddf.ring` | S2 |

---

### 8.5 完备性收口

#### 8.5.1 命题已证(就"三类操作数溢出 × 两根部署轴" + monoid 归约)

- **三类操作数溢出各有归属**:权重→FFN、中间值→Flash、输入→Ring,各落进既有机制(§1/§2/§3)。
- **同一套机制**:同一 `wse` 后端 + 同一 online reduction monoid(`sum` 退化↔`online_softmax` 满配)+ 同一 placement/ddf 搬运;§6.3 实测一次跑通三场景 + 嵌套 + 同一 monoid。
- **无需第三抽象**:FFN/Flash 零新**接口**原语;`ddf.ring` 是 collective 的**拓扑 lowering**(同 `cc.reduce`→notify 树),**FFN-B 的 gather 与 Ring 共用它**(§1.4/§3.4)、Ring 另加 verifier 补丁。三场景互为变体(§6.2):`Flash⊂Ring`、FFN 分布 reduction ≅ attention online-merge、**FFN-B 楼梯 = Ring 环(同一 `ddf.ring`、只 `@sum`↔`@online_softmax`)**。
- **连续覆盖**:从 `sum` 到 `online_softmax`、从 `matmul`-map 到 `score`-map+`attn_step`、从 `wse.stream` 到 `wse.ring`/`reduce_tree`,界面连续、无断层。
- **同一并发模板**(§6.4):三场景在硅上都 overlap `S0(local_dram载)∥S1(算)∥S2(核间通信)`,颗粒锁同轴 + 多缓冲错相 + 异步 `notify`;**许可证 = `merge` 结合律**(故可 send-as-produced 细粒度异步,不 barrier)。FFN-B 楼梯 = Ring 环 = decode 树同范式;FFN-A/Flash 退两流。完备性不只"算得对",也"并发得起来"。

#### 8.5.2 诚实边界

完备性**只就"三类操作数溢出 × 两根部署轴" + monoid-可表达的归约**而言。**不覆盖**数据依赖的动态控制流 / dispatch(MoE top-k 选 expert、稀疏注意力选块)——正交**第四类(控制流,非"切轴"也非"归约")**,本节即声明"机制已定、一期不下硅"(运行期 `resident.lookup` + `on_arrive` 条件流)。划清它,命题才不被一个稀疏/MoE 反例掀翻;**三类操作数的容量溢出本身,确已被这套界面完备覆盖**。

**另一类正交物 · scan / 前缀(carry-and-emit)**:`cumsum` 这类**逐位置出值**的算子(MoE 容量路由的 token-count cumsum、top-p 采样 CDF、varlen 的 `cu_seqlens`、indexer 累计阈值切点)同样不在本命题内,但**与 dispatch 机制不同**——它不是数据依赖选址,而是**轴保持、出 N 个逐位置结果**的第三种 dataflow 形状,与本文 `reduction_state` **共用同一 online 归约 monoid**,只差"在每个 `update` 处发射 running 值"而非"只在 `finalize` 发射单一结果"。落不进 `reduction_state` 仅因 `finalize→单一 result` 的签名表达不了"逐位置发射";落不进 dispatch 因它**数据无关、出值不出地址**。**别踩"串行"误区**:结合算子的 scan **可并行**(up-sweep 复用 §3 reduce 树 + 一趟 down-sweep 分发,O(log n) 深度、O(1) streaming carry)——硬件上**可表达**(`stream`/`ring` 的 carry substrate + 上述 up/down-sweep),只是**未列为一等 operation、不在完备性命题内**,且多为小轴廉价算子、本就不在"撑爆 L1"那根轴。

#### 8.5.3 可执行性边界(真码 / stub)

| 件 | 可执行程度 | 真 / stub |
|---|---|---|
| 第一层(三场景 + 统一自测) | **直接 `python` 跑、数值全对** | 真:DTensor/placement、`@sum`/`@online_softmax` 两个 monoid、FFN A/B、Flash/Ring、嵌套、verifier |
| 第二层 ddf(`stream`/`cc.reduce`/`cc.allgather`/`ddf.ring`) | well-formed IR | `ddf.ring`/`slot_read` 是提议的新构造(Ring 唯一真改①);其余既有 |
| 第三层(核内 tile GEMM / pypto / 向量核) | 仿真码 / 随 CANN 编译 | `stream_k_epilogue_to_l1`/`online_softmax_flash`/`pl.*` 结构真;`DdfNotifyReady`/`DdfRingSend` 是 ddf↔运行时胶水,待接 |

#### 8.5.4 来源

- **真实库**:对接 CATLASS / AscendC 等价件(符号名示意、不逐字绑定)——attention 侧 = incremental-flash-attention、fused-infer-attention-score、flash-attention-score、block-sparse online-softmax epilogue(均为在线-softmax flash 类向量核);FFN 侧 = Stream-K 切 K split-k 内核 + epilogue、SwiGLU 向量核。pypto(pypto-lib)`models/deepseek/v4/decode_sparse_attn.py`(`qk_pv`+`merge_norm`=四个 operation)、`prefill_attention_hca.py`、`examples/intermediate/softmax.py`。
- **设计文档**:`wse_local_memory_programming_model.md` §2.1(thesis)、§2.2(online reduction monoid 退化↔满配)、§2.4(两根正交轴)、§3.3.4-3.3.8(reduction_state/matmul切分/放置传播/核间通信/规则8)、§4.4(FFN A/B)、§6.1(屋脊线翻面)、§6.4/§6.5(ring)、§6.8。
- **学界**:FlashAttention(2205.14135)、Ring Attention(2310.01889)、Striped/zig-zag(2311.09431)、Ulysses(2309.14509)、Cannon systolic(1969)、Roofline(Williams CACM 2009)。

> **收口**:L1 容量太小放不下什么,就沿哪根轴切什么——**权重过大→FFN 切权重(`sum` 退化态)、中间值过大→Flash 切 reduction 轴(`online_softmax` 满配态、容量内核零 `cc.*`)、输入过大→Ring/merge 树 切 seqlen 轴(同一满配态、分布外层 + 容量内核;decode 树 / prefill 环)**。三者共享 `map+reduction_state+placement+ddf 搬运` 一套机制,只在「切什么轴 / monoid 退化还是满配 / 部署在容量轴还是分布轴」三处取值不同,互为变体、连续无断层、各自零或极小增量。**就三类操作数的容量溢出而言,新编程界面完备**(数据依赖 dispatch 另属正交类,不在此命题内)。

---

## 9. 落到真实模型:DeepSeek V4 一层算子映射进三场景

> 把命题钉到一个真实模型:DeepSeek V4(`deepseekV4-config.json` / `deepseekV4-decode_128k_ascii_shapes.md` / pypto `models/deepseek/v4/`)。常量:hidden 7168、128 head×head_dim 512(rope 64/nope 448)、**MLA 单 KV 头(1 共享 512-d latent,`wkv` 单投影;config 无 `num_kv_heads` 键)**、q_lora 1536、o_lora 1024/o_groups 16、moe_inter 3072、**384 routed+1 shared top-6**、61 层(`compress_ratio` 128/4 交替)、indexer(`index_n_heads`64×`index_head_dim`128、`index_topk`1024)、稀疏 **top-1152 = `sliding_window`128 + 压缩/选中 1024**、HC 超连接 `hc_mult=4`(残差流 [1,1,4,7168])、`max_pos` 1M。

### 9.1 一层算子逐一归位(每个真实算子 → 哪个场景 / 装得下不切)

按 decode 一层算子流(shape map `Top-Level Decode Flow` + `Attention Common Operators`),逐个判"放不下什么 ⇒ 切哪轴 ⇒ 哪个场景":

| V4 真实算子 | 形状(`[out,in]` / 激活) | 放不下的是 | 场景 | 切法 | reduction_state | collective |
|---|---|---|---|---|---|---|
| `hc_pre/post`(超连接混合) | `hc_*_fn [24,28672]`、残差流 [1,1,4,7168] | —(装得下) | **不切**(repl) | recompute | — | — |
| RMSNorm(input/q/kv/ffn/post) | `[7168]`/`[1536]`/`[512]` | —(小,激活归约) | **不切**(repl-recompute) | (Σx² 本地) | — | — |
| `wq_a` q 低秩下投影 | `[1536,7168]` | 权重 | **场景一 FFN** | split-k | `sum` | 小 all-reduce(qr→repl) |
| `wq_b` ColumnParallel 上投影 | `[65536,1536]`→q[128,512] | 权重 | **场景一** | split-n | —(出 shard) | 无 + q all-gather→repl(KB) |
| `wkv` 当前 token KV 投影→latent | `[512,7168]`(3.7M,**小**) | —(小,装得下) | **不切(repl 默认)/ 可场景一** | repl 或 split-k | (split-k)`sum` | replica 免通信 / 或 tiny all-reduce(latent→repl) |
| RoPE(apply_rotary,rope 64 维) | q/k rope 段 | — | **不切**(逐元素) | — | — | — |
| **indexer 压缩+打分**(ratio=4 层) | 64 head×128,压缩块 32768→**topk 1024** | **中间值**(indexer 分数 over 众多压缩块) | **场景二 Flash** | 切块轴 + topk | `online_softmax`(LSE) | indexer reduce ⓪ |
| **稀疏注意力** attend top-1152 | q[128,512] × (window128 + 压缩/选中1024) | **中间值**(分数 over 长 KV)/ KV cache(输入) | **场景二(decode)/ 场景三(prefill)** | reduction 轴 Sk / seqlen S | `online_softmax`(+sink) | 段合并 reduce ① |
| attention-sink(加进 softmax 分母) | 标量 sink | — | 并入 `online_softmax` finalize | — | — | — |
| `wo_a`/`wo_b` 输出投影 RowParallel | `wo_a[16,1024,4096]`、`wo_b` | 权重 | **场景一** | split-k | `sum` | all-reduce ② |
| MoE `gate` | `[384,7168]` | 权重(小) | 场景一(repl router) | — | — | — |
| **MoE expert FFN**(top-6 + shared) | `w1/w3[3072,7168]` + `w2[7168,3072]` | 权重 | **场景一(典型,= §1)** | split-n + split-k | `sum` | all-reduce ③(k expert 折一次) |

### 9.2 三场景各收纳了 V4 的哪些算子

- **场景一 FFN(权重过大 ⇒ 切权重,`sum` 退化态)**:MoE expert FFN(**典型,= §1 的 3072/7168 真实形状**)+ **大投影**(`wq_b`/`wo_a`/`wo_b`,split-k/n → `sum` → `cc.reduce`/`gather`)+ HC 混合权重;**小投影**(`wq_a`/`wkv`/`gate`,3.7~11M)默认 **replicate 免通信**(或 split-k 出 tiny all-reduce、藏 S0 下)。V4 一层 3 处结构性 reduce 里 **2 处(②`wo_b`、③MoE)是场景一**。
- **场景二 Flash(中间值过大 ⇒ 切 reduction 轴,`online_softmax` 满配态)**:decode 稀疏注意力对**已选中**的 1152 块求 online-softmax(+ 跨 S-shard 段合并)+ **indexer 对压缩块打分的 LSE softmax**。**⚠️ 选择 ≠ 归约(P1,关键澄清)**:`online_softmax`/LSE 这部分(对**给定**块集求 monoid 归约)属场景二、可表达;但 **"选哪 top-1024 压缩块 / 哪 1152"的 topk SELECTION 是数据依赖 dispatch**——它决定下游 gather 的**地址集合**,**不是 online reduction monoid 能表达的对象,属 §8.5.2 排除的正交类(与 MoE token routing 同类)、不算进场景二**。即 indexer/稀疏注意力 = **正交 selection(out)+ 场景二 reduction(in)** 的复合,不能整块塞进场景二。**V4 特化**:`num_kv_heads=1` 单 latent ⇒ 无 head 可切(Ulysses 死路);稀疏 top-1152 ⇒ 每步 attended 小、但**选它的压缩 cache 大** ⇒ 真正的 reduction 在"段合并 ①"(跨 S-shard 的压缩 cache,= §3 merge 树)。真实核见 pypto `decode_sparse_attn.py`、`decode_attention_{swa,csa,hca}.py`(window+压缩+sink 几个 layer 变体)。
- **场景三 Ring(输入过大 ⇒ 切 seqlen 轴,同一满配态)**:prefill 长上下文稀疏注意力(Q/K/V 整条 prompt 大)+ **压缩 KV cache 本身过大**(ratio=4 一层 `[262272,512]≈268MB`)必须沿 S/压缩块 `shard<S>`。**诚实**:V4 reference 实现 prefill `gated on start_pos==0`、**无 chunked prefill、无 seq/context parallel** ⇒ Ring 是 **WSE 借 local DRAM 在片上自做 prefill 的方案**、不在 V4 reference 里(§5.5:WSE 比纯 SRAM 更该自做 prefill,不学 Cerebras 卸 prefill)。

### 9.3 不落三场景的算子:装得下 ⇒ 不切 ⇒ replicate-and-recompute

RMSNorm×N、RoPE、HC 超连接残差流 [1,1,4,7168]、sinkhorn 混合、residual add——**小权重 / 小激活装得下 L1 ⇒ `replicate`,花空闲 S1 冗余算(§2.4),不产生跨核 partial、不进三场景**。这恰好划清三场景的边界:**只有撑爆 L1 的操作数才触发切分;装得下的走 repl-recompute**(用空闲流水换关键路径,§2.4)。

### 9.4 每层 collective 计数(对齐 model.py `all_reduce`)+ WSE vs MP=8 分野

- **ratio=128 层 3 处**:① 注意力段合并(场景二/三)② `wo_b` 输出(场景一)③ MoE w2+expert(场景一);**ratio=4 层 4 处**(+⓪ indexer reduce,场景二)。全解析成 `repl` ⇒ **HC 残差流全程 repl、层间零通信**。小投影(qr/latent/q all-gather)KB 级、藏 S0 下、不在关键路径。
- **WSE vs MP=8 分野**:shape map 假设 MP=8(头并行、**KV 整份复制每 rank**)⇒ 每层只 ② 一次 all_reduce、无 ① 段合并。**WSE 256 核复制不起 128K 压缩 KV**(ratio=4 一层 268MB)⇒ 必须沿 S/压缩块 `shard<S>` ⇒ 多出 **① 段合并(场景二)+ q all-gather**。这就是"和 MP=8 分野最大"的含义:**WSE 把 KV 推向 `shard<S>`,注意力就从 MP=8 的"纯本地"变成本文场景二/三的 reduction**——三场景框架正是为这台机器(每核 local DRAM、必须 shard KV)而设。

### 9.5 三层 capstone:decode 一层从放置到三层 IR

> §9.1 已逐算子归位、§9.4 已数清每层 collective(ratio=128 三处 / ratio=4 四处),此处**不重复**;本节把**同一层**从 init 放置一路降到三层 IR 走通一遍——重点是 §9.4 那几处 collective **不是用户写的、全由放置传播 derive**:展示 **MLA 注意力侧两处 `cc.reduce`(⓪ indexer index-head 归约 + ① online-softmax 段合并)+ FFN down 一处 `cc.reduce`(③)** 怎么从一份 placement 注解推出来。逐算子表见 §9.1,这里只补端到端三层分解。

**第〇步 · init / 放置(根决策,WSE 256 核 ≠ shape map MP=8)**:一条 placement 注解定全层,partial 与 collective 由它推出(§9.4 的 WSE-vs-MP=8 分野即源于此):

```mlir
ddf.placement @v4_decode_layer {                 // 256 核、每核 L1 + 私有 local DRAM、无 global mem
  weights         : shard           @ldram        // wq_b/wo_b/expert w1/w3/w2/indexer.wq_b——巨大,weight-stationary
  kv_compress_idx : shard<S/block>  @ldram        // 注意力 window/压缩 KV 沿 S(压缩块)切——256 核复制不起 268MB(indexer 小 cache 例外:repl、按 index-head 切,见 ⓪)
  small_w_norm_hc : repl            @l1           // norm/HC/gate/小投影,复制免通信
  activation      : repl            @l1           // HC 残差流[1,1,4,7168]+各激活,钉 L1 不 spill
}
// 推论:kv_compress_idx 取 shard<S> ⇒ 注意力从 MP=8 的"纯本地"变成场景二/三的跨核归约(① 段合并);
//       wo_b/w2 收缩轴 shard ⇒ partial<hidden> → ②③ all-reduce;indexer 64 index-head shard ⇒ ⓪(仅 ratio=4)。
```

**第一步 · 第一层 DSL(用户只写 placement,collective 不出现)**——一层结构按 Block.forward,残差流全程 `repl`:

```python
x   = wse.hc_pre_attn(block_in); x = wse.rmsnorm(x, w.attn_norm)          # repl,零通信
q   = wse.rope(wse.matmul(wse.rmsnorm(wse.matmul(x, w.wq_a)@shard("k"),   # 段一 Q 投影(§1 场景一式 split-k/n);qr→repl
                          w.q_norm), w.wq_b)@shard("n"))                  # split-n→shard<head>,末端 q all-gather→repl
kvt = wse.rope(wse.rmsnorm(wse.matmul(x, w.wkv), w.kv_norm))              # 当前 token KV:单 wkv[512,7168]→512-d latent(MLA 1 头)→写 kv.win@shard("S")
kvc = wse.compress(x, w.wkv_c, w.wgate)                                   # Compressor 门控池化 ratio 块→压缩 KV→写 kv.cmp@shard("S")(有压缩的层)
sel = wse.indexer_topk(x, kv.idx_cache@repl)                    # ⓪ ratio=4:index-head 归约 + topk1024(见下)
o   = wse.sparse_attn(q, kv.win@shard("S"), kv.cmp@shard("S"), sel,       # ① online-softmax over top-1152 + 段合并
                      sink=w.attn_sink)                                   # KV shard<S> ⇒ 各核本核选中行
a   = wse.matmul(o, w.wo_b)@shard("k")                                    # ② 输出投影 RowParallel→partial→all-reduce
x   = wse.hc_post_attn(a)                                                 # repl
h   = wse.moe(wse.rmsnorm(wse.hc_pre_ffn(x), w.ffn_norm), w.gate,         # gate 选 6 routed + 1 shared
              experts, route_w)                                          # ③ expert FFN:段二(= §1 场景一)
block_out = wse.hc_post_ffn(h)                                            # repl → 下一层
```

**第二步 · 第二层 ddf IR**——投影段(段一 Q 投影 = §1 场景一式)与 expert FFN(段二 = §1 场景一 / §1.4 `sum` 退化态)**不重复**,这里只展开**注意力侧两处 `cc.reduce` + FFN down 一处**怎么从放置 derive:

```mlir
// ⓪ indexer 打分(仅 ratio=4):64 index-head shard(wq_b ColumnParallel)+ idx_cache repl ⇒ 沿 index-head 跨核 sum
%sc_p = ddf.stream axis=block(32768) {                       // 沿压缩块流(容量 streaming,§2)
          %s = ddf.k.indexer_score %x, (dram_to_l1 %idxw[:,%i]) }   // 本核 index-head 段的打分 → partial<S/4 块>(≈32768@128k;沿 index-head 待归约)
%score = ddf.cc.reduce %sc_p, @sum, out=repl                 // ⓪ index-head 归约(= model.py all_reduce);repl 后 topk1024
// 注:topk 选块 = 数据依赖 dispatch(§9.2 正交 selection),不在 monoid 内;⓪ 只归约"给定块集"的分数。

// ① 稀疏注意力:KV shard<S> ⇒ 各核 online-softmax 本核选中行 → 段合并(= 场景二容量内核 + §3 merge 树外层)
%st  = ddf.reduce.init @online_softmax                       // (m,l,acc) 恒定大小、L1 驻留
ddf.stream axis=Skv_local {                                  // 本核选中行(window+压缩,top-1152 的本核段)
^seg(%kvb):
   %st = ddf.reduce.update @online_softmax, %st, (%q, %kvb), %scale }   // = §2.4 同一 update;+sink 进 finalize
%o_loc = ddf.reduce.finalize @online_softmax, %st            // 本核 per-core (m,l,acc) → 本核 O 段
%o     = ddf.cc.reduce %o_loc, @online_softmax, out=repl     // ① 段合并:跨 S-shard merge 树(decode 默认归约,§3)
//   ↑ 与 ② / ③ 的 @sum reduce 是同一分布-reduction 机制、同一 notify 树,只换 merge 函数(rescale vs 加)。

// ② 输出投影 wo_b RowParallel:收缩 o_groups×o_lora 轴(16×1024=16384)shard ⇒ partial → all-reduce(= §1.4 A 同构)
%ap = ddf.stream axis=k { %ap = ddf.k.matmul %o, (dram_to_l1 %wo_b[%i,:]), acc=%ap }   // split-k → partial<7168>
%a  = ddf.cc.reduce %ap, @sum, out=repl                      // ② all-reduce → repl(hc_post_attn 吃 repl)

// ③ expert FFN down(段二 = §1 场景一 / §1.4):w2 split-k → partial,多个选中专家(+shared)partial 累加共用一次 reduce
%hp = ddf.l1.alloc [7168], f32
ddf.foreach %e in route6_plus_shared {                       // top-6 routed + 1 shared 累进同一 partial
  ddf.stream axis=inter { %hp = ddf.k.matmul (swiglu %ex,%w1,%w3,%e), (dram_to_l1 %w2[%i,:]),
                                  acc=%hp, scale=%route_w[%e] } }       // SwiGLU stream<inter> 不落地
%h  = ddf.cc.reduce %hp, @sum, out=repl                      // ③ all-reduce(含专家加权和)→ repl
```

**第三步 · 第三层 tile IR(每处 collective 落硅 → 单核 kernel + 收发 hook)**:

| 第二层 op | 第三层(核内 tile GEMM / 向量核 / runtime ABI) |
|---|---|
| ⓪/②/③ `cc.reduce @sum` | split-k 段:`stream_k_matmul`+`stream_k_epilogue`,跨块 partial 归约从 GM workspace 迁到 `cc.reduce`;collective 本身 = `DdfHwReduce`(NoC notify 树、`O(log K)`)、**到第三层作为 op 消失** |
| ① `cc.reduce @online_softmax` | per-core 内核 = `online_softmax_flash`(running-max rescale,对照 §2.4 第三层);段合并 = 同 notify 树但 merge 函数带 rescale;sink 进 finalize 分母 |
| indexer score / swiglu / rmsnorm | `block_mmad`(L1 tile + L0 ping-pong)+ 向量核(SwiGLU 向量核 / RMSNorm 向量核),全 tile 核内、无跨核 DMA copy |

**一句话**:整层四处结构性 reduce 全是**一份 placement 注解(KV `shard<S>` + 收缩轴 `shard`)推出的 partial 的消解**——③② 是 `sum` 退化态(场景一)、① 是 `online_softmax` 满配态(场景二容量内核 + §3 merge 树外层)、⓪ 是 index-head 上的 `sum`;三流水(§1.4)下 `cc.reduce`=S2 全藏进下段 S0 权重流,HC 残差流全程 `repl`、层间零通信。**用户从未手写 `reduce/allgather`,只标了张量住哪、怎么切(§9.4 的 WSE-vs-MP=8 分野即此放置之果)。**

---

> **一句话**:DeepSeek V4 一层算子的**容量维度**全部落进三场景或"装得下不切"——投影 + MoE = 场景一(权重),稀疏注意力/indexer 的 **online-softmax/LSE 归约** = 场景二(decode 中间值)/ 场景三(prefill 输入;长 KV decode 走 merge 树),RMSNorm/RoPE/HC = 不切(repl)。**而稀疏注意力/indexer 的 topk 选择、MoE 的 expert routing 是正交的数据依赖 dispatch(§8.5.2 排除,非"切轴")**。**裁决:就"什么撑爆 L1"(三类操作数容量溢出)而言无第四类、框架闭合;数据依赖 selection/dispatch 是另一根正交轴,本命题不覆盖**。

---

## 附录 A · `attend` 作为 desugar 明示的便利糖(非一等原语)

阶段一从第一层撤掉了 `wse.attend` 大动词(准入判据 §0.5:组合算子由用户组合;§2.3/§3.3 已改用 `score`/`mask`/`reduction_state`/`movement` 四件展开)。"一行 punch" 的便利可作 **desugar 明示的糖**保留——它不承重,只把那套展开 wrap 一下,**且必须展示 desugar 成什么**:

```python
def attend(q, k, v, *, reduce, schedule, score=score_dot, mask=None, **opts):   # 便利糖,非核心原语
    mono = wse._reg[reduce]                                                     # 注册的 reduction_state(§2.3)
    feed = {"stream": wse.stream, "ring": wse.ring, "tree": "reduce_tree"}[schedule]   # movement 选择(§0.4)
    # desugar = movement(feed) 供 KV + score/mask 作 map + mono 作 reduction;
    #   逐块就是 attn_step:logits = mask(score(q, kt)); st = mono.update(st, logits, vt)
    #   —— 正文 §2.3(Flash)/ §3.3(Ring)展示的那段展开,字面就是这里 wrap 的东西。
    ...
```

**为什么留糖、但不作正文主表达**:正文用展开版(它**才**证明"attention 不是例外、只是四件组合",§0.5 准入判据);`attend` 退到此附录,标注 **convenience wrapper、非一等原语**,附 desugar。一行 punch 留着,但它现在是被展开版**支撑**的结论、而非掩盖关键路径的入口——`Flash ⊂ Ring` 从"信一个 schedule flag"变成"看见同一段 `attn_step`"(§3.5 / §6.2),证明强度反而上升。

