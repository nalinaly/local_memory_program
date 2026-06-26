# 三种切分场景的可执行推导 —— L1 放不下什么就切什么;兼证编程界面完备性

> **一句话**:L1 SRAM 是硬约束。**某类操作数撑爆 L1,就沿某根轴切分 + 用 `map + reduction_state` 消解**。三类操作数 → 三个场景,本文各做"业务溢出 → 切哪根轴 → 三层编程界面"的**可执行**推导,并整合证明:**同一套界面机制覆盖全部三类溢出**。
> - **场景一 FFN(权重过大)**:weight-stationary 但单核装不下整块权重 ⇒ 切权重——沿收缩轴 k(`split-k`→`partial`→`cc.reduce`)或输出轴 n(`split-n`→`shard`→`gather`);reduction_state = **`sum` 退化态**。
> - **场景二 Flash(中间值过大)**:对长 KV 的中间分数 `S=QKᵀ`[M,Sk] 装不下 ⇒ 切 **reduction 轴 Sk**、online-softmax 流式不 materialize;reduction_state = **`online_softmax` 满配态**,§2.4 **容量 streaming 轴纯态**。
> - **场景三 Ring / merge 树(输入过大)**:Q/K/V(或长 KV cache)装不下单核 ⇒ 切 **seqlen 轴 S** 到多核、跨核合并 per-core 状态;reduction_state = **同一 `online_softmax` 满配态**,§2.4 **分布 reduction 轴(外层)+ 容量内核(每核仍跑 Flash)**;两 topology:**merge 树(decode,query 复制)/ ring(prefill,Q&KV shard)**。
>
> **完备性命题**:三场景共享 `map + reduction_state(online reduction monoid)+ placement + ddf 搬运`,**只在三处取值不同**——① 切什么张量的什么轴;② monoid 是 `sum` 退化态还是 `online_softmax` 满配态;③ 部署在**容量轴**(核内流)还是**分布轴**(核间搬)。**没有第四种"什么撑爆 L1",也没有谁需要第三种抽象**(FFN 零新原语、Flash 零新原语、Ring 仅 `ddf.ring`+verifier 补丁,皆既有原语组合)⇒ 界面对"三类操作数溢出 × 两根部署轴"张成的空间完备。
>
> **诚实边界**:完备性**只就上述空间 + monoid-可表达的归约**而言;**不**覆盖数据依赖的动态 dispatch(MoE top-k、稀疏选块)——正交第三类(控制流,非归约切轴),§4.5 已声明"机制已定、一期不下硅"。
>
> **可执行标准**:第一层能直接 `python` 跑、三场景数值各 == 参考(FFN A==B==朴素ref、Flash/Ring==dense);第二层 well-formed ddf MLIR;第三层**仿真实库**(AscendC Cmct Stream-K / `SoftmaxFlashV2` @ ops-transformer、pypto `pl.*` @ pypto-lib);Ring verifier 是能跑的检查器。**本文吸纳并取代 `ffn-opus-code.md` 与 `flash-ring-two-axes-opus-code.md`**。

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
| **屋脊线** | **S0**(权重 stream) | **S0**(KV stream) | **max(S1,S2)**(prefill S0 被复用摊薄,§6.1;非单 S2) |
| **典型 regime** | decode 默认(纯权重) | decode + 长 kv_cache | prefill(长 seq) |
| **落界面的新增** | 零新原语 | 零新原语 | `ddf.ring`+verifier 补丁 |

> 这三场景落到一个真实模型(DeepSeek V4 一层)的**逐算子映射**见 **§7**(每个真实算子归哪个场景 / 哪些装得下不切)。

### 0.2 同一套机制,只三处取值不同

三场景跑的是**同一套** `map(本地产出,可能是 partial)+ reduction_state(消解)+ placement(shard/replicate/partial)+ ddf 搬运`(§2.1 thesis)。差异只在:

1. **切什么轴**:FFN 切权重的 k/n;Flash 切分数的 reduction 轴 Sk;Ring 切输入的 seqlen S。**判据归属不同**:权重/输入的切分由 **placement** 决定(切存储 `shard`),中间值的切分由 **容量/cost-model** 决定(切流式 `update`)。
2. **monoid 退化↔满配谱**(§2.2):**`sum` 是退化态**(`update`=核内累加、`merge`=两两加、**`finalize`=无**),FFN split-k 的归约;**`online_softmax` 是满配态**(`update`/`merge` 带 running-max rescale、`finalize`=`acc/l`),Flash/Ring 的归约。**同一 online reduction monoid,FFN 在退化端、attention 在满配端**——本文第一层把两者都 `@wse.reduction_state(...)` 注册进同一个 `wse`,§4.3 实测同时跑。
3. **部署在哪根轴**(§2.4):**容量 streaming**(核内沿一根轴流式 `update`,数据不动,藏 S0)vs **分布 reduction**(归约轴 shard 到多核产 `partial`,`merge` 上树/环搬,藏 S2)。FFN 主要在分布轴(权重 shard)+ 核内 inter 流式;Flash 纯容量轴;Ring 纯分布轴。

### 0.3 完备性命题 + 证法骨架

**命题**:界面原语集 `{ map + reduction_state(online reduction monoid)+ placement + ddf 搬运(stream/notify 树/ring) }` 足以表达**三类操作数溢出 × 两根部署轴**的全部组合,无需任何第三种抽象。

**证法**(构造 + 归约):
1. **操作数只有三类**(输入/权重/中间值)——撑爆 L1 的对象基底封闭;**部署轴只有两根**(容量/分布,§2.4 正交)。
2. **三场景各构造性占据一类溢出**,且各落进既有机制:FFN(权重→分布 reduction,`sum`)、Flash(中间值→容量 streaming,`online_softmax`)、Ring(输入→分布 reduction,`online_softmax`)。
3. **无需第三抽象**(逐场景见 §1.6/§2.6/§3.6):FFN/Flash 落界面**零新原语**;Ring 只加 `ddf.ring`+verifier 补丁,二者**本身是既有 `write_notify`/`on_arrive`/`update`+DFS 的组合**。
4. **同一 monoid 跨场景**(§4.1/§4.3 实测):`sum`(FFN)与 `online_softmax`(Flash/Ring)是同一 online reduction monoid 的退化↔满配两端;`Flash ⊂ Ring`(P=1 退化,§4.2);FFN 的 `split-k→partial→cc.reduce` 与 attention 的跨核 online-merge 是**同一个"分布 reduction"**(只 merge 不同)。
5. **诚实边界**:数据依赖动态 dispatch 正交、不在内(§4.5)。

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

下面 `wse` 后端**三场景共用**(§4.3 一次自测全验);`@` 重载成"挂 placement 注解",`placement` 不改数值(§3.2)。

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
    def __matmul__(self, p):                              # 复用 @ 做"挂 placement 注解"(faithful to §4.4.2)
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
    # --- attention map+reduce(场景二/三用):打分折进注册的 reduction_state、沿 over 归约;schedule 决定部署 ---
    def attend(self, q, k, v, reduce, over, schedule, causal=False, P=1, kv_tile=None):
        mono = self._reg[reduce]; Q,K,V = q.data, k.data, v.data
        M,d = Q.shape; dv = V.shape[1]; Sk = K.shape[0]; scale = 1.0/np.sqrt(d)
        if schedule == "stream":                          # Flash:单核沿 over(Skv)容量流式(= ddf.stream)
            tile = kv_tile or Sk; st = mono.init(M,dv)
            for j in range(0,Sk,tile):
                ke = min(j+tile,Sk); mask = (np.arange(j,ke)[None,:] > np.arange(M)[:,None]) if causal else None
                st = mono.update(st, Q, K[j:ke], V[j:ke], scale, mask)
            return DTensor(mono.finalize(st), q.placement)
        if schedule == "ring":                            # Ring:Q&KV 沿 S 分片、KV 环流 P 轮(= ddf.ring)
            qr = np.array_split(np.arange(M),P); kr = np.array_split(np.arange(Sk),P); O = np.zeros((M,dv))
            for c in range(P):
                qi = qr[c]; st = mono.init(len(qi),dv)
                for r in range(P):
                    j = (c-r)%P; ki = kr[j]; mask = (ki[None,:] > qi[:,None]) if causal else None
                    st = mono.update(st, Q[qi], K[ki], V[ki], scale, mask)
                O[qi] = mono.finalize(st)
            return DTensor(O, q.placement)
        raise ValueError(schedule)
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

**② prefill(变体):S2 大、藏不进 S0 ⇒ 才切碎、与消费者叠。** M 个 token 时权重被复用(reuse=M,§6.1 屋脊线翻面)⇒ S0 摊薄、S2(gather M×h)涨上关键路径 ⇒ 把 gather 沿 **inter** 切片作流式源、down-proj 逐片 fold(到达即算),或用 ring-forward(带宽最优):

```mlir
// 策略 B · prefill 变体(仅当 S2 上关键路径):cc.allgather 沿 inter 切片作流式源,down-proj 逐片 fold ⇒ S2∥S0∥S1 与消费者叠。
%hstream = ddf.cc.allgather %h { async } : stream<slice : inter>   // 沿 inter 切片(feature 轴;allgather 无归约⇒可切,Q13)
%y = ddf.stream over=%hstream, carry=ddf.zero : shard<hidden>@l1 {
^slice(%hs, %acc): %w2s = ddf.move.dram_to_l1 %w2[hidden, inter[%slice]]
                   ddf.yield ddf.k.matmul %hs, %w2s { acc=%acc } }   // 收一片即算一片 + 载对应 w2
```

**lowering + 第三层**:**collective 落硅由 cost model 按 regime 选**——decode = **bulk 硬件 collective**(`DdfHwAllgather`,映射 NoC multicast 引擎、藏 S0 下;**硬化 NoC 在此最值**:O(log P) 做掉小而延迟敏感的 gather、还把 PE 解放去啃权重流);prefill = **tiled/ring**(`DdfRingSend/Wait` 最近邻带宽最优,或广播形才 tiled-HW)。两者都是 **runtime ABI hook、非 tile 指令** ⇒ **到第三层 `allgather` 作为 op 消失**,只剩单核 `BlockMmad`(本片 × 本核 w2 列)+ 收发 hook(§3.4"第三层永远单核")。**L2 不变**:都是一个 `cc.allgather { async }`,bulk-vs-tiled 是 lowering 的事。 **source-tag(prefill 必需)**:prefill 的 per-segment 收发**不是裸 counter**——down-proj 要按到达的 inter 段 `j` 去配 `w2[hidden, inter_j]`(上面 `^slice(%hs,%acc)` 的 `%slice` 就是这个段标签),所以底层 notify 必须带 `(src_id, seg_id, epoch)`:counter 只数"来了几个"、给不出"哪段",而按源配权重必须知道是哪段;`epoch` 防 persistent kernel 跨 token 复用 slot 时旧 notify 污染新轮。完整四点(source-tag / fold contract / ring 投递 / bitwise)见设计文档 §3.3.7「数据驱动 allgather」。

**对照 A**:A=末端 `cc.reduce`、B=前端 `cc.allgather`,**decode 下两者都藏进 S0**(A 藏下段 S0、B 藏 w2 加载 S0)、都不切;**prefill 下两者才上关键路径**,切自由轴软流水(A reduce-scatter chunk、B gather slice / ring)。**decode 默认仍是 A**(1 次 collective、搬小结果 7168;B 要 2 次)。**B↔Ring 同构是 prefill 变体的事**(都 ring-forward 流式、只 monoid `@sum`↔`@online_softmax`,§4.2)。

### 1.5 第三层 · tile IR(`BlockMmad` / `KernelMatmulStreamK`+自定义 epilogue / SwiGLU)

第三层永远单核、降现成核内 tile 库(§3.4),不新造。三层分工的例证:Stream-K 的跨块 partial 合并,普通设备走 `workspaceGlobal_`(全局内存);**WSE 无全局内存 ⇒ partial 落点原地迁到 L1 + 触发第二层 `cc.reduce` 的 ddf counter**。

```cpp
// w1/w3(split-n):Cmct BlockMmad,无跨块 partial,直接出本核 inter 段。
// w2(split-k):KernelMatmulStreamK + 自定义 epilogue —— partial 从 workspace 迁到 L1、触发跨核 reduce。
template <class ProblemShape, class ElementAcc>
struct BlockEpilogueStreamKToL1 {                         // 取代 ops-nn 写 GlobalTensor workspace 的 BlockEpilogueStreamK
    static constexpr uint32_t FINAL_ACCUMULATION = 3;
    __aicore__ inline void operator()(
        AscendC::LocalTensor<ElementAcc> ypL1,           // ★ L1 partial 累加器(取代 GlobalTensor workspace)
        AscendC::LocalTensor<ElementAcc> blockAcc, uint32_t unitflag, DdfCounter ddfCtr) {
        AscendC::Add(ypL1, ypL1, blockAcc, ProblemShape::N);          // 核内跨 K-block 累加
        if (unitflag == FINAL_ACCUMULATION) DdfNotifyReady(ddfCtr);   // ★ 整段 k 完 → 触发 cc.reduce 的 leaf write_notify
    }
};
// SwiGLU 降 AscendC 向量 kernel(对照 activation/swi_glu/op_kernel/arch35/swi_glu_bf16.hpp):clamp Min/Max + silu(Muls→Exp→sigmoid→Mul) + ×up + ×route_w。
// 策略 B 的第三层(随 regime,L2 同一 cc.allgather):decode = w2 BlockMmad + bulk DdfHwAllgather(NoC collective 引擎、藏 w2 加载 S0 下);prefill = DdfRingSend/DdfRingWait 环编排(= §3.5 Ring 同款,写槽≠算槽:S2 发段∥收段、S0 载 w2、S1 累加);w1/w3+SwiGLU 两 regime 逐字共用。
```

**核内双缓冲(S0:权重流)**:w1/w3/w2 的 `local_dram→L1` tile 搬运走同款 `TQue<·,BUFFER_NUM=2>` ping-pong(对照主文档 §4.4.2 真码 `TQue<VECIN,2> inQueueA/inQueueB`)——MTE 载第 i+1 个权重 tile(**S0**)∥ Cube 算第 i 个(**S1**)。FFN 的 S0 就是权重流(场景一 = 权重过大),双缓冲是它打满 S0 屋脊线的关键;Stream-K 切 K 的 `L0 ping-pong`(§3.4)是同一纪律落在 L0C 累加器上。完整 ping-pong 写法见 §2.5(`BUFFER_NUM=2` + `CopyIn`/`Compute` 生产-消费)。

### 1.6 A/B 抉择 + 完备性小结(场景一)

**decode 默认 A**(1 次 collective:reduce 搬小结果 7168;B 要 gather h 3072 + 可选尾端 gather = 2 次)。**B 的价值 = 显形 allgather 的并发范式**(send-as-produced + 到达即算),与 Ring 的 send-as-produced 环同范式(§4.2)。**完备性**:FFN 落三层界面**零新原语**——`sum` 退化态 monoid + `shard`/`partial` placement + `cc.reduce`/`cc.allgather`(既有);权重溢出这类需求,既有抽象原样覆盖。

---

## 2. 场景二 · Flash:中间值过大 ⇒ 切 reduction 轴(`online_softmax` 满配态)

### 2.1 业务场景:decode + 长 kv_cache,M=1

decode 每步 1 个 query token,要 attend 整条 KV cache(`Sk` 可达 128K~1M)。MLA 下 `num_kv_heads=1`,单 token 的 128 个 query head 都 attend 同一 latent ⇒ 归约对象是分数阵 `[M,Sk]`(M=128)。**本场景聚焦"中间分数 `[M,Sk]` 装不下核内"这一容量子问题** ⇒ 切 reduction 轴、online-softmax 流式——这是 **per-core 内核,零 `cc.*`**。

> **边界澄清(P0,呼应基准 §6.4 / 本文 §3 与 §7)**:长 KV cache 本身也溢出单核,**真实 decode 把 KV `shard<S>` 跨核** ⇒ 每核跑本 Flash 内核出 per-core 状态 `(m,l,acc)`,再跨核 **merge 树**(`cc.reduce @online_softmax`,decode 默认归约,基准 §3.3.7/§6.4)合并——那一步属 **§3"输入过大"(分布合并的 decode-树 变体)**,即 §7 的"段合并 reduce ①"。**所以"零 `cc.*`"是 Flash 内核的性质,不是整条分布式 decode attention 的性质**:§2 只推 per-core 容量内核,KV-shard 的跨核合并见 §3(与 prefill ring 同构、只换 topology)。

### 2.2 溢出推导:为什么切 reduction 轴 + 为什么是满配态 monoid

**(a) 中间 buffer 多大**(`[M,Sk]` fp32 = `M·Sk·4B`;UB≈192KB、L1 取 2MB 示意):M=1 时 Sk=128K→0.5MB(溢 UB)、Sk=1M→4MB(溢 L1);MLA M=128 时 Sk=128K→64MB 全面溢出 ⇒ 必须沿 Sk 分块、不 materialize 整条。

**(b) 为什么需要满配态(running rescale)**:softmax 分母要看完整 Sk,切块后每块 `exp` 要减全局 max ⇒ 维护恒定大小 `state=(m,l,acc)`,每来一块按新 max rescale 既往状态(`c=exp(m_old−m_new)`)。**`sum` 退化态不够**(它无 rescale、无 finalize);attention 要 `online_softmax` **满配态**——这正是 §0.2 monoid 谱系的满配端。

### 2.3 第一层 · WSE 用户 DSL(裸 numpy 参考 + DTensor/reduction_state 表达)

**关键**:注意力在 WSE DSL 里**写不成** `matmul→softmax→matmul`(那会 materialize §2.2 的 `[M,Sk]`);**唯一合法表达 = 把 map(打分)折进注册的 `online_softmax` reduction_state、沿 S 归约**——DSL 层就把"切 reduction 轴"逼出来,这是 online-softmax 必须是满配态 reduction_state 的根。**裸 numpy 参考保留**作 ground truth。

```python
NEG = -1.0e30
# ---------- (a) 裸 numpy 参考(online-softmax monoid 的四个 operation + dense + flash/ring 裸循环)----------
def os_init(M, dv): return dict(m=np.full((M,1),NEG), l=np.zeros((M,1)), acc=np.zeros((M,dv)))
def os_update(st, Qb, Kb, Vb, scale, mask=None):       # update operation:map 打分 + 在线 rescale(容量轴流式)
    s = (Qb @ Kb.T) * scale
    if mask is not None: s = np.where(mask, NEG, s)
    m_new = np.maximum(st['m'], s.max(-1, keepdims=True))
    safe = m_new > (NEG/2); m_sfe = np.where(safe, m_new, 0.0)
    p = np.exp(s - m_sfe); c = np.exp(np.where(safe, st['m'], 0.0) - m_sfe)   # c = 旧状态 rescale 系数
    return dict(m=np.where(safe, m_new, st['m']), l=st['l']*c + p.sum(-1,keepdims=True), acc=st['acc']*c + p@Vb)
def os_merge(a, b):                                    # merge operation:合两段独立 state(分布轴:跨核/跨轮)
    m = np.maximum(a['m'], b['m']); safe = m > (NEG/2); ms = np.where(safe, m, 0.0)
    ca = np.exp(np.where(safe,a['m'],0.0)-ms); cb = np.exp(np.where(safe,b['m'],0.0)-ms)
    return dict(m=m, l=a['l']*ca+b['l']*cb, acc=a['acc']*ca+b['acc']*cb)
def os_finalize(st): return st['acc'] / np.maximum(st['l'], 1e-30)   # finalize operation:O = acc / l(满配态独有)
def dense_attn(Q,K,V,causal=False):
    s = (Q@K.T)/np.sqrt(Q.shape[1])
    if causal: s = np.where(np.arange(K.shape[0])[None,:] > np.arange(Q.shape[0])[:,None], NEG, s)
    s = s - s.max(-1,keepdims=True); p = np.exp(s); p /= p.sum(-1,keepdims=True); return p@V
def flash_ref(Q,K,V,kv_tile,causal=False):             # 裸 flash:单核沿 Sk 流式,直接调四个 operation
    M,d = Q.shape; dv = V.shape[1]; Sk = K.shape[0]; scale = 1.0/np.sqrt(d); st = os_init(M,dv)
    for j in range(0,Sk,kv_tile):
        ke = min(j+kv_tile,Sk); mask = (np.arange(j,ke)[None,:] > np.arange(M)[:,None]) if causal else None
        st = os_update(st, Q, K[j:ke], V[j:ke], scale, mask)
    return os_finalize(st)

# ---------- (b) WSE DSL:注册 online_softmax 满配态 + Flash 表达 ----------
@wse.reduction_state("online_softmax")                 # 满配态;四个 operation = (a) 的裸参考;与 @sum 退化态并列
class OnlineSoftmax:
    associative = True; commutative = True   # 代数语义允许乱序 merge;bitwise 确定性靠编译器固定 reduce 树/环 merge 序 + 每段顺序(P3,非靠任意 arrival-order 直接 merge)
    init = staticmethod(os_init);  update = staticmethod(os_update)
    merge = staticmethod(os_merge); finalize = staticmethod(os_finalize)

def flash_attention(Q, K, V, kv_tile, causal=False):   # Flash:KV shard<S>、Q repl、schedule=stream
    q = wse.tensor(Q, wse.replicate())
    k = wse.tensor(K, wse.shard("S"), storage="ldram"); v = wse.tensor(V, wse.shard("S"), storage="ldram")
    return wse.attend(q, k, v, reduce="online_softmax", over="Skv",
                      schedule="stream", causal=causal, kv_tile=kv_tile).data
```

### 2.4 第二层 · ddf IR(`ddf.stream` + `reduce.update`,**零 `cc.*`**)

**`wse.attend` → ddf lowering 对照**(第一层一个 `schedule` 注解,在第二层长成两套拓扑;两列只差最后三行):

| 第一层 DSL | `schedule="stream"`(Flash,本节) | `schedule="ring"`(Ring,§3.4) |
|---|---|---|
| `wse.tensor(Q,…)` | `replicate()` → `repl,l1` | `shard("S")` → `shard<0:S>,l1` |
| `wse.tensor(K/V, shard("S"),"ldram")` | `shard<0:S>,ldram` | 同左 |
| `reduce="online_softmax"` | `ddf.reduce.{init,update,finalize}@online_softmax` | **同左,一字不改** |
| **`schedule=`(唯一分叉)** | **`ddf.stream axis=Skv { reduce.update }`** | **`ddf.ring axis=core rounds=P slots=2 { reduce.update }`** |
| 流水 / collective | `counter`+`wait` 盯 KV load(**S0**),**无 `cc.*`** | `nbr_ctr`/`my_ctr` 环邻(**S2**)+ 双缓冲 |
| verifier | 无环 trivially | 折叠环 → 按轮展开放行(§3.4) |

```mlir
ddf.kernel.persistent @flash_decode(%Q:repl@l1, %K/%V:shard<0:S>@ldram) -> (repl@l1) {
  %st0 = ddf.reduce.init @online_softmax                 // (m,l,acc) 恒定大小、L1 驻留(§6.1 唯一留存的铁律)
  %st = ddf.stream axis=Skv, tiles=%nblk, carry=%st0 {   // 沿 reduction 轴(Sk)流式(§2.4 容量行)
  ^blk(%j, %s):
      %Kb,%Vb = ddf.move.dram_to_l1 %K[%j]/%V[%j]         // S0:KV 块流入(双缓冲)
      %s1 = ddf.reduce.update @online_softmax, %s, (%Q,%Kb,%Vb), %scale   // S1:在线 m/l/acc 更新
      ddf.yield %s1
  }
  %O = ddf.reduce.finalize @online_softmax, %st          // O = acc / l
  ddf.return %O
}
// ★ 完备性证据(零新原语):整核【没有一条 cc.*】—— 容量轴纯态、数据不动(对照 softmax_v2 单核 recompute)。
```

### 2.5 第三层 · tile IR(pypto 面 + AscendC 面,仿真实 flashattention)

第三层永远单核,**两面都把「buffer 切分(KV 沿 Sk 分块流式=切 reduction 轴)+ online-softmax(running rescale)」摆明面**。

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

```cpp
// AscendC 面(仿 fia_block_vec_nonquant_mla.h):①buffer 切分(for loop 沿 Sk 流块,分数只存 [M,Skb])②online-softmax(running max/sum 显式 in→out + 累加器 rescale)。
for (uint32_t loop = 0; loop < info.sInnerLoops; ++loop) {       // ①切 reduction 轴
    CopyKvBlockGm2L1(Kc, Vc, loop);  BlockMmad(sUb, Q, Kb, true);  Muls(sUb, sUb, scale);
    SoftmaxFlashV2<T,true,true,false,false,CFG>(sUb, sumUb[cur], maxUb[cur], sUb, expUb[cur],
                   first?defSum:sumUb[prev], first?defMax:maxUb[prev], tmp, t, srcShape);   // ②在线 m/l
    RescaleAccByExp(accUb, expUb[cur]);  BlockMmad(accUb, sUb, Vb, /*acc=*/true);            // acc rescale + PV
}   // 不藏在库里的开手写版见 block_epilogue_online_softmax.hpp(BlockReduceMax→gm, dm=exp(Δgm), BlockReduceSum→gl)。
```

**核内双缓冲(S0∥S1)摊开 = §4.4 通则在单核的落地**(上面 `CopyKvBlockGm2L1` / `pl.pipeline(stage=2)` 一句话的展开;对照真码 `attention/attention_update/op_kernel/decode_update.h` 的 `BUFFER_NUM=2` + `Process(){CopyIn;Compute;CopyOut}`):

```cpp
// AscendC:双缓冲 = TQue 深度 2 + CopyIn(产)/Compute(耗) 分段;框架据深度自动让 CopyIn(j+1) 叠 Compute(j)
static constexpr uint32_t BUFFER_NUM = 2;                          // ★ 深度 2 = ping-pong(decode_update.h 同款)
TQue<TPosition::A1, BUFFER_NUM> inQueueK, inQueueV;                // KV 块 L1 入队(MTE→L1,喂 Cube)
pipe.InitBuffer(inQueueK, BUFFER_NUM, KV_TILE*d*sizeof(T));  pipe.InitBuffer(inQueueV, BUFFER_NUM, KV_TILE*dv*sizeof(T));
__aicore__ inline void Process() {
    for (uint32_t j = 0; j < sInnerLoops; ++j) { CopyIn(j); Compute(j); }   // 切 reduction 轴 Sk;深度2 ⇒ 流水
}
__aicore__ inline void CopyIn(uint32_t j) {                        // —— S0 生产者(MTE 引擎)
    LocalTensor<T> kb = inQueueK.AllocTensor<T>();  LocalTensor<T> vb = inQueueV.AllocTensor<T>();
    DataCopy(kb, kGm[j*KV_TILE*d], KV_TILE*d);  DataCopy(vb, vGm[j*KV_TILE*dv], KV_TILE*dv);   // local_dram→L1
    inQueueK.EnQue(kb);  inQueueV.EnQue(vb);                       // 入队 ⇒ 本块就绪,下块可同时往另一 buffer 搬
}
__aicore__ inline void Compute(uint32_t j) {                      // —— S1 消费者(Cube+Vector),与下一轮 CopyIn 并发
    LocalTensor<T> kb = inQueueK.DeQue<T>();  LocalTensor<T> vb = inQueueV.DeQue<T>();
    BlockMmad(sUb, Q, kb, true);  Muls(sUb, sUb, scale);
    SoftmaxFlashV2<T,true,true,false,false,CFG>(sUb, sumUb[cur], maxUb[cur], sUb, expUb[cur], /*prev m/l*/...);  // 在线 m/l
    RescaleAccByExp(accUb, expUb[cur]);  BlockMmad(accUb, sUb, vb, /*acc=*/true);
    inQueueK.FreeTensor(kb);  inQueueV.FreeTensor(vb);            // 释放 ⇒ buffer 回收给后续块
}
```

```python
# pypto:pl.pipeline(stage=2) 即此双缓冲 —— 把循环体的 KV 载入标 S0、算标 S1,编译器分配 2 份 KV buffer 自动 skew
for blk in pl.pipeline(pl.cdiv(SK, KV_TILE), stage=2):   # stage=2 ⇒ load(blk+1) ∥ compute(blk),2 buffer ping-pong
    kb = pl.load(k[blk*KV_TILE:(blk+1)*KV_TILE, :])      # ← S0 阶段(DRAM→L1);pl.at(level=) 控驻留层
    vb = pl.load(v[blk*KV_TILE:(blk+1)*KV_TILE, :])
    s  = pl.mul(pl.matmul(q, kb, b_trans=True, out_dtype=pl.FP32), scale)   # ← S1 阶段:qk_pv + 在线合并(同前)
    # ... row_max / row_expand_sub / exp / row_sum / merge_online(o_state, ...)
```

**要点**:双缓冲不是手写"搬一半算一半",是 `BUFFER_NUM=2` / `stage=2` 这个**深度声明** + `EnQue/DeQue`(或 pipeline 的 stage 切分)这套**生产-消费纪律**——编译器/框架据此合成 ping-pong,让 MTE 搬第 j+1 块(S0)与 Cube/Vector 算第 j 块(S1)真并发。这正是 §4.4「第三层只剩核内 ping-pong、落成一个缓冲深度指令」的具体形态;**跨核那层(S2)不在这里、在第二层 ddf**(§2.4 的 `ddf.move.dram_to_l1`/无 `cc.*`)。

### 2.6 完备性小结(场景二)

Flash 落三层界面**零新原语**:`online_softmax` 满配态 monoid + `ddf.stream`(§2.4 容量行)+ 真实 `SoftmaxFlashV2`/`qk_pv`;**容量轴纯态、只点亮 `update`、全程无 `cc.*`**。

---

## 3. 场景三 · Ring / merge 树:输入过大 ⇒ 切 seqlen 轴(同一满配态)

> **场景三 = 输入(Q/K/V 或长 KV cache)过大 ⇒ 沿 S 切到多核 + 跨核合并 per-core Flash 状态**,有**两种 topology**(基准 §6.4 "merge 树(decode)↔ ring(prefill)"):
> - **merge 树(decode)**:query 复制、仅 KV cache `shard<S>`,小状态 `(m,l,acc)` 上 notify 树合并(`cc.reduce @online_softmax`)= **§2 decode 长 KV 的"段合并 ①"**(§7);
> - **ring(prefill)**:Q&KV 双 `shard<S>`,KV 块沿核环流(本节细化)。
> 两者**外层是分布、内层每核仍跑 Flash(容量)**——所以场景三**不是"纯分布"**,而是 **分布外层 + 容量内核**(P1)。下面以 ring(prefill)为主线,decode-树是其同构姊妹(只换 topology、内核同为 Flash)。

### 3.0 容量临界:`S`(平方)先爆触发核内 streaming,`KV`(线性)后爆才触发跨核

中间分数 `S=[M,Sk]` 是 `O(seq²)`、KV 是 `O(seq·d)`——seq 一长,`S` 先撑爆、`KV` 后撑爆,中间留出一段"只 streaming、不 shard"的 regime。三种 attention regime 据此分野:

| 场景 | seqlen / KV | `S` 爆?(平方) | `KV` 爆?(线性) | KV 怎么处理 | 跨核 merge? |
|---|---|---|---|---|---|
| **短 prefill** | seq=1K | 爆 → 核内 streaming | 不爆 | 复制到每核 | **不要**(切 Q 纯并行) |
| **长 prefill** | seq=16K~1M | 爆 → streaming | 爆 | `shard<S>` + 环流(ring) | **不要**(ring 只 `update`) |
| **decode** | KV=128K~1M | 不平方爆(`M` 固定 → 线性于 `Sk`;MLA `S=[128,Sk]`) | 爆(历史累积) | `shard<S>` | **要**(Q 复制,partial `merge`) |

落点:**`S` 爆只触发单核 `update` 流式(= §2 Flash,零 `cc.*`);只有 `KV` 撑爆单核才 `shard<S>` 上跨核——且跨核再分两路:decode 的 per-core `partial` 上 `merge` 树(§3.4),prefill 的 KV 沿环只 `update`(ring 无 `merge`)。短 prefill 两者都不爆,KV 复制、切 Q 纯并行,退回 embarrassingly parallel、零跨核。** 所以"输入过大"这条触发线实质是 **`KV`(线性项)撑爆单核**,本节(场景三)正是它之后的处置;`S` 撑爆是上一节(场景二)的核内事,二者临界不同——这也呼应 `update`/`merge` 的分工(`update` 容量轴、`merge` 分布轴,见 `wse_reduction_state_dataflow.md` §1)。

### 3.1 业务场景:prefill,Q/K/V 整条大激活

prefill 一次处理整条 prompt:Q、K、V 都是 `[S,d]` 大张量,**Q 也大到没法复制**。痛点从中间值上移到**输入激活本身**:整条 KV 装不下单核 ⇒ 沿 **seqlen 轴 S** shard 到多核。KV 段成分布对象,每个 Q 段要见每个 KV 段 ⇒ 跨核归约。

### 3.2 溢出推导:切 seqlen 轴 + 为何环非 all-to-all + 嵌套

四条路里 **ring 最优**(§6.4):all-gather KV 不可行;merge 树有广播热点;**all-to-all(Ulysses)对 MLA 死路**(`num_kv_heads=1`,无 head 可切);**ring 纯最近邻、贴 mesh、comm 藏 compute 下**。**嵌套(完备性脊)**:每核每轮"对到达 KV 段做 online-softmax update"——**这一步就是 Flash**。所以 **Ring = 外层沿 S 跨核分片(分布轴)+ 内层每核每轮跑 Flash(容量轴)**;`Flash ⊂ Ring`(P=1 退化)。**长上下文 prefill = 中间值与输入同时溢出 = Ring 内嵌 Flash**。

### 3.3 第一层 · WSE 用户 DSL(裸 ring 参考 + 一个注解对翻成 Ring)

```python
# ---------- (a) 裸 numpy 参考:ring(沿核环流,直接调四个 operation;内层每轮就是 flash)----------
def ring_ref(Q,K,V,P,causal=False):
    Sq,d = Q.shape; dv = V.shape[1]; scale = 1.0/np.sqrt(d)
    qr = np.array_split(np.arange(Sq),P); kr = np.array_split(np.arange(K.shape[0]),P); O = np.zeros((Sq,dv))
    for c in range(P):
        qi = qr[c]; st = os_init(len(qi),dv)
        for r in range(P):
            j = (c-r)%P; ki = kr[j]; mask = (ki[None,:] > qi[:,None]) if causal else None
            st = os_update(st, Q[qi], K[ki], V[ki], scale, mask)    # ← 每轮 = 一次 Flash update(嵌套)
        O[qi] = os_finalize(st)
    return O

# ---------- (b) WSE DSL · Ring:与 Flash【唯一差异】= Q repl→shard<S> + schedule stream→ring ----------
def ring_attention(Q, K, V, P, causal=False):
    q = wse.tensor(Q, wse.shard("S"))                   # ★ Q 也 shard<S>(prefill 大,不能复制)
    k = wse.tensor(K, wse.shard("S"), storage="ldram"); v = wse.tensor(V, wse.shard("S"), storage="ldram")
    return wse.attend(q, k, v, reduce="online_softmax", over="Skv",
                      schedule="ring", causal=causal, P=P).data      # ★ schedule stream→ring
def causal_work_per_core(P, contiguous=True):           # causal 负载:三角 vs zig-zag 拉平(Striped 2311.09431)
    if contiguous: return [c+1 for c in range(P)]
    return [(c+1)+(P-c) for c in range(P)]
```

**与 Flash 全部 DSL 差异 = 一个注解对**(= FFN A/B 单 `@shard` 翻转的注意力版):Q `replicate()→shard("S")` + schedule `"stream"→"ring"`;**注册的 reduction_state 一字不改**。

### 3.4 第二层 · `ddf.ring` 拓扑 + verifier 补丁

本节 = `wse.attend(.., schedule="ring")` 的 lowering(对照表见 §2.4;与 stream 只差最后三行)。`ddf.ring` body 全用既有原语(`write_notify`+`on_arrive`+`reduce.update`),组织成**环 + 双缓冲 + 有限轮**:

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

**`wse.attend` → 第三层 tile IR lowering 对照**(per-core 在线核两 schedule **同一份** = `Flash ⊂ Ring` 在硅上):

| 第三层角色 | `schedule="stream"`(Flash) | `schedule="ring"`(Ring) |
|---|---|---|
| **per-core 在线核** | pypto `qk_pv` / AscendC `SoftmaxFlashV2`+`BlockMmad` | **同左,一字不改** |
| **外层循环** | Sk 流式 `pl.pipeline(cdiv(Sk,KV_TILE))` / `for loop<sInnerLoops` | 核环 `pl.pipeline(P)` / `for r<P`+`DdfRingSend/Wait` |
| **双缓冲源** | KV 块 DRAM→L1 ping-pong | KV 段环槽(写槽 `nxt`≠算槽 `cur`) |
| **数据移动** | 无跨核(**S0**) | 邻居环 `write_notify`/`DdfRingSend`(**S2**) |

per-core 就是 §2.5 的 Flash 在线核**原样复用**,外层套双缓冲环(`DdfRingSend/Wait`,写槽≠算槽 ⇒ 三流水重叠)。pypto 面仿 `prefill_attention_hca.py` 的 `pl.pipeline(stage=2)`。

**两级双缓冲摊开**(外层环槽 + 内层 §2.5 的 KV 队列;外层 = §2.4 `ddf.ring slots=2` 在单核的落地):

```cpp
// 外层:ring 段双槽(写槽≠算槽)—— 第二个深度-2 缓冲,包住内层 §2.5 的 KV 双缓冲
LocalTensor<T> kvSlot[2];                                  // 本核当前段 + 邻居即将送来的下一段
for (uint32_t r = 0; r < P; ++r) {
    uint32_t cur = r & 1, nxt = (r + 1) & 1;
    DdfRingSend(kvSlot[cur], next_neighbor, /*slot=*/nxt, /*incr*/ nbr_ctr);  // ★ S2:产出即发,写邻居 nxt 槽
    FlashUpdateInner(st, Q_local, kvSlot[cur]);            // ★ S0+S1:对 cur 段跑 §2.5 内层 Flash(内部仍 TQue<,2> KV)
    DdfRingWait(my_ctr, 1);                                // 等邻居把本核 nxt 槽写满(异步完成计数,非顺序栅栏)
}   // 写 nxt(S2)∥ 算 cur(S0/S1 内层 Flash)⇒ 三流水重叠;P 轮后 finalize = acc / l
```

注:`DdfRingSend/Wait` 是第二层 ddf 的 runtime ABI hook(P2 边界,下方),此处只为显形**外层环槽 = 第二个 depth-2 缓冲**;真正的跨核环流语义在第二层 `ddf.ring`(§3.4),第三层本体仍是 `FlashUpdateInner` 这个单核在线核。**所以 Ring 的并发是两级 ping-pong 嵌套:外层 S2 环槽(分布)× 内层 S0/S1 KV 队列(容量)——恰是 §4.4 四场景表里 Ring「全三流」的硅上写法。**

> **层级边界(P2)**:第三层 tile IR 本体 = **单核 compute tile**(`FlashUpdate`/`BlockMmad`/SwiGLU);`DdfRingSend/Wait`、`DdfNotifyReady` **不是 tile-IR 指令,而是第二层 ddf lowering 的 runtime ABI hook**(persistent megakernel 调它们做跨核搬运;FFN-B 的 gather 与 Ring 同走 `DdfRingSend`,§1.5)。它们出现在第三层只因 WSE 把整层融成一个 persistent kernel、orchestration 与 compute 物理同核;**跨核逻辑仍只活在第二层**,基准 §3.4 的"第三层永远单核"不破。

### 3.6 完备性小结(场景三)

Ring 落三层界面只新增**两件、皆既有组合**:`ddf.ring` 拓扑(body=既有 write_notify+on_arrive+update)+ verifier 补丁(判定对象换按轮展开图)。**分布轴纯态;per-core 在线核与 Flash 同一份**。

---

## 4. 三视角整合

### 4.1 三场景 = 同一 `map + reduction_state`,逐 operation 对照

| operation | **FFN(`sum` 退化态)** | **Flash/Ring(`online_softmax` 满配态)** |
|---|---|---|
| `init` | `zeros`(中性元) | `(m=-inf, l=0, acc=0)` |
| `update` | `state += tile`(核内 k 累加) | 打分 + running-max rescale 吃一块 |
| `merge` | `a + b`(跨核两两加) | running-max rescale 合两段 |
| `finalize` | **无** | `acc / l` |
| map | `matmul` tile(切 n=纯 map、切 k=出 partial) | 打分 `Q·Kᵀ·scale`(折进 update) |
| 切什么 | 权重 k/n | Flash:中间值 reduction 轴;Ring:输入 seqlen 轴 |
| 部署轴 | 分布 reduction(+inter 流式) | Flash:容量 streaming;Ring:分布 reduction |

**一句话**:三场景是同一 online reduction monoid 在「退化↔满配 × 容量↔分布」两根维度上的取值;`map` 都是"本地产出(可能 partial)",`reduction_state` 都是"消解"。

### 4.2 嵌套与同构(三场景互相是对方的变体)

- **`Flash ⊂ Ring`**:P=1 时 Ring 退化为 Flash(§4.3 实测 `max|Δ|=0`);Ring 每核每轮内层就是 Flash。
- **FFN 分布 reduction ≅ attention 跨核 online-merge**:FFN 的 `split-k→partial<hidden>→cc.reduce(@sum)` 与 Ring 的 `跨核 state merge(@online_softmax)` 是**同一个"分布 reduction"机制**,只 merge 函数不同(sum vs online-softmax rescale)——同一 notify 树/环拓扑。
- **FFN-B 楼梯 = Ring 环(同一个 `ddf.ring`)**:FFN-B 的 `cc.allgather` 在 mesh 上 lower 成 ring-forward(§1.4),与 Ring(§3.4)**复用同一 `ddf.ring` 拓扑 + `write_notify`/`wait` 环**(每核每轮发一段∥收一段∥载∥算),只 monoid 不同——**B=`@sum` 就地累加 / Ring=`@online_softmax` rescale 合并**。同一分布 reduction、只换 merge,不是"相似",是字面同构。
- **退化↔满配连续**:`sum`(FFN)与 `online_softmax`(Flash/Ring)走相同 lowering、只 merge 不同(§2.2);把 FFN 的 `@sum` 换成 `@online_softmax`、`matmul` 换成 `attend`,FFN 的 ddf 骨架就变成 attention 的——**界面是连续的,没有断层**。

### 4.3 统一自测(可直接运行,**已实测**)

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

### 4.4 并发 / overlap 通则(`local_dram` ∥ 计算 ∥ 核间通信)

§4.1–4.3 证"三场景**算得对**、同一套机制";本节证它们在硅上**以同一个并发模板跑**——`local_dram→L1 搬运`、`核内计算`、`核间通信`三件事重叠。**通则:把三流切到同一根轴的同一节拍、多缓冲错相位、异步 `notify` 驱动,使串行和 `T_load+T_compute+T_comm` 压成 `max(三者)+ 填充/排空`。** 沿用文档既有记号(§1.4/§2.4):

| 流 | 是什么 | 引擎 | 锚点 |
|---|---|---|---|
| **S0** | `local_dram → L1` tile 搬入(权重 / KV) | LDRAM-DMA(MTE) | line 185 / 303 双缓冲 |
| **S1** | 核内 compute(`matmul` / online `update`) | Cube / Vector | — |
| **S2** | 核间通信(`cc.reduce` / `allgather` / `ddf.ring`) | fabric router | line 213 / 398 |

三流**共用同一 tile 颗粒**(锁在同一轴上,buffer 才对得齐),用 `slots≥2` ping-pong(写槽≠算槽,line 396/460)解耦,用 `write_notify`/`on_arrive`(line 391)异步发射——**通信不 barrier 计算**:把一道 monolithic collective 的依赖 `comm(all)→compute(all)` 降成 `comm(i)→compute(i)` 的流水。

**颗粒两端夹**(非越细越好):**下界** = per-message 固定开销(路由 header、`notify`/`wait` 同步)+ fabric 要够 burst 才打满带宽;**上界** = L1 双缓冲容量 + 填充/排空(prologue/drain)代价。判据是**本地屋脊线**(设计文档 §1.4/§6.1 屋脊线的逐 tile 版):`per-tile comm ≲ per-tile compute` 才藏得住,否则露通信(comm-bound)。

**两种藏法(关键:细粒度只为前者,别当默认)**:collective 藏法分两种——(a) **藏在它自己的消费者下**(`comm(seg)→compute(seg)`)⇒ **必须细粒度切**(上面这套);(b) **藏在独立工作下**(bulk collective ∥ 无关的 S0 权重流)⇒ **bulk 反而更好、不切**(省每 tile 的 setup,且硬化 NoC collective 在此最值)。**用哪种 = 有没有余量的独立流**:**decode** 是 S0(权重)bound、S2 微小(gather≈6KB ≪ w2 加载≈86KB)⇒ 用 **(b)** bulk 藏 S0(§1.4 B decode 默认、设计文档 §3.3.7);**prefill** 屋脊线翻面、S2 上关键路径、S0 无余量 ⇒ 用 **(a)** 切片/ring 叠消费者(§6)。**所以"颗粒两端夹"只在 (a) 适用;(b) 不进这个权衡。**

**许可证 = `reduction_state` 的结合律(+交换律)。** 通信能任意打散、随到随合、不必凑齐顺序——根上是 `merge` 结合律给的:`on_arrive { reduce.merge }` 来一个合一个,`wait(counter,N)` 只数"到齐 N 个"、不关心到达**顺序**。没有结合律就得有序/凑齐 → 退回 barrier → 无法重叠;这把细粒度异步并发从调度技巧升成被 online reduction monoid 代数保证的语义(机制见 `wse_reduction_state_dataflow.md` §4)。

**两点收紧(同步设计文档 §3.3.7,别过度承诺)**:① **source-tag ≠ counter**:`on_arrive` 若要**按源配权重**(FFN-B 按到达 inter 段配 `w2`、§1.4),底层 notify 必须带 `(src_id, seg_id, epoch)` 标签——裸 counter 只数"几个"、给不出"谁",`epoch` 防 persistent 复用 slot 污染;ring-attention 的 fold 对源均匀(只 masking 看段),按源配的是 FFN-B 这类。② **bitwise 确定性分两档**:"不关心到达顺序"对**合并值(数学)**与**固定二叉树**(每节点 2 入、fp `+`/online-softmax 2-路 merge **可交换** ⇒ bitwise)成立;但**按源到达序的 P-ary fold**(FFN-B `acc += h_j·w2_j` 按到达累加)因 fp **不结合**、括号化随到达序变 ⇒ **跨 run 不 bitwise 复现**——要复现则固定 drain 序(按 `src_id`)或留 per-source partial 走固定树。默认走到达序(正确 + 有界内存 + 满 overlap),要 bitwise 复现才付固定序代价。

**四场景 = 同一模板的取值**(回答"FFN 切 n 是否也要并发":**要,且 FFN-B 的并发 = Ring 的并发**):

| 场景 | 叠哪些流 | S2 位置 / 量 | 并发范式 |
|---|---|---|---|
| **FFN-A**(split-k) | **S0∥S1** 为主 | **尾端** `cc.reduce`、搬小结果(7168) | 主 `load∥compute`;尾 reduce 跨 output-tile / 树级轻叠 |
| **FFN-B**(split-n) | decode: **S0∥S2**(bulk gather 藏 S0)/ prefill: **S0∥S1∥S2** 四流 | decode: `cc.allgather` bulk 藏 w2 加载;prefill: 沿 inter 切片 / ring 叠消费者 | prefill 变体 **= Ring 环**(同 `ddf.ring`、只 `@sum`,§1.4/§4.2) |
| **Flash**(per-core decode) | **S0∥S1** | **无**(line 295,零 `cc.*`) | KV tile prefetch ∥ online `update` 两流 |
| **Ring**(分布 prefill) | **S0∥S1∥S2** 全三流 | 环流 `write_notify`(line 398) | **send-as-produced 环**(最近邻 + 双缓冲) |
| decode 分布(KV cache 溢出) | **S0∥S1∥S2** | merge 树、partial 上树 | per-core Flash + 树合并(send-as-produced) |

**判读**:跨核搬运**在关键路径上**(prefill / 无 S0 余量)且是"紧 producer-consumer 的**大**搬运"(Ring 环流、prefill FFN-B gather、prefill decode 树)才**必须** send-as-produced 细粒度化、三流全叠;**decode 下它被 S0 权重流藏掉、bulk 即可**(见上"两种藏法")。凡跨核搬运是**轻尾**(FFN-A reduce)或**无**(Flash per-core),退化成 `S0∥S1` 两流。所以 **FFN 一定要并发**:它的**主并发**(`local_dram 权重 ∥ 计算`)与 Flash 同型——场景一 = 权重过大,本就是 weight-streaming-bound,S0 一停 S1 就饿;它的**跨核并发** decode 下 bulk 藏 S0、prefill 下(B 的 gather)**就是 Ring**(同一 `ddf.ring`、只 monoid 换 `@sum`)。**两方向都要藏**:`recv-ahead`(预取下一 tile 输入,line 400 ③)藏输入通信;`send-as-produced`(产出即发,line 398 ①)藏输出通信。

**边界**(别过度承诺):① 只能藏到**填充/排空**那段串行尾(块越多越小则尾越短,但 per-tile 开销越高——回到颗粒两端夹);② 只能叠**无数据依赖**的 tile(最终 `merge` 的消费者必串在其后);③ 要引擎/端口 **disjoint**(LDRAM-DMA 与 fabric 若共享带宽或撞 L1 bank,三流并发打折、退两两叠)——硅上约束,软件调度藏不掉。**(本节是执行模型规约,与 ddf/tile 同属"谱非可编译":单进程 numpy 参考的 `cc.*`=identity,藏不出并发;并发正确性归 §3.3.8 ddf verifier。)**

---

## 5. 裁决表:放不下什么 ⇒ 切哪根轴

```
L1 装不下哪类操作数?
├─ 权重(weight-stationary 单核装不下) ──► 【FFN 式】切权重:
│     ├─ 下游沿该轴收缩 ──► split-k → partial → cc.reduce(A,搬小结果,decode 默认)
│     └─ 下游要 repl 输入 ──► split-n → shard → cc.allgather ring-forward(B,绕环搬大中间量)
├─ 中间值(分数 S=QKᵀ[M,Sk]) ──────────► 【Flash 式】切 reduction 轴 Sk:online-softmax 流式,核内、零 cc.*
└─ 输入(Q/K/V 整条激活[S,d]) ──────────► 切 seqlen 轴 S 到多核:
      ├─ batch 大、各序列独立 ──► batch 并行,各核独立 Flash,无 ring(§6.3)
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

## 6. 完备性收口

### 6.1 命题已证(就"三类操作数溢出 × 两根部署轴" + monoid 归约)

- **三类操作数溢出各有归属**:权重→FFN、中间值→Flash、输入→Ring,各落进既有机制(§1/§2/§3)。
- **同一套机制**:同一 `wse` 后端 + 同一 online reduction monoid(`sum` 退化↔`online_softmax` 满配)+ 同一 placement/ddf 搬运;§4.3 实测一次跑通三场景 + 嵌套 + 同一 monoid。
- **无需第三抽象**:FFN/Flash 零新**接口**原语;`ddf.ring` 是 collective 的**拓扑 lowering**(同 `cc.reduce`→notify 树),**FFN-B 的 gather 与 Ring 共用它**(§1.4/§3.4)、Ring 另加 verifier 补丁。三场景互为变体(§4.2):`Flash⊂Ring`、FFN 分布 reduction ≅ attention online-merge、**FFN-B 楼梯 = Ring 环(同一 `ddf.ring`、只 `@sum`↔`@online_softmax`)**。
- **连续覆盖**:从 `sum` 到 `online_softmax`、从 `matmul` 到 `attend`、从 `stream` 到 `ring`,界面连续、无断层。
- **同一并发模板**(§4.4):三场景在硅上都 overlap `S0(local_dram载)∥S1(算)∥S2(核间通信)`,颗粒锁同轴 + 多缓冲错相 + 异步 `notify`;**许可证 = `merge` 结合律**(故可 send-as-produced 细粒度异步,不 barrier)。FFN-B 楼梯 = Ring 环 = decode 树同范式;FFN-A/Flash 退两流。完备性不只"算得对",也"并发得起来"。

### 6.2 诚实边界

完备性**只就"三类操作数溢出 × 两根部署轴" + monoid-可表达的归约**而言。**不覆盖**数据依赖的动态控制流 / dispatch(MoE top-k 选 expert、稀疏注意力选块)——正交**第四类(控制流,非"切轴"也非"归约")**,§4.5 已声明"机制已定、一期不下硅"(运行期 `resident.lookup` + `on_arrive` 条件流)。划清它,命题才不被一个稀疏/MoE 反例掀翻;**三类操作数的容量溢出本身,确已被这套界面完备覆盖**。

### 6.3 可执行性边界(真码 / stub)

| 件 | 可执行程度 | 真 / stub |
|---|---|---|
| 第一层(三场景 + 统一自测) | **直接 `python` 跑、数值全对** | 真:DTensor/placement、`@sum`/`@online_softmax` 两个 monoid、FFN A/B、Flash/Ring、嵌套、verifier |
| 第二层 ddf(`stream`/`cc.reduce`/`cc.allgather`/`ddf.ring`) | well-formed IR | `ddf.ring`/`slot_read` 是提议的新构造(Ring 唯一真改①);其余既有 |
| 第三层(Cmct / pypto / AscendC) | 仿真码 / 随 CANN 编译 | `BlockEpilogueStreamKToL1`/`SoftmaxFlashV2`/`pl.*` 结构真;`DdfNotifyReady`/`DdfRingSend` 是 ddf↔运行时胶水,待接 |

### 6.4 来源

- **真实库**:AscendC(ops-transformer)`attention/incre_flash_attention`、`fused_infer_attention_score`+`common/op_kernel/arch22/fia_block_vec_nonquant_mla.h`(`SoftmaxFlashV2`)、`flash_attention_score`、`block_sparse_attention/.../block_epilogue_online_softmax.hpp`;FFN 的 `ops-nn/matmul/common/cmct` Stream-K(`KernelMatmulStreamK`+`BlockEpilogueStreamK`)、`activation/swi_glu`。pypto(pypto-lib)`models/deepseek/v4/decode_sparse_attn.py`(`qk_pv`+`merge_norm`=四个 operation)、`prefill_attention_hca.py`、`examples/intermediate/softmax.py`。
- **设计文档**:`wse_local_memory_programming_model.md` §2.1(thesis)、§2.2(online reduction monoid 退化↔满配)、§2.4(两根正交轴)、§3.3.4-3.3.8(reduction_state/matmul切分/放置传播/核间通信/规则8)、§4.4.2(FFN A/B)、§6.1(屋脊线翻面)、§6.4/§6.5(ring)、§6.8。
- **学界**:FlashAttention(2205.14135)、Ring Attention(2310.01889)、Striped/zig-zag(2311.09431)、Ulysses(2309.14509)、Cannon systolic(1969)、Roofline(Williams CACM 2009)。

> **收口**:L1 容量太小放不下什么,就沿哪根轴切什么——**权重过大→FFN 切权重(`sum` 退化态)、中间值过大→Flash 切 reduction 轴(`online_softmax` 满配态、容量内核零 `cc.*`)、输入过大→Ring/merge 树 切 seqlen 轴(同一满配态、分布外层 + 容量内核;decode 树 / prefill 环)**。三者共享 `map+reduction_state+placement+ddf 搬运` 一套机制,只在「切什么轴 / monoid 退化还是满配 / 部署在容量轴还是分布轴」三处取值不同,互为变体、连续无断层、各自零或极小增量。**就三类操作数的容量溢出而言,新编程界面完备**(数据依赖 dispatch 另属正交类,不在此命题内)。

---

## 7. 落到真实模型:DeepSeek V4 一层算子映射进三场景

> 把命题钉到一个真实模型:DeepSeek V4(`deepseekV4-config.json` / `deepseekV4-decode_128k_ascii_shapes.md` / pypto `models/deepseek/v4/`)。常量:hidden 7168、128 head×head_dim 512(rope 64/nope 448)、**MLA `num_kv_heads=1`**、q_lora 1536、o_lora 1024/o_groups 16、moe_inter 3072、**384 routed+1 shared top-6**、61 层(`compress_ratio` 128/4 交替)、indexer(`index_n_heads`64×`index_head_dim`128、`index_topk`1024)、稀疏 **top-1152 = `sliding_window`128 + 压缩/选中 1024**、HC 超连接 `hc_mult=4`(残差流 [1,1,4,7168])、`max_pos` 1M。

### 7.1 一层算子逐一归位(每个真实算子 → 哪个场景 / 装得下不切)

按 decode 一层算子流(shape map `Top-Level Decode Flow` + `Attention Common Operators`),逐个判"放不下什么 ⇒ 切哪轴 ⇒ 哪个场景":

| V4 真实算子 | 形状(`[out,in]` / 激活) | 放不下的是 | 场景 | 切法 | reduction_state | collective |
|---|---|---|---|---|---|---|
| `hc_pre/post`(超连接混合) | `hc_*_fn [24,28672]`、残差流 [1,1,4,7168] | —(装得下) | **不切**(repl) | recompute | — | — |
| RMSNorm(input/q/kv/ffn/post) | `[7168]`/`[1536]`/`[512]` | —(小,激活归约) | **不切**(repl-recompute) | (Σx² 本地) | — | — |
| `wq_a` q 低秩下投影 | `[1536,7168]` | 权重 | **场景一 FFN** | split-k | `sum` | 小 all-reduce(qr→repl) |
| `wq_b` ColumnParallel 上投影 | `[65536,1536]`→q[128,512] | 权重 | **场景一** | split-n | —(出 shard) | 无 + q all-gather→repl(KB) |
| `wkv` 当前 token KV 投影→latent | `[512,7168]` | 权重 | **场景一** | split-k | `sum` | 小 all-reduce(latent→repl) |
| RoPE(apply_rotary,rope 64 维) | q/k rope 段 | — | **不切**(逐元素) | — | — | — |
| **indexer 压缩+打分**(ratio=4 层) | 64 head×128,压缩块 32768→**topk 1024** | **中间值**(indexer 分数 over 众多压缩块) | **场景二 Flash** | 切块轴 + topk | `online_softmax`(LSE) | indexer reduce ⓪ |
| **稀疏注意力** attend top-1152 | q[128,512] × (window128 + 压缩/选中1024) | **中间值**(分数 over 长 KV)/ KV cache(输入) | **场景二(decode)/ 场景三(prefill)** | reduction 轴 Sk / seqlen S | `online_softmax`(+sink) | 段合并 reduce ① |
| attention-sink(加进 softmax 分母) | 标量 sink | — | 并入 `online_softmax` finalize | — | — | — |
| `wo_a`/`wo_b` 输出投影 RowParallel | `wo_a[16,1024,4096]`、`wo_b` | 权重 | **场景一** | split-k | `sum` | all-reduce ② |
| MoE `gate` | `[384,7168]` | 权重(小) | 场景一(repl router) | — | — | — |
| **MoE expert FFN**(top-6 + shared) | `w1/w3[3072,7168]` + `w2[7168,3072]` | 权重 | **场景一(典型,= §1)** | split-n + split-k | `sum` | all-reduce ③(k expert 折一次) |

### 7.2 三场景各收纳了 V4 的哪些算子

- **场景一 FFN(权重过大 ⇒ 切权重,`sum` 退化态)**:MoE expert FFN(**典型,= §1 的 3072/7168 真实形状**)+ **所有投影**(`wq_a`/`wq_b`/`wkv`/`wo_a`/`wo_b`/`gate`)+ HC 混合权重。全是 split-k/n → `sum` → `cc.reduce`/`gather`。V4 一层 3 处结构性 reduce 里 **2 处(②`wo_b`、③MoE)是场景一**。
- **场景二 Flash(中间值过大 ⇒ 切 reduction 轴,`online_softmax` 满配态)**:decode 稀疏注意力对**已选中**的 1152 块求 online-softmax(+ 跨 S-shard 段合并)+ **indexer 对压缩块打分的 LSE softmax**。**⚠️ 选择 ≠ 归约(P1,关键澄清)**:`online_softmax`/LSE 这部分(对**给定**块集求 monoid 归约)属场景二、可表达;但 **"选哪 top-1024 压缩块 / 哪 1152"的 topk SELECTION 是数据依赖 dispatch**——它决定下游 gather 的**地址集合**,**不是 online reduction monoid 能表达的对象,属 §6.2 排除的正交类(与 MoE token routing 同类)、不算进场景二**。即 indexer/稀疏注意力 = **正交 selection(out)+ 场景二 reduction(in)** 的复合,不能整块塞进场景二。**V4 特化**:`num_kv_heads=1` 单 latent ⇒ 无 head 可切(Ulysses 死路);稀疏 top-1152 ⇒ 每步 attended 小、但**选它的压缩 cache 大** ⇒ 真正的 reduction 在"段合并 ①"(跨 S-shard 的压缩 cache,= §3 merge 树)。真实核见 pypto `decode_sparse_attn.py`、`decode_attention_{swa,csa,hca}.py`(window+压缩+sink 几个 layer 变体)。
- **场景三 Ring(输入过大 ⇒ 切 seqlen 轴,同一满配态)**:prefill 长上下文稀疏注意力(Q/K/V 整条 prompt 大)+ **压缩 KV cache 本身过大**(ratio=4 一层 `[262272,512]≈268MB`)必须沿 S/压缩块 `shard<S>`。**诚实**:V4 reference 实现 prefill `gated on start_pos==0`、**无 chunked prefill、无 seq/context parallel** ⇒ Ring 是 **WSE 借 local DRAM 在片上自做 prefill 的方案**、不在 V4 reference 里(§6.7:WSE 比纯 SRAM 更该自做 prefill,不学 Cerebras 卸 prefill)。

### 7.3 不落三场景的算子:装得下 ⇒ 不切 ⇒ replicate-and-recompute

RMSNorm×N、RoPE、HC 超连接残差流 [1,1,4,7168]、sinkhorn 混合、residual add——**小权重 / 小激活装得下 L1 ⇒ `replicate`,花空闲 S1 冗余算(§2.4),不产生跨核 partial、不进三场景**。这恰好划清三场景的边界:**只有撑爆 L1 的操作数才触发切分;装得下的走 repl-recompute**(用空闲流水换关键路径,§2.4)。

### 7.4 每层 collective 计数(对齐 model.py `all_reduce`)+ WSE vs MP=8 分野

- **ratio=128 层 3 处**:① 注意力段合并(场景二/三)② `wo_b` 输出(场景一)③ MoE w2+expert(场景一);**ratio=4 层 4 处**(+⓪ indexer reduce,场景二)。全解析成 `repl` ⇒ **HC 残差流全程 repl、层间零通信**。小投影(qr/latent/q all-gather)KB 级、藏 S0 下、不在关键路径。
- **WSE vs MP=8 分野**:shape map 假设 MP=8(头并行、**KV 整份复制每 rank**)⇒ 每层只 ② 一次 all_reduce、无 ① 段合并。**WSE 256 核复制不起 128K 压缩 KV**(ratio=4 一层 268MB)⇒ 必须沿 S/压缩块 `shard<S>` ⇒ 多出 **① 段合并(场景二)+ q all-gather**。这就是"和 MP=8 分野最大"的含义:**WSE 把 KV 推向 `shard<S>`,注意力就从 MP=8 的"纯本地"变成本文场景二/三的 reduction**——三场景框架正是为这台机器(每核 local DRAM、必须 shard KV)而设。

> **一句话**:DeepSeek V4 一层算子的**容量维度**全部落进三场景或"装得下不切"——投影 + MoE = 场景一(权重),稀疏注意力/indexer 的 **online-softmax/LSE 归约** = 场景二(decode 中间值)/ 场景三(prefill 输入;长 KV decode 走 merge 树),RMSNorm/RoPE/HC = 不切(repl)。**而稀疏注意力/indexer 的 topk 选择、MoE 的 expert routing 是正交的数据依赖 dispatch(§6.2 排除,非"切轴")**。**裁决:就"什么撑爆 L1"(三类操作数容量溢出)而言无第四类、框架闭合;数据依赖 selection/dispatch 是另一根正交轴,本命题不覆盖**。
