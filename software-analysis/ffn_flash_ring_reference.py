# ffn_flash_ring_reference.py —— 从 ffn-flash-ring-opus-code.md 抽取的可运行数值参考(reference backend)。
# 三场景同一 wse 后端 + @sum/@online_softmax + expert_ffn(A/B)/flash/ring;运行即自测三场景数值等价。
# 注意(P1/P2):此为 reference 数值件——wse.reduce/allgather 是 derived collective 的单进程 identity 化、
#   非用户 DSL 原语;ddf/tile IR 是可实现规格、非可编译 artifact;runtime ABI(DdfRingSend 等)待接。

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
    # --- 注册四洞 reduction_state(§3.3.4;verifier 守门 §3.3.8)---
    def reduction_state(self, name):
        def deco(cls):
            assert all(hasattr(cls,h) for h in ("init","update","merge","finalize")), "四洞必须填齐"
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

NEG = -1.0e30
# ---------- (a) 裸 numpy 参考(online-softmax 四洞 monoid + dense + flash/ring 裸循环)----------
def os_init(M, dv): return dict(m=np.full((M,1),NEG), l=np.zeros((M,1)), acc=np.zeros((M,dv)))
def os_update(st, Qb, Kb, Vb, scale, mask=None):       # update 洞:map 打分 + 在线 rescale(容量轴流式)
    s = (Qb @ Kb.T) * scale
    if mask is not None: s = np.where(mask, NEG, s)
    m_new = np.maximum(st['m'], s.max(-1, keepdims=True))
    safe = m_new > (NEG/2); m_sfe = np.where(safe, m_new, 0.0)
    p = np.exp(s - m_sfe); c = np.exp(np.where(safe, st['m'], 0.0) - m_sfe)   # c = 旧状态 rescale 系数
    return dict(m=np.where(safe, m_new, st['m']), l=st['l']*c + p.sum(-1,keepdims=True), acc=st['acc']*c + p@Vb)
def os_merge(a, b):                                    # merge 洞:合两段独立 state(分布轴:跨核/跨轮)
    m = np.maximum(a['m'], b['m']); safe = m > (NEG/2); ms = np.where(safe, m, 0.0)
    ca = np.exp(np.where(safe,a['m'],0.0)-ms); cb = np.exp(np.where(safe,b['m'],0.0)-ms)
    return dict(m=m, l=a['l']*ca+b['l']*cb, acc=a['acc']*ca+b['acc']*cb)
def os_finalize(st): return st['acc'] / np.maximum(st['l'], 1e-30)   # finalize 洞:O = acc / l(满配态独有)
def dense_attn(Q,K,V,causal=False):
    s = (Q@K.T)/np.sqrt(Q.shape[1])
    if causal: s = np.where(np.arange(K.shape[0])[None,:] > np.arange(Q.shape[0])[:,None], NEG, s)
    s = s - s.max(-1,keepdims=True); p = np.exp(s); p /= p.sum(-1,keepdims=True); return p@V
def flash_ref(Q,K,V,kv_tile,causal=False):             # 裸 flash:单核沿 Sk 流式,直接调四洞
    M,d = Q.shape; dv = V.shape[1]; Sk = K.shape[0]; scale = 1.0/np.sqrt(d); st = os_init(M,dv)
    for j in range(0,Sk,kv_tile):
        ke = min(j+kv_tile,Sk); mask = (np.arange(j,ke)[None,:] > np.arange(M)[:,None]) if causal else None
        st = os_update(st, Q, K[j:ke], V[j:ke], scale, mask)
    return os_finalize(st)

# ---------- (b) WSE DSL:注册 online_softmax 满配态 + Flash 表达 ----------
@wse.reduction_state("online_softmax")                 # 满配态;四洞 = (a) 的裸参考;与 @sum 退化态并列
class OnlineSoftmax:
    associative = True; commutative = True   # 代数语义允许乱序 merge;bitwise 确定性靠编译器固定 reduce 树/环 merge 序 + 每段顺序(P3,非靠任意 arrival-order 直接 merge)
    init = staticmethod(os_init);  update = staticmethod(os_update)
    merge = staticmethod(os_merge); finalize = staticmethod(os_finalize)

def flash_attention(Q, K, V, kv_tile, causal=False):   # Flash:KV shard<S>、Q repl、schedule=stream
    q = wse.tensor(Q, wse.replicate())
    k = wse.tensor(K, wse.shard("S"), storage="ldram"); v = wse.tensor(V, wse.shard("S"), storage="ldram")
    return wse.attend(q, k, v, reduce="online_softmax", over="Skv",
                      schedule="stream", causal=causal, kv_tile=kv_tile).data

# ---------- (a) 裸 numpy 参考:ring(沿核环流,直接调四洞;内层每轮就是 flash)----------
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

