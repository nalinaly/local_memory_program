# WSE 算子编程模型

> **一句话**:比 Groq 多一层每核 **local DRAM** 的硬件,把算子编程的核心逼成"**一切算子 = map + reduction_state**",落地为**三层分工**(用户 DSL / ddf IR / PTO-like tile IR),全程以 **DeepSeek V4 decode 一层**为实例。
>
> 本文是两份历史件 `wse_programming_model_requirements_v2.md`(为什么 / 要什么)+ `wse_distributed_dataflow_ir.md`(IR 规范)按上面四段脊梁的**合并重构版**,自包含。深挖件:`wse_reduction_state_dataflow.md`(reduction_state 4 核走查)。
>
> **与 `ffn-flash-ring-opus-code.md` 的分工**:本文是**设计文档**(设计理念 / 原理 / 要求——为什么 `map + reduction_state`、monoid 的代数性质、三层怎么分、每层职责);`ffn-flash-ring-opus-code.md` 是其**实现补充**(可执行四场景推导 + 完备性证明 + 完整 ddf 指令集规范 + DeepSeek capstone + helion 对照)。**本文持设计理念,ffn 持规范全本与可执行实现**,两者互为佐证、各自完整。
>
> **叙事脊梁**:第一部分硬件基础 → 第二部分核心思想 → 第三部分三层分工 → 第四部分 DeepSeek 实例。前三部分立抽象,第四部分把同一层从放置到三层 IR 走到底。**§3.5** 对照同类芯片 Voxel(3D-stacked,模拟器视角);**第五部分**给出当前 decode 纯权重路径的风险与改进;**第六部分**展开大激活区(prefill):batch 大与 seq 长两场景、屋脊线翻面、长 seq 的 ring/striped 注意力。
>
> **一期范围**:FFN 确定性权重计算 > QKV / output projection > 非 FlashAttention 的 attention 周边。**不做**:token-level 动态 dispatch、top-k routing、sampling。静态 shape 优先。

## 定位 · 三种内存层次取舍(WSE / Groq / Cerebras):S0 在不在,决定权衡轴

一句话:**有没有每核私有 DRAM,决定你是"藏带宽"(WSE)还是"赌容量 + 治通信"(Groq/Cerebras)。** 三家是内存层次的三种取舍,屋脊线落在完全不同的资源上:

| | 权重住哪 | 屋脊线 bound 在 | 拿什么换什么 | 怎么扩 |
|---|---|---|---|---|
| **WSE(本文)** | 私有 local DRAM(~256×300MB≈75GB 片上) | **S0 = DRAM→L1 带宽** | 加一层私有 DRAM:**拿带宽天花板换容量自由**(weight-stationary 整层数层常驻) | 单芯 ~256 核够大 |
| **Groq** | 纯 SRAM(初代 GroqChip ~230MB/芯,80TB/s;Groq 3 ~500MB,150TB/s) | **SRAM 容量(硬墙)→ 片间 fabric** | **拿容量换 SRAM 带宽 + 完全确定性** | 被容量逼着 **scale-out 到几十~几百芯** |
| **Cerebras** | 纯 SRAM(~44GB/wafer,~90 万核) | **片上 mesh fabric / SRAM 带宽**;>44GB 走 MemoryX 外部流 | **拿 wafer 面积 + 良率换"消灭 HBM 墙"** | 单 wafer 空间切分;更大模型跨 wafer |
| **Voxel**(模拟器,非真芯片) | 与 WSE **同类**:per-core local DRAM 经 TSV 3D 堆叠(默认 192GB),但**分布式、远端经 NoC 可达**(NUMA)、非私有 | **prefill 与 decode 都建模**:decode = DRAM 带宽(同 WSE S0);prefill = 算力 + NoC;实测真正卡点常是 **row-buffer 冲突 / tensor-to-bank / NoC 争用**、非单一资源 | **不是内存取舍点、是模拟器**:把左列权衡当可扫变量去**实测**(对真实 Graphcore IPU 校准到 6.8%) | 扫核数 / 带宽 / SA 尺寸;实测加核到一定程度**收益递减**(需 core-group 协调 DRAM 访问) |

> **Voxel 行单列、且刻意标注**(详见 §3.5):① 它**不是真芯片、是编译器感知模拟器**——产出"该怎么造 / 怎么映射"的实测结论,本身不构成一个内存层次取舍点;但它建模的"3D AI chip"与 WSE 同属"per-core DRAM + 无全局 HBM"一类。② 它 **prefill 与 decode 都测**(本文一期只钉 decode),而其最有价值的 decode 结论恰好补在本文最薄的那半 —— DRAM 微架构(row-buffer / tensor-to-bank,见 §5.2)。

**最关键的反转:S0 一旦不存在,原本躲在它影子里的 S2(跨核/跨片通信)就成了主角。** WSE 全套设计(map+reduction_state、把 S1/S2 藏到 S0 之下、residency 铁律,见 §1.4 / §2.3 / §3.3.7)成立的前提,就是"**有 S0 这条权重流可藏**";Groq/Cerebras 没有 local DRAM ⇒ **没有 S0**,而 SRAM 带宽又高到基本不是瓶颈 ⇒ **S2 直接暴露成 binding 项**,优化重心从"省 S0"翻成"治 S2":Groq 用**全静态 cycle-exact 调度**排到零 stall,Cerebras 用 **dataflow + 片上 mesh** 治走线拥塞(且 ~90 万核尺度下拓扑重新是一阶变量,而本文 256 核才敢忽略,§1.3)。容量侧同样反转:WSE 的 DRAM 让容量成**红利**(量化主要服务带宽),Groq/Cerebras 的 SRAM 让容量成**硬墙**(量化主要服务"塞得下")。

> **确定性谱系**(详见 §3.1.1):**Groq 全静态调度**(纯 SRAM 延迟确定才敢 cycle 级排)— **本文 WSE 混合**(DRAM 当确定性流 + 跨核 KPN 异步)— **Cerebras dataflow**(思想最近 KPN,尺度大一两个量级)。

**本文只讲 WSE 这一列**:既然瓶颈是 S0,全篇围绕"打满 S0、把 S1/S2 藏到它影子下"展开。下面 §1.1 给三家内存谱系的硬件细节。

**硬件数字来源**(2026-06 核访,完整地址):
- Groq LPU 架构 / SRAM / 带宽 / 无 HBM:https://groq.com/lpu-architecture
- Groq 3(~500MB / 150TB/s):https://www.spheron.network/blog/nvidia-groq-3-lpu-explained/
- Cerebras WSE-3 规格(900,000 核 / 44GB / 21PB/s / 48KB 每核):https://www.tomshardware.com/tech-industry/artificial-intelligence/cerebras-launches-900000-core-125-petaflops-wafer-scale-processor-for-ai-theoretically-equivalent-to-about-62-nvidia-h100-gpus
- Cerebras Weight Streaming / MemoryX:https://www.cerebras.ai/blog/linear-scaling-made-possible-with-weight-streaming

---

# 第一部分 · 硬件基础:比 Groq 多一层 local DRAM

## 1.1 三类芯片的内存谱系,与 WSE 的分野

| 芯片 | 计算核 → 片上 → 片外 | 全局共享内存? |
|---|---|---|
| GPU H100 | Core → L1 / shared(SRAM,核内) → L2 / **HBM**(~100GB,**核间共享**) | 有(HBM) |
| 昇腾 NPU | Vector/Cube → L1 / UB(SRAM,核内) → L2 / **HBM**(**核间共享**) | 有(HBM) |
| Groq | Core → **L1(SRAM,核内可见、核间可访问)** → 无 L2 无 HBM | **无**(纯 SRAM) |
| **WSE** | Core → **L1(SRAM,核内可见,NoC 核间可访问)** + **私有 local DRAM(~300MB,不跨核,只与本核 L1 互通)** → batch_memory(对外 I/O) | **无**(无全局 HBM/L2) |

WSE 与 Groq 同属"核内内存 + 无全局 HBM"一族,**唯一也是最大的差异:每核多一层私有 local DRAM(~300MB)**。这是整个编程模型的出发点。硬件还给出:NoC = 2D mesh/torus(类集合通信语义,非无感知 load/store);控制总线 record/notify;计算指令只写本核 L1;搬运指令有 `local DRAM→L1` 与 `本核 L1→远端 L1` 两种。

## 1.2 local DRAM 的双面:容量红利 + 带宽天花板

- **红利 = 容量**。256×300MB≈75GB 片上,权重得以 weight-stationary 常驻、整层甚至数层放得下——这是 Groq 纯 SRAM(容量小、必须整模型塞进 SRAM)给不了的部署自由。
- **约束 = 带宽天花板**。代价是:decode 单 token 是 GEMV,每个权重字节每 token 只用一次,**唯一被打满的资源是 local DRAM→L1 的搬运带宽**。注意瓶颈**不是** L1/SRAM 带宽(L1 充裕、那是 Groq 才纠结的事),而是**喂 L1 的那条 DRAM 流**。

> **与 Groq 的分野落到优化重心**:Groq 的屋脊线是 SRAM(容量逼着塞、带宽逼着省);WSE 的屋脊线是 **local DRAM→L1 这条流**。优化重心从"SRAM 带宽 / 容量"挪到"local DRAM 带宽 + 别让激活来抢它"。

## 1.3 三层内存:计算只看两层

WSE 有三层内存,但**计算模型只看两层**:L1(计算的家)+ local DRAM(容量后院)。**batch_memory 只是芯片对外的 I/O 出口、不在计算关键路径——本模型先忽略,假设算子输入 / 输出都已在 L1。**

| 层 | 范围 | 计算可直接读写? | 跨核? | 住什么 | 流水角色 |
|---|---|---|---|---|---|
| **L1** | 每核 SRAM,**全局编址** | **是(只本核)** | **是**(本核可 NoC 写远端 L1) | **输入 / 激活 / 中间值 / 输出 / reduction state(全程常驻)** | S1 算、S2 落 |
| **local DRAM** | 每核私有 ~300MB | 否(须先 `move` 进 L1) | **否**(只与本核 L1 互通) | 权重 / KV_cache(weight-stationary,init 放好不迁移) | **S0 源头** |
| batch_memory | 芯片级,对外 I/O 出口(经 NoC) | 否 | 经 NoC 对外 | 仅外部 I/O 边界(**本模型忽略**) | — |

**两个寻址事实(比"统一编址"更精确,且决定类型系统)**:

1. **核内 staging 关系 {L1, local DRAM}**:可视作一套核内地址,但**访问非均匀**——计算指令只能碰 L1,local DRAM 必须先 `move.dram_to_l1` 搬进 L1 才能算。这就是 S0 的来源。
2. **全局 NoC 空间 {所有核的 L1}**:只有 L1 在跨核可寻址的 fabric 里(本核 NoC 写远端 L1 = `write_notify`),**local DRAM 不在**。这是跨核消解 partial 的落点。

合起来:**只有 L1 同时"可算 + 可跨核"**,既是计算的家、又是跨核合并的着陆点;local DRAM 是每核容量后院。**整个计算图(输入→算→输出)都活在 L1 里,唯一离开 L1 的是从 local DRAM 流权重 / KV。**

**尺度:~256 核(约 16×16 mesh/torus),非 wafer-scale 的 10⁵–10⁶ 核。** 更接近 Tenstorrent(~120+ Tensix mesh)/ Graphcore IPU(~1.5k tile),而非 Cerebras WSE-3。结论(全是 scale 驱动):全局 barrier 可负担(log 深度)、per-core 程序可枚举、collective 用简单 log 树即可、cost model 可近似均匀 NoC(拓扑降为二阶)。**仍默认无 barrier 点对点完成计数,但理由从"scale 生存"降级为"单 token 延迟"。**

## 1.4 性能目标:钉在 S0 屋脊线(三流水并发)

把一层拆成三条并发流水,目标是 **bound 在 S0**:

- **S0 = local DRAM→L1**:权重 / KV 搬运。**唯一应被打满、应成为 bound 的流。**
- **S1 = 计算**:matmul / vector。decode 算术强度≈1,天然喂不饱 → 必须藏到 S0 之下。
- **S2 = 核间通信**:消解 partial 的 reduce / gather。只搬激活级小数据、一层仅几处 → 必须藏到 S0 之下。**走 NoC + 控制总线(类集合语义 + event notify),与 S0 的 local-DRAM 端口是两套搬运指令 / 不同物理通道 ⇒ 与权重流天然并发、不抢带宽**(§3.3.7 给出 FFN 实例时序)。

三流水完整并发、bound 在 S0,即得屋脊线延迟 `T ≈ Σ(本核权重字节)/ BW_dram`。由此**两条驻留铁律**(否则 S0 被偷、屋脊线塌):① **激活值全程驻留 L1**(spill 回 DRAM 就与权重抢 S0;单 token 激活极小、装得下);② **算子中间过程与输出也主驻 L1**(op 间不经 DRAM 往返,靠 mega-kernel 在 L1 直接喂下游)。

cost model 是三流水的包络:

```
T_layer ≈ max( S0 = Σ(本核权重+KV 字节) / BW_dram,      ← 应当主导(屋脊线)
               S1 = Σ(本核 MMA / vector 周期),            ← decode 强度≈1,天然 ≤ S0
               S2 = reduce 树 O(log K) × mesh hop 延迟 )   ← 一层仅几处,应 ≤ S0
```

输入 / 输出假设在 L1,**边界 I/O 不进关键路径**。**量化是降 S0 的第一杠杆**(权重位宽减半 ≈ S0 减半 ≈ 延迟减半),量化元数据须一期进类型系统与 packed layout。让**所有核 S0 同时打满**(故 FFN 用 input/output channel shard、不用 pipeline stage:stage 切分会让部分核 S0 闲置,任何让核闲置的切分否决)。

**overlap 通则(三流怎么"真叠起来"、它落在哪一层)**:三流叠起来**不靠另写并发代码**,靠三件**埋在第二层 ddf op 语义里**的事——① **共用同一 tile 轴的同节拍**(S0 搬第 i 块 ∥ S1 算第 i 块 ∥ S2 发第 i 块,锁同一 tiling、buffer 才对齐);② **多缓冲 ping-pong**(写槽≠算槽、`move.dram_to_l1` 多 outstanding);③ **异步 notify 完成计数**(`write_notify`/`wait`,非顺序栅栏)。三者把串行和压成上面的 `max(三流)+ 填充/排空`。**颗粒两端夹、非越细越好**:下界 = per-message 开销(路由 header、notify/wait 同步)+ fabric 要够 burst 才打满带宽;上界 = L1 双缓冲容量 + 填充/排空(prologue/drain)代价——判据是**逐 tile 版屋脊线** `per-tile S2 ≲ per-tile S0/S1`(decode 一发到底 vs prefill 切自由轴软流水,§3.3.7 给两档取值)。**根许可证 = `reduction_state` 的结合律**(§2.3「可结合合并」行):`merge` 可乱序 ⇒ `on_arrive` 来一个合一个、`wait` 只数"到齐 N 个"不问顺序 ⇒ 通信可细粒度异步、不 barrier;无结合律就退回有序/凑齐、overlap 塌。**分层归属**:overlap 是**第二层(ddf)属性**——就是 `move`/`cc.*`/`write_notify` 这些 op 的语义本身(§3.3.4),不是单独写的调度;**第三层(tile IR)永远单核、看不到跨核 overlap 是对的**,它只剩核内 ping-pong,落成一个缓冲深度指令 `pl.pipeline(stage=2)` / `TQue<·,2>`(§3.4 / §4.4.2),编译器据此合成双缓冲、不手写。

---

# 第二部分 · 核心思想:一切算子 = map + reduction_state

## 2.1 thesis:map(本地产出)+ reduction_state(跨核消解)

一切算子拆成两件事:

- **map**:本地产生值,可能产生 **partial**(部分结果,如收缩轴被切)。纯本地、无核间协调。
- **reduction_state**:消解 partial。**这是唯一需要跨核协调的原语。**

> **为什么是 map,不是 shard。** 这里有两件事别混:**map** 是 MapReduce 意义的"本地产出"——在一个 tile / 分片上做本地计算(matmul tile、attention 打分都算),不是函数式里逐元素的 `fmap`;**放置**(`shard` / `replica` / `partial`)是另一根轴,说"数据怎么分布到各核"。**放置是逐张量选的、远不止 shard 一种**:大权重 `shard`,RMSNorm 这类小权重、单 token 激活则 `replica`(replicate-and-recompute)。map **对放置无所谓**——replica 上算 RMSNorm、shard 上算 matmul tile,都是 map——所以它一个词就罩住"切了的"和"没切的";而 `shard` 只是放置里的一个取值,拿它命名这一半就太窄,把"小权重 / 激活 `replica`"这些根本没切的算子排除在外了。**结论:第一半是 map(本地产出),放置是它操作数携带的、另一根正交轴上的属性。**

无全局内存 ⇒ partial **不能 materialize 落地再算**,必须在飞行中流式消解。于是核心难题收敛成一句话:**如何在 local memory 高效处理 reduction_state。**

## 2.2 reduction_state = online reduction monoid(sum 退化态、online softmax 满配态)

让"必须看完整轴才能出第一个结果"的算子(softmax / layernorm / top-k)合法的唯一方式:把归约表达成一个 **online reduction monoid**——`online` = 增量 / 恒定 state / 不物化整轴,`monoid` = 可结合 + 单位元(⇒ 树/环自由重排、无 barrier),落成**四个 operation**:

```
state                 恒定大小,L1 驻留(永不 materialize 整轴)
init()        -> state    单位元
update(state, tile) -> state    流式吃一块(容量轴)
merge(state, state) -> state    跨核 / 跨段合并;必须可结合(分布轴)
finalize(state)     -> result   收尾(softmax rescale / RMSNorm 除 std;sum 无)
```

**sum 是退化态、online softmax 是满配态,二者走相同 lowering、只是 merge 不同**:

```
online softmax:  update: s=Q·Kⱼᵀ; m'=max(m,rowmax s); c=exp(m-m'); p=exp(s-m'); l'=l·c+rowsum p; acc'=acc·c+p·Vⱼ
                 merge:  m=max(mₐ,m_b); l=lₐe^(mₐ-m)+l_b e^(m_b-m); acc 同式;  finalize: acc/l
sum(matmul 切 k):update: acc+=tile;  merge: a+b;  finalize: —
```

**两种"加权"别混(规约 ≠ 裸 `sum`,但加权不在 `finalize`)**:`merge` 里的 `e^(mᵢ-m)` 是**对齐 max 基准**的 rescale(各 partial 的 `l/acc` 在自己局部 max 下算,基准不同不能裸加),贯穿整个规约;`finalize` 的 `acc/l` 才是 softmax 的归一化除法。rescale 必须落在 `merge`——依赖合并时才知的相对 max 差、running max 每步变,不同基准的 `Vⱼ` 一旦混进同一个 `acc` 即不可分离 ⇒ **state 必须带 `m`**(只传 `(l,acc)` 算不出 rescale)。`sum` 退化态无 `m`、`merge` 裸加、无 `finalize`,正因它数据无关、不需对齐基准。

**一个抽象解决三件事**:在线化(去 op)、跨核无 barrier 合并(可结合 ⇒ 点对点树)、reduce 树拓扑自由重排。

## 2.3 两条主线互锁:reduction_state 三性质 = 三流水藏到 S0 之下的机制

结构主线(§2.1,无全局内存逼出 map+reduction_state)和性能主线(§1.4,钉在 S0)是同一套设计的两面。reduction_state 被 local memory 逼出的三性质,恰好就是让 S1/S2 藏到 S0 之下的机制:

| reduction_state 性质(结构逼出) | 对应的性能机制(性能要的) |
|---|---|
| **在线**(增量 `update`,不 materialize 整轴) | **S0∥S1 重叠**:权重 tile 流到就算,不等整块 |
| **可结合合并**(点对点 notify 树,**无 barrier**) | **S2 藏到 S0 之下**:跨核 merge 异步完成计数,不 stall 权重流 |
| **下游可融合**(partial 边冒泡边喂下游) | **中间值留 L1**:一个 map 的输出在 L1 直接喂下一个 map,不落 DRAM |

## 2.4 两个正交的轴:容量 streaming vs 分布 reduction

reduction 有两个**互不耦合**的轴,各由不同条件触发、各对应不同的 operation、各落到不同流水:

| 轴 | 触发条件 | 对应的 operation | 判据归属 | 流水 | DeepSeek 实例 |
|---|---|---|---|---|---|
| **容量 streaming(核内)** | 要遍历的轴装不下**本核 L1** | `update`(吃一块,state 恒定) | tiling / cost model | **S0 的流式节拍** | MLA 沿 S、FFN 沿 inter |
| **分布 reduction(核间)** | 归约轴被 **shard 到多核** → partial | `merge`(合 partial,notify 树) | placement | **必须藏好的 S2** | FFN down 切 k、MLA KV 跨核 |

- **streaming 的根因是容量,不是分布**:`softmax_v2` recompute(真实 kernel)是**单核**、零跨核,仅因归约轴装不下 UB 就 streaming。别把"要流式"误判成"要通信"。
- **一个 reduction 要不要跨核 = 它的归约轴是否绑定一个"必须分布"的大张量**(KV_cache 的 S / 被 shard 权重的收缩轴)。纯激活归约(RMSNorm 的 Σx²)→ **replicate-and-recompute**:每核 replica 输入冗余算,花的是空闲的 S1(藏在 S0 影子里),换掉会暴露到关键路径的 S2 跨核 reduce。**用空闲流水换关键路径,稳赚。**

## 2.5 因果链:放置 → partial → 通信

**核间通信的唯一来源**:map 在一个**被 shard 的归约轴**上产生 `partial`。没有 partial 就没有核间通信。**放置决定 partial,partial 决定通信。** 这条因果链是第三、四部分一切讨论的脊梁。

`shard` ≠ `partial`(最易混的一处):**`shard` = 切存储**(每核一块完整、最终的片段,如权重 / KV,无需归约);**`partial` = 切计算**(每核一份欠一次归约的部分和,如 split-k matmul 输出 / 跨核 attention 局部 state,**必须** reduce 才能当 dense 用)。权重 / KV 是 `shard`,不是 `partial`;`partial` 是"算出来还没归约"的负债。

---

# 第三部分 · 具体实现:编程的三层分工

## 3.0 对照 · Groq / Cerebras 的编程界面 vs 本文三层

三层分工(用户 DSL / ddf IR / tile IR)不是凭空设的;把它放到 Groq、Cerebras 两个极端之间看,本文中间档(**用户只注权重 placement、编译器 derive 激活 + collective**)的位置才显出来。两家都是"**高层 ML 框架(编译器自动)+ 低层自定义 kernel**"两档,但边界与哲学迥异。

**Groq —— 编译器 cycle 级全静态调度,用户几乎不碰并行**:
- **高层 GroqFlow**:`groqit(model, inputs)` 吃 PyTorch / ONNX / Keras / sklearn / XGBoost,样例输入**定死编译期 max shape**(推理需 pad 到该 shape —— 同本文"静态 shape 优先")。六段流水(→ONNX → 优化 → 算子支持检查 → FP16 → compile → assemble)产 IOP + 可调用 `GroqModel`。用户管 shape / flag / **多芯拓扑**,编译器管**跨芯切分 + 指令生成 + 全部调度**。
- **低层 GroqAPI**:手动静态调度所有 op、手分 VXM ALU / MXM plane / MEM,producer-consumer 流式。
- **机制**:确定性 ISA + 功能切片(VXM/MXM/SXM/MEM/ICU)、每 lane ≤64 stream 东西向流动;无 cache、无动态仲裁 → 编译器知每条指令延迟、做**时间×空间二维调度**,整图排到每周期,**没有运行期同步层**(比 KPN 更硬)。对外的 GroqCloud 是 OpenAI 兼容推理服务(消费层,非芯片编程界面)。

**Cerebras —— 两条截然不同的路**:
- **高层 CSoft / `cerebras_pytorch`(cstorch)+ appliance**:写**普通 PyTorch**(同单卡、不手动 sharding),选 CS 节点数,分布式由 appliance 隐藏。**底层本质是 XLA**——改 PyTorch-XLA 后端、**LazyTensor 整图 trace** → CIRH(Cerebras IR-High)→ 算子融合 + 多面体自动 kernel 生成 + wafer placement → **AOT 编出整图**(静态 shape 优先、动态 control flow 受限)。两模式:**Pipelined**(≤~1B 参数,权重全驻 WSE、按层空间铺开 = 模型并行)/ **Weight Streaming**(大模型,权重逐层从 **MemoryX** 流入、数据并行,**SwarmX** 广播权重 / 聚合梯度,优化器跑在 MemoryX)。
- **低层 CSL + SDK**:C-like、**dataflow**。程序员**显式**做三件事——① 把每 PE 代码摆到 **PE 矩形**(layout);② 声明 **color(虚拟通道)** + wavelet 路由;③ 写 **task** 绑 color,**wavelet(32-bit 包)到达即触发**;host 用 **SdkRuntime** 装载 / 流数据。即低层"**placement + 路由 + 触发全手写**"。
- **机制**:几十万个 48KB PE 上的空间 dataflow,数据到达触发计算,通信是显式 color 路由。

**精髓 · 两家给 AI 开发者的入口都是「导一张已知算子的图 + AOT 编」,不给写算子的能力**:Groq 高层**以 ONNX 为中心**(`groqit` 先转 ONNX 再编,且有显式"**算子支持检查**"——不在支持集里就卡住);Cerebras 高层**本质是 XLA**(PyTorch-XLA 后端 + LazyTensor 整图 trace → CIRH → AOT)。两者的 AI 开发者都只是"**提交一张由已知算子组成的图**",**没有在带内写新算子的途径**——真正能手写 kernel 的只有专家 / HPC 旁路(Groq **GroqAPI** / Cerebras **CSL**),AI 开发者根本不碰。**这恰是本文三层要补的空位**:把"**算子开发者写算子**"做成一等公民——档0/1 DSL + **档2 注册自定义 `reduction_state`**(声明式、verifier 守门,§3.1 / §3.3.4),分布交给 ddf IR、核内计算复用第三层 tile IR。于是三家分三类:**Groq / Cerebras = 导图编译(用户不写算子)** | **CSL / GroqAPI = 全手写(专家旁路)** | **本文 = 半自动算子授权(用户写算子语义 + 编译器 derive 分布)**。

**三层放在中间看**:

| | 高层入口 | 低层 kernel | 谁排调度 | placement / 通信谁定 | 执行模型 |
|---|---|---|---|---|---|
| **本文 WSE** | 用户 DSL(DTensor 名词 + schedule 动词) | PTO/AscendC tile IR(复用) | 编译器(cost-model 搜索) | **用户注权重、编译器 derive 激活 + collective** | **KPN 异步 + 完成计数** |
| **Groq** | GroqFlow `groqit()`(自动) | GroqAPI(手排静态调度) | **编译器,cycle-exact 全静态** | 编译器全包(含多芯切分) | **全静态确定性**(无运行期同步) |
| **Cerebras 高层** | 标准 PyTorch + appliance | — | 编译器(pipelined / weight-stream) | appliance 隐藏 | 框架托管 |
| **Cerebras 低层** | — | **CSL**(C-like dataflow) | 程序员手写每 PE | **程序员手定** PE 矩形 + color 路由 | **数据触发 dataflow**(wavelet) |

**三点判断**:

1. **"用户放权重、编译器放激活"两家都无对应**:Groq 高层 = 编译器放一切(连权重放置都不注);Cerebras 低层 = 程序员放一切(连路由都手写)、高层 = 框架全隐藏。**本文的中间档是独有折中**——既不收走放置权,也不把路由丢给人。
2. **确定性来源决定要不要 KPN 这层**:Groq 靠硬件全确定 → 编译期 cycle 级排、**无异步**(比 KPN 硬);Cerebras 低层 wavelet 数据触发 dataflow **最接近本文 KPN**,但 placement + 路由全暴露;**本文居中**——KPN 异步 + 完成计数,但 collective 由编译器 derive、不手写(§3.1.1 / §3.3.6)。
3. **无"local DRAM 三层内存 / S0 屋脊线"对应**:Groq 纯 SRAM(无 ldram、无 S0);Cerebras 纯 SRAM + 片外 MemoryX(逐层流权重 ≈ 外部 S0,但仅 weight-streaming 模式、为容量非藏带宽)。故两家都没有本文"权重常驻 ldram、激活钉 L1、bound 在 S0"那套放置×驻留语言——呼应开头「定位」。

**来源**(编程界面,2026-06 核访,完整地址):
- Groq · GroqFlow 用户指南:https://github.com/groq/groqflow/blob/main/docs/user_guide.md
- Groq · GroqFlow 仓库:https://github.com/groq/groqflow
- Groq · Compiler 方案介绍:https://groq.com/meet-groq-compiler-solutions-for-a-symbiotic-software-hardware-ecosystem/
- Groq · TSP/LPU 架构详解:https://blog.codingconfessions.com/p/groq-lpu-design
- Groq · TSP ISCA 2020 论文:https://groq.com/groq-isca-paper-2020/
- Cerebras · CSoft 产品软件:https://www.cerebras.ai/product-software
- Cerebras · SDK 文档:https://sdk.cerebras.ai/
- Cerebras · CSL 上手(ALCF):https://docs.alcf.anl.gov/ai-testbed/cerebras/csl/
- Cerebras · Appliance Mode:https://www.cerebras.ai/blog/what-is-appliance-mode
- Cerebras · PyTorch on WSE:https://www.cerebras.ai/blog/supporting-pytorch-on-the-cerebras-wafer-scale-engine

## 3.1 三层总览 + 复用边界

```
第一层  用户 DSL(DTensor 名词 + schedule 动词 + reduction_state)        ← 新建
第二层  分布数据流 IR / ddf(placement / movement / 完成计数 / notify链 / stream)  ← 新建(本架构独有层)
第三层  PTO-like tile IR(matmul_tile / vector / valid-region;ops-nn/matmul Cmct Stream-K + AscendC) ← 复用
        bisheng / 后端
```

**新建的只有第二层**(local-DRAM 私有层 + mesh 距离 + 跨核完成计数 + dataflow 投影);第三层核内 map 计算复用 PTO(matmul 用 `ops-nn/matmul` 的 Cmct Stream-K)+ AscendC。第二层名为 **分布数据流 IR(ddf)**:256 核下拓扑已降二阶、"mesh"误导,ddf 直点这层两件一阶事——**分布**(placement / partial / residency)+ **数据流**(streaming / 完成计数 / 无 barrier)。

**贯穿原则:用户放权重,编译器放激活。** 极限性能不来自人手写低层(256 核 + 非确定异步下手排 route/buffer/sync 易死锁),而来自**编译器搜索 + cost model**;用户只约束搜索空间(注解),不接管调度。**一套语言、三档注解**:

- **档0 算法**:纯 tensor 程序,编译器全权调度。
- **档1 `@schedule_hint`**:tile / collective 算法 / fusion 边界 / 流水深度 / **权重放置意图**(`@shard("k")` vs `@shard("n")`)。注解非第二语言,**不改通信结构**。
- **档2**:注册自定义 `reduction_state`(声明式,受 verifier 约束)。

**绝不暴露命令式 send/wait/allgather**——它们只是 reduction 的 lowering 产物。执行模型 = **KPN**(每核独立 streaming + 点对点完成计数 + 无 barrier + 无环 ⇒ deadlock-free by construction);"MPMD"是 dataflow 图投影到每核**涌现**,非声明。

### 3.1.1 执行模型 = KPN(为什么不是 SPMD,也不是手写 MPMD)

**KPN = Kahn Process Networks**(Kahn 1974):一组顺序进程,只经**单向 FIFO 管道**点对点通信,**读空即阻塞,且不准探测管道空否**(禁止"谁先到用谁"的非确定 select)。这条限制换来**确定性**——每条管道的输出序列只是输入与进程定义的函数,**与调度 / 时序 / 各核快慢无关**(每进程 = stream 上单调连续函数,网络行为 = 最小不动点);且**无环 KPN 不可能死锁**(总有进程输入就绪)。

256 核全异步、无 barrier,最怕竞态 / 非确定 / 死锁;KPN 恰好**给异步并行的吞吐,同时白送顺序执行的确定性 +(无环时)无死锁**。逐条落到 ddf:

| KPN | ddf 对应 |
|---|---|
| process(顺序进程) | 每核一个独立 streaming 进程 |
| FIFO channel(点对点) | `move.write_notify`(本核 L1→远端 L1 + 累加远端 counter) |
| blocking read,不准测空 | `wait %c,%N` / `on_arrive`:等 counter 到阈值才推进,无命令式 select |
| 确定性 | 到达顺序无关(§3.3.7);merge 标 `@associative @commutative` |
| 无界 FIFO → 有界 + 背压 | 父给孩子留固定小 slot;counter 配平(§3.3.8 规则6) |
| **无环 ⇒ 无死锁** | §3.3.8 规则8 |

**乱序到达 vs 确定性**:严格 KPN 靠 FIFO 顺序拿确定性;本架构**故意允许 partial 乱序到达**(快核先上 reduce 树、不等慢核 = S2 藏 S0 之下的性能关键,§3.3.7),靠 **merge 的 `@associative` + `@commutative`** 把确定性补回(到达序任意、合并值唯一——**严格说这对固定 reduce 树 + 可交换 2-路 merge 成立(bitwise);§3.3.7 数据驱动 allgather 的"按源到达序 P-ary fold"因括号化随到达序变,bitwise 复现需另固定 drain 序**)。这正是 §3.3.2 两种边的分工:**`token`** = 1-to-1 SSA 依赖 ≈ 纯 FIFO 管道;**`counter`** = N-to-1 扇入,用**代数性质替 FIFO 顺序**保确定。

**SPMD / MPMD / KPN 的定位**(易混,务必分清):

- **不同核 local shape 不同 ≠ MPMD**:那只是 `for t in my_tiles`、`my_tiles` 逐核不同的**循环上界**差异 = 标准 SPMD(同段代码、数据相关 trip count)。ragged 切分(§3.3.9)落在最靠 SPMD 的一端,不构成 MPMD。
- **本架构不按 SPMD/MPMD 框,而是 KPN**:你**从不写 per-core 程序**,只写算法 + 权重 placement;编译器推出 dataflow 图、投影到各核。执行层面各核指令流**可不同**(reduce 树根做 merge+finalize+broadcast、叶只 stream+notify;ratio-4 层有 indexer 核、ratio-128 没有)——横看"像 MPMD",但这是**投影涌现、非声明**;拉开 MPMD 感的是**结构角色**(根 / 叶、indexer)而非 shape。
- **没有 blockDim**:"给某个 matmul 指定用多少核"是 launch-kernel 心智(AscendC blockDim),本模型无此物——核数是 placement 的 **derived 结果**、且受 §1.4"不让核闲"约束。故"**两个 matmul 用不同核集能否一个 kernel 表达**"是伪问题:整层是**一个 persistent mega-kernel**(§1.4),collective(`cc.*`)是图**内部节点、非 kernel 边界**,而 `repl` 落全 mesh、gather/reduce 后下游从全局 repl 重切 —— 异核集无处落脚。

### 3.1.2 对照 · DTensor:借名词、弃执行模型、反成本假设、补两轴

第一层(§3.2)的"名词系统"直接借自 PyTorch **DTensor**(分布式张量),但**只借名词、不借动词**:执行模型换掉、成本假设整个反过来,再补两根 DTensor 结构上没有的坐标。这不是风格选择,是"无全局 HBM、bound 在 S0"逼出来的。

**(1) 借了什么(名词,可直接对上)**

| DTensor | 本文 | 关系 |
|---|---|---|
| `Shard(dim)` / `Replicate()` / `Partial(op)` | `shard<axis>` / `repl` / `partial<axis,op>` | **几乎同义**(本文另加 `stream<axis>`、把 `gathered` 显式化) |
| sharding propagation(op 把入 placement 推出 placement、自动插 collective) | §3.3.6 放置传播 → 集合通信 | **同思想**:用户注权重放置,reduce/allgather 自动 derive、**永不手写** |
| 单卡写法 + placement 注解 | 档0/档1 DSL(§3.2) | **同入口**:`wse.matmul(x,w)@shard("n")` 就是 DTensor 心智 |

到这一层,FFN **策略 A**(§4.4.2:w1/w3 `Shard<inter>`、x `Replicate`、matmul 传播出 `Shard`、w2 切收缩轴出 `Partial`→`redistribute(Replicate)`=all-reduce)**DTensor 能一字不差地表达**。借的就是这套。

**(2) 丢了什么 + 反了什么(动词与成本,机制级分叉)**

| 维度 | DTensor | 本文 WSE | 为什么必须不同 |
|---|---|---|---|
| **执行模型** | **SPMD + eager + BSP**:每 rank 同程序、逐 op 跑、collective **同步阻塞** | **KPN**:异步 dataflow、点对点完成计数、**无 barrier**;MPMD 是投影涌现(§3.1.1) | 256 核单 token 延迟,同步 barrier 把 S2 顶上关键路径 |
| **成本假设** | materialize / replicate / allgather **便宜**(HBM 充裕、互联快)→ 随意 `redistribute` | 三者**昂贵**;**sharded / streaming 才默认**,materialize 是例外 | bound 在 **S0 = local DRAM→L1**;任何落地都偷 S0、塌屋脊线(§1.4 驻留铁律) |
| **内存层次** | 只有"在设备上"(=HBM)一层;placement 是**唯一**分布坐标 | 类型多一根正交坐标 **STORAGE = l1/ldram/batch**(§3.3.2);`shard<k>@ldram` 与 `repl@l1` 自由组合 | 无全局 HBM、**只有 L1 跨核可寻址、ldram 私有**——分布与"住哪层"是两件事 |
| **归约抽象** | `Partial` = 一个**已 materialize、欠一次 all-reduce** 的张量 | `reduction_state` = **online reduction monoid、在线流式**,sum 退化态 / online-softmax 满配态(§2.2 / §3.3.4) | "看完整轴才出结果"的算子(softmax/RMSNorm)在 local memory 必须流式、不能先 materialize |
| **两根轴** | 只有**分布**一根(placements) | **容量 streaming(`update`,核内,装不下 L1 触发)** 与 **分布 reduction(`merge`,核间,partial 触发)** 拆开(§2.4) | 容量 streaming 是单核的事(`softmax_v2` recompute 零跨核),DTensor 丢给 kernel 循环、不进类型 |
| **collective 形态** | `redistribute` = **同步 collective 调用** | reduce = **无 barrier notify 树**(§3.3.7);gather = **send-as-produced**(§4.4.2 策略 B) | 要把 S2 藏进下段 S0,只能异步、到达即算 |
| **拓扑** | 逻辑 mesh、基本拓扑无感 | 物理 2D NoC;带宽上二阶,但 **reduce 尾延迟里一阶**(mesh-aware tree,§5.7) | 真实 14KB all-reduce 是延迟约束、看跳数 |
| **正确性** | 靠 SPMD 锁步 | **KPN + verifier:死锁自由 by construction、`@associative + @commutative` 保确定**(§3.1.1 / §3.3.8) | 异步无 barrier 必须另给确定性证明 |

**(3) 落到 FFN(§4.4.2):DTensor 表达得了什么、表达不了什么**

- **表达得了**:策略 A 的 placement + 传播(`Shard×Replicate→Shard`、切 k→`Partial`→all-reduce)——这是它的强项。
- **表达不了**(全是本文加的):
  1. 沿 inter **流式不 materialize** + partial 全程 **L1 驻留不 spill**(DTensor eager 会把中间 `h[3072]` materialize);
  2. 末端 reduce 是**异步 notify 树**而非同步 all-reduce,且 Stream-K 跨块 partial 落点 **workspace→mesh** 这种"随内存模型迁移"DTensor 没有 ldram/workspace 概念去谈;
  3. 策略 B 的 **send-as-produced + 到达即算**——DTensor 的 `redistribute` 是**阻塞 all-gather**,表达不了"算一段发一段、收一段算一段"的楼梯;
  4. 最关键:**attention 的 online-softmax over sharded S**——DTensor 只能"materialize scores → softmax → reduce",在 WSE 上非法(§2.2 硬约束),本文用满配态 monoid 一等表达。

**(4) 一句话**:**DTensor 是"有全局 HBM、collective 便宜"世界的分布张量名词系统;本文搬来当第一层词汇,但因 WSE 无全局 HBM、bound 在 S0,必须反转成本(streaming/sharded 默认、materialize 例外)、换执行模型(KPN 异步 vs BSP 同步)、补两根 DTensor 没有的坐标——内存层次 `STORAGE` 与在线流式归约 `reduction_state`。借名词、弃动词、反成本、补两轴——这就是全部差别。**

**承上启下**:§3.2 即据此"只取名词"落到第一层 DSL 的具体写法。

## 3.2 第一层:用户 DSL

DTensor 只当**名词系统**借用:placement 代数(`Shard`/`Replicate`/`Partial`/`Gathered`)+ sharding propagation。**用户写 `matmul`,partial 与 reduction 由 placement 自动推出**:收缩轴 sharded ⇒ 输出 `partial` ⇒ 下游需 resolved ⇒ 自动插 reduce(decode 默认 all-reduce→repl);切输出轴 ⇒ `shard`,不插 reduce。用户不写 reduce/allgather。**不借** DTensor 的执行模型(BSP/eager、可随意 materialize、拓扑无感),其成本假设在本架构是反的(materialize/replicate/allgather 昂贵,sharded/streaming 才默认)。

完整一层的 DSL 见 §4.4。

## 3.3 第二层:ddf IR

> **本节阐述 ddf 的设计原理与分工**(类型系统 / 指令族 / `reduction_state` 枢纽 / 放置传播 / 核间通信机制的**为什么**);**完整指令集逐 op 表、verifier 全条目、可执行 ddf 用例**见 `ffn-flash-ring-opus-code.md` **§7(规范手册)** + **§1–§3(四场景 ddf 实例)**——本节持原理,ffn 持规范全本。

### 3.3.1 记号约定(`ddf.<族>.<op>`)

指令按"族"前缀分类,前缀即角色:

| 前缀 | 角色 | 流水 | 例 |
|---|---|---|---|
| `ddf.move.*` | 数据搬运(DRAM↔L1、L1→远端 L1) | S0 / S2 | `move.dram_to_l1`、`move.write_notify` |
| `ddf.k.*` | 核内 map 计算(**k**ernel,降第三层 tile IR) | S1 | `k.matmul`、`k.rowsum`、`k.mul` |
| `ddf.cc.*` | **c**ross-**c**ore 跨核 collective(消解 partial) | S2 | `cc.reduce`、`cc.allgather`、`cc.broadcast` |
| `ddf.stream` | 沿某轴流式消费(容量 streaming,携 state) | S0∥S1 | `stream axis=S` |
| `ddf.reduce_op` | 注册 online reduction monoid(四个 operation) | — | `@online_softmax`、`@sum` |
| `ddf.resident.*` | 权重驻留表 / 查表(不搬运) | — | `resident.lookup` |
| `ddf.wait` / `on_arrive` | 完成计数同步(非顺序栅栏) | — | `wait %c,%N` |
| `ddf.kernel.*` | kernel 生命周期 | — | `kernel.persistent`、`kernel.complete` |

类型名(`!ddf.*`):`dtensor`(分布张量)、`counter`(完成计数器)、`wref`(权重句柄)、`l1buf`(L1 槽)、`token`(异步依赖令牌)。**用户只在第一层写 DSL;这些 `ddf.*` 全是编译器生成的第二层产物,专家读它诊断瓶颈、不手写。**

### 3.3.2 类型系统

```
!ddf.dtensor< SHAPE, DTYPE, PLACEMENT, STORAGE [, QUANT] >
```

- **SHAPE = 全局逻辑形状**;每核 local shape 由 `(SHAPE, PLACEMENT)` 推导(`[7168,16384]` + `shard<1:mx>` ⇒ 每核 `[7168, 16384/P]`)。用户按全局 shape 写,编译器算切片。
- **PLACEMENT**(跨核怎么分):`repl` | `shard<axis:mesh_dim>` | `partial<axis,op>`(未消解部分和) | `gathered<owner>` | `stream<axis>`(不 materialize、流式消费)
- **STORAGE**(核内住哪层,= §1.3 三层内存):`batch | l1 | ldram`(`batch` 是对外 I/O 出口,计算模型先忽略、假设 I/O 在 `l1`)
- **DTYPE**:f16/bf16/f8e4m3/f8e5m2/i8/i32/f32  **QUANT**(一期即留):`mx<block=32>|int<scale,zp,group>`,供 matmul 融合 dequant

**PLACEMENT(跨核怎么分)与 STORAGE(核内住哪层)是两个正交坐标**,自由组合:`shard<k>@ldram`(权重)、`shard<0:S>@ldram`(KV)、`repl@l1`(输入激活)、`partial<k,sum>@l1`(split-k 输出待归约)。

**`shard` ≠ `partial`**(§2.5):

| | 含义 | 重建真值 | 谁是 | verifier |
|---|---|---|---|---|
| `shard<axis>` | **切存储**:每核一块完整、最终片段 | concat,**无需归约** | 权重、KV_cache | 直接可用 |
| `partial<axis,op>` | **切计算**:每核欠一次 `op` 归约的部分和 | reduce(op),**必须归约** | split-k 输出、跨核 attention state | 当 dense 用前必经 `cc.reduce`/`cc.allgather` |

**激活的驻留 + 放置规则**:输入 / 中间激活默认 `repl@l1`(常驻、不 spill);matmul 切分改 placement 但**不改 residency**——split-n ⇒ `shard<n>@l1`,split-k ⇒ `partial<k,sum>@l1`。三者都 `l1` 常驻。

```
%x      : !ddf.dtensor<[7168],      bf16,  repl,       l1>     // 单 token 激活,replica
%kv     : !ddf.dtensor<[S,512],     bf16,  shard<0:S>, ldram>  // MLA 压缩 latent,沿 S 切
%wo_b   : !ddf.dtensor<[7168,16384], f8e4m3, shard<1:mx>, ldram, mx<32>>  // 输出投影,收缩轴(16384=head·group)切
```

辅助类型:`!ddf.counter`(完成计数器,用户不可见)、`!ddf.wref`(权重句柄)、`!ddf.l1buf`(L1 槽)、`!ddf.token`(异步依赖令牌)。

> **`token` 与 `counter` 是两个概念、不合并**:`token` = SSA 数据依赖边(1-to-1:值就绪、喂一条依赖);`counter` = 扇入完成计数(N-to-1:N 个可能跨核的 producer 累加,阈值 N 触发一个 waiter)。arity 与 lowering 不同(token 是 dataflow 图调度边;counter 是 `write_notify` 写的硬件完成计数,受 §3.3.8 规则 6 配平约束),合并会把点对点依赖与多源扇入混为一谈。

### 3.3.3 指令集

异步 op 返回 `token` 并(需要时)累加 `counter`。**三流水归属**:`move.dram_to_l1`=S0、`k.*`=S1、`cc.*`/`write_notify`=S2。两个关键机制埋在语义里:`move.dram_to_l1` 的"多 outstanding、与计算并发"是 S0∥S1 重叠的实现;`cc.*`/`wait` 的"异步完成计数、非顺序栅栏"是 S2 藏到 S0 之下的实现。

**Residency**:`ddf.resident.table @w {...}`(编译期已知地址);`ddf.resident.lookup @w[%leid],"up"`→`wref`(运行期传 id 查表拿 handle,不搬运;expert shard 同构 ⇒ indexed lookup,正合 DeepSeek 256 expert)。

**Movement**(显式异步,完成计数):

| Op | 语义 |
|---|---|
| `ddf.move.dram_to_l1 %src,%buf` | local DRAM→本核 L1,多 outstanding,与计算并发;incr counter |
| `ddf.move.write_notify %src,%dst_core,%slot,%ctr` | 本核 L1→**远端 L1** + 完成累加远端 ctr(=NVSHMEM put-signal);**低层原语,用户碰不到,仅 reduction lowering 用** |
| `ddf.move.batch_bcast / batch_store_slice` | 对外 I/O 边界原语;**decode 计算模型假设 I/O 已在 L1、先不用**,保留备用 |

**Sync**(完成计数,非顺序栅栏):`ddf.wait %c,%N`(等 counter≥N,顺序无关);`ddf.on_arrive %c,%N {}`(数据驱动,到达即触发)。**流式 allgather 另有带来源标签变体 `ddf.on_arrive %stream as (%src,%seg)`**(§3.3.7 数据驱动 allgather):counter 只数"来了几个",source tag 才知"谁来了"、能按源配权重。

**Compute**(map,降第三层):`ddf.k.matmul`(可带 `dequant`/`acc=`)、`k.act/ew/add/max/exp/sub/mul/div/rowmax/rowsum/rsqrt/epilogue`。输出恒 `l1`、本核作用域。

**Cross-core collective**(§3.3.6 专讲):`ddf.cc.reduce`(算术 combine,partial→resolved;`out=repl` 为 all-reduce、`out=shard<n>` 为 reduce-scatter)、`ddf.cc.allgather`(移动 combine,shard→repl)、`ddf.cc.broadcast`。

**Kernel**:`ddf.kernel.persistent @f(...){... ddf.kernel.complete group=}`(complete = 组内 counter + 顶层稀疏全局 event,**不要全局 barrier**)。

### 3.3.4 枢纽:`reduction_state`

**硬约束**:所有归约必须在线 / 流式;"必须看完整轴才能出第一个结果"的算子非法。让它合法 = 写成 online reduction monoid(§2.2)。**注册要求**:`merge` 标 `@associative`(编译器自由重排树)、`@commutative`(允许乱序到达);`state` 恒定大小;四个 operation 的 body 降第三层 tile IR。

`update` 与 `merge` 服务两个正交轴(§2.4):`update` 由"轴装不装得下 L1"触发(容量,= S0 节拍);`merge` 由"`partial` 是否存在"触发(分布,= S2),而 `partial` 是否存在取决于归约轴是否绑定必须分布的大张量。编译器**独立**开两个开关。

**自定义 `reduction_state` 开放注册(档2),verifier 守门**:用户可注册任意归约,合法当且仅当 state 恒定大小、`merge` 标 `@associative`、四个 operation **纯本地**(不含 I/O、不引用别的核、不分配无界 state)。边界 = **声明式可结合归约,不是命令式通信**(能写"怎么合"、写不了"发给哪个核");跨核 lowering 是编译器的事。

**两遍流式(RMSNorm / 标准 softmax)由编译器自动识别,无 `two_pass_stream` 关键字**:`finalize` 需先拿到整轴全局 state 再逐元素 rescale ⇒ 两遍(RMSNorm 的 Σx²、标准 softmax 的 max+sum);online softmax 把 rescale 折进 running acc ⇒ 单遍。第二遍代价由容量决定(同 streaming 判据):轴装得下 L1(decode 的 H)⇒ 本地再读一遍、免再 stream;装不下 ⇒ 重发 S0 再 stream。

`ddf.stream` 携带 state(MLA 沿 S):

```mlir
%S = ddf.stream axis=key, tiles=%n, reduce=@online_softmax(%Q) {
^stage(%i, %st):
    %c=ddf.counter; %Kj,_=ddf.move.dram_to_l1 %K[%i],incr %c; %Vj,_=ddf.move.dram_to_l1 %V[%i],incr %c
    ddf.wait %c,2
    ddf.yield (ddf.reduce.update @online_softmax, %st, (%Kj,%Vj), %Q)
}   // 出口=本核局部 state;每核独立推进自己的 tile,无核间同步
```

carried state 全程 **L1 驻留可重写**(acc 后期被 rescale),不可被 double-buffer 轮换;小(`m,l` 标量 + `acc:[d_v]`)。

### 3.3.5 matmul 三种切分 × partial

`Y[m,n]=Σₖ A[m,k]·W[k,n]`,沿哪根轴切,性质完全不同:

| 切 | 每核得 | 输出 placement | reduction? | DeepSeek 处 |
|---|---|---|---|---|
| **n(输出轴)** | Y 完整列段 | `shard<n>` | **无**,纯 map,结果就位 | FFN up/gate(出 `shard<inter>`)、QKV |
| **k(收缩轴)** | `partial<n>` | `partial<k,add>` | **sum**(reduction_state 退化态) | FFN down(收缩 inter) |
| m(batch) | Y 完整行段 | `shard<m>` | 无 | 单 token m=1,不适用 |

两类 k 累加分清:**核内 k 累加**(本核那段 k,weight tile 流进来累加,不出核 = `stream`+`k.matmul acc=`,第三层 Cmct 的核内 L0 累加)vs **跨核 k 累加**(k 切多核,每核只得 partial,核间再合 = `cc.reduce` notify 树)。

### 3.3.6 放置传播 → 集合通信:怎么推导出来的

集合通信不是手插的,是 **placement 传播的产物**。给定权重切分,每个 op 把输入 placement 映射到输出;`partial` 撞上"需要它被解析"的消费者时,**唯一地**插入解析它的那条 collective。

**(1) 传播规则(op 的 in → out)**

| op | 输入 | 输出 placement |
|---|---|---|
| matmul 切 n(列并行) | `repl × shard<n>` | `shard<n>`(无通信) |
| matmul 切 k(行并行) | `shard<k> × shard<k>` | `partial<k>`(欠 reduce) |
| 逐元素(silu/mul/add) | 同形 | 保持(`repl→repl`、`shard→shard`) |
| 沿 sharded 轴归约(RMSNorm/softmax over 被切轴) | `shard<axis>` | `partial<axis>`(欠 reduce) |
| 沿 repl 轴归约 | `repl` | `repl`(本地,无通信) |

**(2) keep-shard 还是先 allgather?判据看下游怎么用那根 sharded 轴**

| 下游对 sharded 轴的消费 | 决策 |
|---|---|
| 沿该轴**收缩**(下一个 matmul 切 k) | **保持 shard**(被收缩吃掉,末端一次 reduce) |
| **逐元素 / 本地** | **保持 shard** |
| 需要该轴做**归约** | 不 gather,**走 reduce**(算术,partial→repl) |
| 需要该轴**每元素复制到每核**(下游要完整向量) | **先 allgather**(移动) |

decode 一层默认全部"保持 shard":up/gate 的 `shard<inter>` 被 down 收缩吃掉、attention per-head context 被输出投影的 head 收缩吃掉。**唯一会强制 allgather 的是主动选 split-n**(前端 gather 中间张量、末端无 reduce)。所以 "keep-shard vs allgather" = "split-k(末端 reduce)vs split-n(前端 gather)" —— 是 **reduce(算术,搬小结果)和 gather(移动,搬大中间量)之间的 cost-model 抉择**。decode 默认 split-k+reduce:中间量大、gather 贵且抢 L1/S0,结果小、reduce 便宜。

**(3) 决策落在第二层,分两半**

- **能不能保持 shard(legality)= 类型系统 / placement 传播**:由 op 语义 + 生产者 placement 纯推导,无自由度。
- **该不该保持 shard(choice)= cost model**:比 gather 移动量 + L1 占用 vs reduce 的 partial 大小 + 关键路径。`cc.reduce` / `cc.allgather` 作为 lowering 产物只在这一层出现。

用户在第一层只用档1 注解给**权重**放置意图,**永不手写 `allgather`/`gather`**;第三层完全看不到。**激活的 placement(含 keep-shard 还是 gather)永远是 derived,不是 authored**——手写 = 重引入命令式 send/wait。

### 3.3.7 核间通信:三原语 + 机制 + 成本

**三原语,三角色**:

| 原语 | combine 类型 | placement 变换 | DeepSeek 处 |
|---|---|---|---|
| `ddf.cc.broadcast` | — (分发) | `* → repl` | reduce 的逆;层入口 x 已 repl@l1,核内不触发 |
| **`ddf.cc.reduce`**(`out=` 定形态) | **算术**(核上加 / online-softmax merge) | `partial<k> → repl`(all-reduce,decode 默认)/ `→ shard<n>`(reduce-scatter,大张量) | MLA S 合并 / 输出投影、FFN down |
| `ddf.cc.allgather` | **移动**(无算术) | `shard → repl/gathered` | FFN split-n 备选 |

**cc.reduce 解析成什么:decode 默认 all-reduce→repl。** `out=repl`(all-reduce)= reduce 到根 + 沿同一棵树广播回(各 O(log K)):单 token 残差流是 repl 且小(hidden 7168≈14KB),解析成 repl 后**下一层 RMSNorm/residual 直接可用,层间不用再 gather**。`out=shard<n>`(reduce-scatter)= 大张量变体:省 L1,但下游若要完整向量还得再 all-gather = 等于一次 all-reduce 拆两段,只在"输出大 + 下游本就 sharded 同轴"(prefill / 大 batch)才划算。

**机制 = 纯 notify 链,无 barrier**。收缩轴切 K 核,每核算局部 state,沿编译器选的树两两 merge:

```mlir
// 叶 c1: %S1=stream{...}; write_notify %S1 -> c0.slot[1], incr c0.ctr0  // 完事,不等人
// 内 c2: %S2=stream{...}; wait %ctr2,1; %S23=merge(%S2,slot[1]); write_notify %S23->c0.slot[2],incr c0.ctr0
// 根 c0: %S0=stream{...}; wait %ctr0,2; %r=merge(merge(%S0,slot[1]),slot[2]); finalize(%r)
```

**无 barrier**:每个 `wait` 只盯自己 counter、只被直接孩子累加,无关核不参与;到达顺序无关;依赖结构是树非栅栏,关键路径 `O(log K)`(256 核 = 8);merge 可结合 ⇒ 编译器随便搭树;背压免费(父给孩子留固定小 slot)。**all-reduce 变体** = 上面这棵 reduce 树 + 根 finalize 后沿同一棵树广播回(再一程 O(log K))。**4 核完整走查见 `wse_reduction_state_dataflow.md`。**

**`@online_softmax` 比 `@sum` 每节点多付什么(树拓扑 + `write_notify` 底座两者共用,只换节点运算与 state)**:每节点(每行,`d=d_v`)——`@sum` = `acc` 上 `d` 加;`@online_softmax` = `m=max`(标量)+ `e^(mᵢ-m)` 两次(标量 rescale 因子,max 占优一边 `=1` 可省)+ `acc` 上 `2d` 乘 + `d` 加(rescale-then-add)+ `l` 标量同式(`2` 乘 + `1` 加)。三判断:① **`exp` 不是大头**——只在标量 max 流、`O(rows)` 不随 `d` 放大;② 真正多出的是 **`acc` 的 rescale 乘法**(`2d`,类 axpy,有 FMA 则与裸加近);③ **通信量几乎不变**——state 只多带 `m,l` 两标量/行,相比 `acc[d]` 增量 ~`2/d`(`d=512` 时 0.4%),NoC 搬的仍是 `acc`。**更本质:`@sum` 数据无关(可硬连线 in-network reduce-add),`@online_softmax` 的 `merge` 数据依赖(rescale 依赖运行期 `m`)⇒ reduce 节点须可编程跑 max→exp→scale-add、不能用纯 add 引擎——这正是 `cc.reduce` 的 `@` 必须挂可注册 monoid(§3.3.4)、而非硬连 `sum` 的根因。** 算力增量(`2d` 乘 + 标量 exp)在 decode 访存 bound 下被 `acc` 搬运(S0/NoC)掩盖、不上关键路径。**GPU 实证**:torch decode 的 split-kv combine(`flex_decoding.py:433-460` 一趟 rescale-sum;`flash_attn/flash_api.cpp:326-356` 开 `out_accum/softmax_lse_accum`)把各 split partial 落**全局内存** accum buffer 再起独立 combine kernel 读回——又一个 §3.4 的 `workspaceGlobal_`;WSE 无 GM ⇒ 同一 `merge` 压成本节的 L1 reduce 树(无 GM workspace、无独立 combine pass)。

**成本 = S2 能不能藏到 S0 之下**:只要藏得进 S0(权重流)影子就不进关键路径;一旦暴露(同步、量太大、树太深),就把 S0 顶到一边、屋脊线塌。上面的 notify 树 + 完成计数正是为了让 S2 与 S0 重叠。判定:归约轴绑定必须分布的大张量(KV/被 shard 权重收缩轴)→ **值得付**;归约对象是小激活(RMSNorm Σx²)→ **改用 replicate-and-recompute**(§2.4)。

**reduce 树与 stream 尾段自动重叠**:叶核一算完**自己那段** stream 就立即 `write_notify` 送段状态上树(不等别人),快核 partial 在慢核还在 stream 时就开始两两 merge ⇒ 跨核重叠免费;段内不能预发(online softmax 的 running state 没算完不是合法 merge 操作数)。残留只有最后几核的 `O(log K)` 合并尾,藏在下一个算子 / 下一层的 S0 之下——不需调参。

**那 collective 自己要不要"内部切开 + 逐块 notify 与计算同步"?看切哪根轴,且 allreduce / allgather 答案相反。** 每个 collective 面对两根可切的轴 —— **归约轴**(被 sum/merge 的 k/inter)与**自由轴**(留下来的输出向量,hidden 7168 / gather 的 65536):

| | 沿归约轴切? | 与"产出本核这份数据的 compute"重叠? | 沿自由轴切 chunk 软流水? |
|---|---|---|---|
| **allreduce**(split-k,merge 带算术) | **禁** —— 本核 partial 整段 k 累加完才是合法 merge 操作数(每个 k-tile 都写满整个输出、online-softmax running state 未 finalize 不可合) | **不能** —— 输出被每个 k-tile 抹满,无元素能提前定稿 ⇒ **本核 stream 跑完才一次性 `write_notify`** | **可选**:大 payload(prefill `[seq,7168]`)把 7168 切 chunk,搬 chunk i ∥ merge i−1 ∥ 上跳 i+1;decode 单 token 仅 14KB、延迟由树深 `O(log K)` 主导 ⇒ **一发到底,每核只 notify 一次** |
| **allgather**(split-n,纯移动) | 无归约轴(每段已是终态片段) | **能** —— 本核算完一段(如一个 head)即发该段、同时算下一段 ⇒ **逐段 notify、与 matmul 重叠** | **可选**:同上,大 payload 才逐 chunk |

两条铁律收口"切不切 + 怎么 notify":① **归约轴永不内部切**(切了 partial 非法、结果错);② **notify 永远是"计数器被数据到达累加"**(本节 `wait` 只盯自己 counter),**不是与某一步 compute 的逐块阻塞握手** —— 即便逐 chunk / 逐段发,也只多触发几次 counter、无人 stall。故"内部切不切"是 **payload 大小的 cost-model 抉择、与正确性无关**:decode 路径上 reduce / gather 都"算完一次性发、藏进下一段 S0";只有 prefill / 大 batch 大 payload 才切自由轴做软流水。

**数据驱动 allgather:source-tagged peer-segment stream(上面 allgather 行"逐段 notify"的完整机制)**

`P≈250` 核做 allgather,语义上等价于每核把自己 shard 发给其它核;问题是能否"每个远端核**一整段**到齐就立刻算、既不等 tile 小块、也不等全体"。**能——但有个前置坑**:line 472 刚说"notify 永远是计数器被到达累加、`wait` 只盯自己 counter",而**裸 counter 只数"来了几个"、给不出"谁来了"**;偏偏 §4.4.2 的 `on_arrive(%hj from core %j)` 要按 `j` 去配本核 `w2[H_p, I_j]`——**必须知道 j**。所以流式 allgather 不是"allreduce 树原样套",要补四件:**① 把"来源"提成一等(counter 之外的第三态)② 用 fold contract 守门(谁能流式)③ 投递走 ring/bulk-HW 而非 all-to-all ④ 确定性与 verifier**。①② 修掉了 counter 撑不起 `from core %j` 这个洞,③④ 把它收回本文 ring(§6.5)与 decode-bulk/prefill-stream(本节)的既有框。

**① source tag 是一等语义,counter 仍只计数(= §3.3.2 token/counter 之外的第三态)。** 裸 counter 给不出来源,250 核下更不能让消费者从 counter 值反推谁来了。ddf 把流式 allgather 类型化为带 `(src_id, seg_id, epoch)` 的 peer-segment 事件流,`on_arrive` 取出 `(src, payload)` 再算:

```mlir
%hs = ddf.cc.allgather %h { async, granularity = peer_segment }
    : stream<peer_segment<src_id, segment_id, epoch, payload>>

ddf.on_arrive %hs as (%src, %h_src) { ... }   // 取出 src 才能配 w2[H_p, I_src]
```

lowering 从稳到省:

| lowering | 机制 | 评价 |
|---|---|---|
| completion queue(CQ) | notify 写 `{coll_id, src_id, seg_id, epoch}` 事件,消费者弹 CQ | 语义最干净,要硬件/ABI 支持带 payload 的 notify |
| 固定 `slot[src]` + ready bitmap | 来源核写静态 slot,notify 递增总 counter 并置 `ready[src]` | **一期推荐**:250-bit bitmap 极小、来源明确、好实现 |
| per-source counter | 每来源一个 counter/slot | 最直观但资源重、扩展差;只配小 P / 调试 |

**必带 `epoch`**:persistent kernel 跨 token 复用 slot,旧轮 notify 不能污染新轮 ⇒ `slot[src][epoch%depth]` + `ready_bitmap[epoch]`。**定位**:这是 §3.3.2 `token`(1-to-1 SSA)/`counter`(N-to-1 匿名计数)之外的**第三态——source-tagged N-to-1 完成事件**(= NVSHMEM put-signal 带 tag / CQ):line 472 的"纯 counter"只够 allreduce 树(扇入归约本就不关心是谁),**allgather 要按源配权重 ⇒ 必须带 tag**——这正是 §4.4.2 `from core %j` 落地所缺的那一笔。

**② 一个 L2 op,lowering 选形态(不拆两个 op);fold contract 守门。** review 提议把 allgather 拆成 `allgather_materialize`(→repl)与 `allgather_stream`(→stream)两个 op——**这点要修正**:L2 仍是 §4.4.2 那**一个** `cc.allgather { async }`,materialize 还是 stream 是 **lowering 按消费者 contract + regime 决定的产物**(呼应"L2 不变、bulk-vs-stream 是 lowering 的事";没人手写 L2,拆两个 authored op 等于把决策提前给不存在的作者)。两种形态保留为 **lowering 目标、非 L2 原语**。**门槛**:只有消费者能写成 `fold.init → on_arrive update → wait done → finalize` 状态机,才允许流式:

| consumer 形态 | 能否流式 / lowering |
|---|---|
| 沿 gather 轴 `sum/update/fold` | ✓ `on_arrive` 流式 |
| matmul 沿 gather 轴收缩 | ✓ `out += seg @ W_seg`(FFN-B down) |
| online-softmax / attention 状态合并 | ✓ `reduction_state.update/merge` 流式 |
| 逐元素、只碰本 segment | ✓ 保持 shard / segment-wise |
| random access / global reorder / top-k / 要同时看多段 | ✗ 必须先 `materialize`,或改算法 |

FFN-B 是合法例:`h_j`(来源核 j 的 inter 段终态)一到,配本核 `w2[H_p, I_j]` 立即 `out[H_p] += h_j @ w2[H_p,I_j]`——peer-segment 到达驱动的 fold,不是 allgather-then-barrier;attention 同形,fold state 由 `sum` 换 `online_softmax(m,l,acc)`。**那条 ✗ 里的 top-k 正是 §4.5 划出的"第四类控制流"**,本就一期不下硅——contract 这道门与既有 scope 边界自洽。

**③ 投递别用 all-to-all broadcast,按 regime 选 ring / bulk-HW(review 没碰)。** source-tag 是**消费语义**、与投递拓扑正交;但"250 核各自 broadcast"= all-to-all = P(P−1) 条流,2D mesh 撞 bisection 热点(§6.4 已判 ring 最优)。同一个 source-tagged stream 应 lower 成:**prefill = ring**(最近邻、每轮恰好到**一个** source-tagged 段、`on_arrive`-fold,= §6.5 环)、**decode = bulk-HW**(硬化 NoC 引擎 O(log P)、整块藏 S0)。**两道判断分工:contract 说"能不能流式",cost+topology 说"该不该 + 怎么送"**——decode 整 gather 仅 6KB,按源切 250 段 = 250× per-message 开销啃 24B(颗粒下界)⇒ **decode 不走流式、bulk 藏 S0**(= line 472 既有"decode 算完一次性发");只有 prefill 大段才 ring 流式。**contract 开门、regime 决定走不走**——正是本节既有 decode/prefill 两档的 allgather 版。

**④ 确定性:固定树本就 bitwise 稳,破的只是"按源到达序 fold"这一条(修正 line 245 适用边界)。** review 说"别默认依赖到达序拿 bitwise"——方向对,但要**分清**:line 245/459 的"到达序任意、合并值唯一"对**固定二叉 reduce 树成立**——每节点恰 2 入、fp `+` 与 online-softmax 2-路 merge **可交换(bitwise)**,括号化由**静态树**定死、与到达序无关(那里只靠交换律就够,结合律是给"编译器选树"用、非运行期)。**真正破 bitwise 的是这里新增的 P-ary 按源 fold**:`acc += f(h_j)` 按到达序左深累加,fp 不结合 ⇒ 括号化随到达序变 ⇒ 跨 run 不复现。**取舍**:默认**到达序**(数学正确 + 有界内存 + 满 overlap,推理够用);要 **bitwise 复现**则固定 drain 序(按 src_id,代价:丢按源 overlap)或留 per-source partial 走固定树(代价:P 份缓冲)。**背压按本文静态 ethos = 编译期定深 + verifier 静态查**(slot depth ≥ 最大 outstanding × epoch),**非 runtime credit**(后者只在承认动态速率时才需,§4.5 已排除)。verifier 新增四条:

1. `stream<peer_segment>` 每事件可静态推出唯一 `(src_id, seg_id, epoch)`。
2. `wait(done,N)` 的 N 与 producer 集合配平、slot/bitmap 覆盖完整不重叠(= §3.3.8 规则6 配平的 allgather 版)。
3. slot 生命周期:**编译期 depth ≥ 最大 outstanding(×epoch)、verifier 静态查**,保证 producer 不覆盖未消费 slot(静态调度、免 runtime credit)。
4. 吃流式 allgather 的 consumer 必须声明 `fold.update` contract(可结合;要 bitwise 另标固定序);不满足 ⇒ 禁流式、回退 materialize。

**一句话**:allgather 的 data-driven 版 = **source-tagged peer-segment stream + 满足 fold contract 的 consume-on-arrival**;`wait_all` 只在 finalize 出现、不作启动条件。它**不是新 collective**,是把上面 allgather 行的"逐段 notify"补足"**来源标签(①)+ fold 守门(②)+ ring 投递(③)+ regime 门控与确定性(④)**"——前两件 review 提对(补了我漏的 source-tag/epoch),后两件收回本文 ring(§6.5)与 decode-bulk/prefill-stream(本节)的既有框。

### 3.3.8 Verifier 规则(死锁自由 by construction)

1. 计算只写本核 L1;`matmul` 输入 `l1`;`dram_to_l1` 源 `ldram`/目标 `l1`。
2. **placement 闭合**:`partial` 被当 dense 消费前必须经 `cc.reduce`/`cc.allgather` 解析;`stream<axis>` 只能顺序消费。
3. **沿归约轴必须经 `reduce_op`**(禁止 non-streamable 算子)。
4. `reduce_op`:state 恒定大小;`merge` 标 `@associative` 才允许重排树。
5. carried state L1 驻留,不可被 double-buffer 轮换。
6. **完成计数配平**:每个 `wait(ctr,N)` 的 ctr 恰由 N 个 producer 累加;父入站 slot 数=孩子数。
7. **驻留闭合(屋脊线)**:标 `l1` 的激活 / 中间值 / reduction state 全程不得降到 `ldram`(spill 偷 S0);`ldram` 只承载经 S0 流入的权重 / KV。
8. **dataflow 图无环**(含 reduce 树)⇒ KPN 确定性 + 无死锁。
9. **流式 allgather(source-tagged)另加 4 条**(详见 §3.3.7「数据驱动 allgather」):① 每事件唯一 `(src_id,seg_id,epoch)`;② `wait(done,N)` 配平 + slot/bitmap 覆盖完整不重叠(规则6 的 allgather 版);③ slot 编译期定深 ≥ 最大 outstanding × epoch(规则5 的跨 token 复用版,静态查、免 runtime credit);④ consumer 须声明 `fold.update` contract,不满足则禁流式、回退 materialize。

性能 hint **不得改通信结构、不得把 `l1` 中间值打到 `ldram`**。

### 3.3.9 形状不整除 / 不足:静态 ragged 放置(切分单元 = tile,余数不靠 padding)

被切维不能被核数整除(`N % P ≠ 0`)、甚至小于核数(`N < P`)时怎么放?**全部在 init / 部署期一次性静态决定,runtime 不再平衡**(权重 weight-stationary,§1.4 不迁移;迁移 = 重烧 S0,§3.3.8 规则7 禁 spill)。"block-cyclic"是**部署期的静态布局公式,不是运行期动作**——所以"不均衡"在编译期就被布局消化掉,不存在运行期临时补救。

**(1) 切分单元 = fractal / BlockMmad tile(非标量元素)**:`SHAPE × PLACEMENT` 推每核 local shape(§3.3.2);被切维按 tile(16,或 BlockMmad 的 K/N 分块)量化后**静态摊核**(block-cyclic 或连续 ragged,均匀 GEMM 下两者等价),核间差 **≤ 1 tile**。例(250 核,对应 §4.4.1 的 wq_a / wq_b):

- split-k 切 7168:`7168/16 = 448` tile,`448 = 250×1 + 198` ⇒ **198 核 2 tile(32 列)、52 核 1 tile(16 列)**;
- split-n 切 65536:`65536/16 = 4096` tile,`4096 = 250×16 + 96` ⇒ **96 核 17 tile、154 核 16 tile**。

**(2) 余数怎么消,两条路机制不同**:

| 切法 | 输出形态 | 不均衡落点 | 消化方式 |
|---|---|---|---|
| **split-k** | 每核**统一满 partial**(形状与分到几个 K-tile 无关) | 仅"算多算少"(±1 tile 的 S0/S1) | **无 ragged collective**:统一 `cc.reduce`;±1 tile 错拍被 **notify 树异步**(快核先上树不等慢核,§3.3.7)+ **Cmct Stream-K 按 MAC 配平**(§3.4)吸收 |
| **split-n** | 每核**长度差 ≤1 tile** 的 `shard` | 输出长度不齐 | **静态变长 gatherv**:各核 chunk 不等长,根按**编译期预算的 offset/length 表**拼接(布局静态 ⇒ 长度静态已知,**非运行期协商**) |

**(3) padding?——核间除不尽永不靠 padding**:靠 ragged 静态布局(±1 tile)+ 静态 offset 表。**padding 只发生在 tile 内、且仅当被切维非 fractal(16)倍数**:末 tile 补零到 16(≤15 元素,valid-region mask,§3.4)。`1536 / 7168 / 65536` 皆 16 的倍数 ⇒ **连 tile 内补零都免**。

**(4) 选哪根轴切的判据 = 切完全核 S0 是否都满**(§1.4"任何让核闲置的切分否决"),与"小轴除不尽"无关:

- 切**大轴**(收缩 7168 / 输出 65536)⇒ 全核都有权重流、S0 满,余数仅 ±1 tile;
- 切**小轴**危险:`1536` 按 fractal 切只 96 tile(< 250 ⇒ 154 核闲)、按标量切则 mmad 欠填 + collective ragged;`65536` 的 **128 head 轴**(< 250)按 head 切直接闲 122 核;
- 故 §4.4.1:wq_a 走 **split-k**(切 7168 大轴 ⇒ 统一 partial → 小 all-reduce,正好喂中间那个断开列→行融合的 RMSNorm);wq_b 切 65536 但**按 fractal 粒度而非 head 粒度**填满核——此时逐头 RMS/RoPE 从"在 shard\<head\> 上做"改为 **all-gather 成 repl 后本地做**(§4.4.1 的 shard\<head\> 版仅在 head 粒度能整除核数、或核 ≤ head 时适用)。

**异核 shape 本就不是问题**:per-core shape 是 `(SHAPE, PLACEMENT)` 的 **derived 结果、非 authored**(整除时恰好相等、除不尽差 ±1 tile,同一公式);KPN 进程相互独立、靠数据到达同步、**不靠 shape 对齐**(§3.1.1);唯一要求一致的 collective 边界,已被"统一 partial(split-k)/ 静态 offset 表(split-n)"消化。

## 3.4 第三层:PTO-like tile IR(复用 PTO matmul Stream-K + AscendC)

第二层的 `ddf.k.*` / `update` 降到现成核内 tile 库,**不新造**。跨核通信只活在第二层;第三层永远是单核。三个代表:

**(1) `ddf.k.matmul` → PTO `ops-nn/matmul` 的 Cmct Stream-K matmul**(核内 GEMM,L1/L0 tile + ping-pong;切 K 用 **Stream-K** 负载均衡算法):

```cpp
// ops-nn/matmul/common/cmct/kernel/kernel_matmul_streamk.h
Cmct::Gemm::Kernel::KernelMatmulStreamK<ProblemShape, BlockMmadBuilder, BlockEpilogueStreamK, BlockScheduler>;
// BlockMmad 的 Stream-K 特化 = Block::BlockMmad<MatmulMultiBlockWithStreamK<...>, L1TileShape, L0TileShape, ...>
// 跨 K-split 的块状态用 unitflag 累加:NON_FINAL_ACCUMULATION=2(非末段)/ FINAL_ACCUMULATION=3(末段)
```

**为什么是 Stream-K(切 K streaming),不是朴素 split-k**:Stream-K 把 K 维按 MAC 迭代量**均衡切到各核**——避免朴素 split-k 的尾块让部分核闲,正合 §1.4"让所有核 S0 同时打满"。每核算一段 K 的 `partial`,最后由 `BlockEpilogueStreamK` 把落在同一输出 tile 的多核 partial 合起来。

**关键对照(归约落点随内存模型而变)**:`BlockEpilogueStreamK` 在普通设备上把跨块 partial 合并走 **`workspaceGlobal_`(全局内存 workspace,见 `block/block_mmad_streamk.h` 的 `AscendC::GlobalTensor<float> workspaceGlobal_`)**;**WSE 无全局内存,于是这步 partial 合并原地搬到第二层 `ddf.cc.reduce` 的跨核 notify 树**(decode 默认 all-reduce→repl)。同一个"切 K streaming = partial + 归约",归约落点从 workspace 迁到 mesh——**三层分工最干净的例证:Stream-K 调度(切 K + 负载均衡)/ 核内 GEMM(BlockMmad)/ partial 归约落点(随内存模型从 workspace 变 mesh)三件事分离。**

**(2) `update`@online_softmax / `ddf.k.rowsum` → AscendC 流式 softmax tile**(`softmax_v2` recompute 模板):三趟流式把 reduction_state 三个 operation 落到 tile——pass1 `update.max`(ReduceMax → xMaxBuffer 恒 32B ← state.m)、pass2 `update.sum`(Sub→Exp 后 UB 间二分累加 → xSumBuffer ← state.l)、pass3 `finalize`(Sub→Exp→Div 写回 ← acc/l)。`(m,l,acc)` ↔ `xMaxBuffer/xSumBuffer/cache`(恒定大小、L1 驻留);**二分累加树(`GetCacheId` 位运算定层)= 核内版可结合 merge**,与跨核 notify 树同构,只是发生在单核 UB 之间。

**(3) `ddf.k.rsqrt/mul`(RMSNorm)→ AscendC 向量 tile**:`Mul→ReduceSum→Rsqrt→Mul`,全程 `LocalTensor` 核内,无跨核 `DataCopy`、无跨核 Que——印证 RMSNorm 第三层就是纯本地 vector,核间无痕。

**三层各司其职**:第一层说**算什么**(算法 + 放置意图);第二层说**怎么分布与协调**(placement / partial / stream / cc.reduce / 完成计数);第三层说**每核怎么算一块**(Cmct Stream-K GEMM tile + AscendC 向量)。

## 3.5 对照 · Voxel(3D-stacked AI chip):同类芯片、相反视角

> Voxel 是 *Exploring the Efficiency of 3D-Stacked AI Chip Architecture for LLM Inference with Voxel*(arXiv:2604.26821,Liu et al.)提出的、面向 3D 堆叠 AI 芯片的**编译器感知模拟器**。其硬件模型(DRAM bank 经 TSV 堆在计算核正上方、per-core local DRAM + per-core SRAM + NoC、无全局 HBM)与本文 WSE **几乎是同一类芯片**——都是对"Groq 纯 SRAM 容量墙"的同一个硬件回答(加近核 DRAM 换容量,代价是 DRAM→SRAM 带宽成唯一瓶颈、decode memory-bound)。放进 §定位 的表,Voxel 的"3D AI chip"就落在 WSE 那一列。本节补全 §3.0(Groq/Cerebras 编程界面对照)之外的另一极:**同类硬件、相反视角**。

### 总判断:同一台机器的软硬两端

| | Voxel | 本文 WSE |
|---|---|---|
| 本质 | **模拟器 + 设计空间探索**(descriptive) | **算子编程语言 / 编译栈**(prescriptive) |
| 把什么当已知 | 程序(假设上游 ML 编译器已产出 plan) | 机器(硬件给定) |
| 变什么、求什么 | 变 HW + mapping,**实测**哪个设计点最优 | 变程序表示,**构造**正确+快的抽象 |
| 产出 | 经验 takeaway(该造什么硬件 / 怎么映射) | 抽象(map+reduction_state)+ 三层 IR + KPN |

两者**互补、非竞争**:Voxel 可当验证本文 cost model 的模拟器,本文 ddf plan 可当 Voxel 模拟的一个 execution plan。**唯一决定性硬件分叉:local DRAM 可不可被远端核访问。** Voxel = 分布式 DRAM(NUMA,远端经 NoC 可达,故"张量摆哪个 bank"是一等优化);WSE = 严格私有(§1.3,只有 L1 跨核可寻址)。这一位把下面计算模式、编程界面推向两个方向。

### 计算模式:三范式 vs map+reduction_state

Voxel 显式比了三种计算范式并实测排序,逐一映射到本文词汇:

| Voxel 范式 | 机制 | 对应本文 |
|---|---|---|
| **SPMD** | 切独立 tile→各出 partial→**单独一步阻塞 reduce** | = split-k→partial,但 reduce 当成 barrier 步 |
| **Dataflow** | 一算子摆几个核、**算子间空间流水** | ≈ 中间值留 L1 喂下游,但 §1.4 **否决** stage 切分(让核闲) |
| **Compute-shift**(prefill 最优) | 全芯算每算子,tile 排环、共享张量**最近邻循环移位** | ≈ §4.4.2 **策略 B**(send-as-produced)的近亲 |

三个机制级洞察:

1. **同一个病,两种药**:SPMD"reduce 是独立阻塞步、暴露 NoC"(Voxel 实测 prefill 吃 **49.08%** NoC)正是本文 S2 暴露关键路径的病。Voxel 的药是**换范式**(compute-shift 绕开 reduce);本文的药是**把 reduce 做成无 barrier 流式 associative monoid**(notify 树,§3.3.7),叠进下段 S0。
2. **compute-shift 为什么最好、又为什么 decode 不适用(本节重点)**——这是两份文档计算模式上最该对齐的一点:

   **为什么 prefill 下它最好**(Voxel 实测胜 SPMD **46.73%**、胜 dataflow **17.74%**):它是一套 communication-avoiding 的 systolic / Cannon GEMM dataflow,赢在两件事 —— ① **最近邻循环移位代替广播 / 树规约**,几乎消掉 NoC(SPMD 的阻塞 reduce 在 prefill 吃 49.08% NoC);② **不复制共享张量、只让它转一圈**,省下的 SRAM 拿去多 prefetch 权重 → DRAM/compute 重叠更好。

   **这两条赢面都挂在同一个前提上:操作数有"复用"。** prefill 是真 GEMM(seq 是 M 维、很大),权重沿 seq 被复用、激活沿 N 被复用 —— 正因为有复用,(a) 才有足够算力把环移延迟藏在底下,(b) 才有"大的被复用操作数"值得费心不复制。compute-shift 本质就是**把 systolic"搬一次操作数、做很多次 MAC"的本钱,摊在高复用上**。

   **decode 把这个前提连根拔掉**:decode 是 GEMV(M=1、单 token),**每个权重字节每 token 只用一次,复用 = 1**。于是三条同时断:
   - (a) **没有富余算力藏 shift**:算术强度≈1、S1 本就喂不饱(§1.4),环移延迟无处可藏、只会裸露;
   - (b) **没有大的共享操作数可转**:激活才 14KB,主导的是各核从**自己私有 DRAM** 流**自己那份**权重(S0),根本不是"一份共享操作数在核间循环"的形态;
   - (c) **它优化的资源 decode 根本不 bound**:compute-shift 全部价值是砍 NoC,而 Voxel 自测 **decode 对 NoC 不敏感**(bound 在 DRAM 带宽)——砍一个不紧的东西,收益≈0。

   > **一句话:compute-shift 摊的是"操作数复用"的本钱;prefill 有复用(沿 seq 折叠)、decode 复用=1,没有可摊的本钱 —— 它是个 prefill 工具,decode 用不上。**

   与本文完全一致:**decode 默认策略 A(split-k+末端 reduce,§4.4.2)**正是 memory-bound 工作点的选择;§4.4.2 的**策略 B(send-as-produced)= compute-shift 的近亲**,本文也只把它留给"大 payload / prefill"(§3.3.7),decode 不用(B 还多一次 collective)。**同一权衡空间的两端:compute-shift / 策略 B 属 prefill,split-k+reduce / 策略 A 属 decode。**
3. **计算模式最大的软件差异**:本文把"流式可结合 reduction(online reduction monoid,online-softmax 满配态 / sum 退化态,§2.2)"立成万物之原子;Voxel 把"dense partial + 事后 combine"当默认并设法绕过 combine,**没有 online reduction state 这个抽象**——attention 在 Voxel 里只是被模拟的 tiled matmul + softmax 访问模式,不是一等的流式 monoid。

### 编程界面:Voxel 全界面 ≈ 本文中间层 ddf

Voxel 界面面向 **ML 编译器**、命令式、全显式:`compute(op_tile, core_id)`、`copy_data(src, dest→bank/SRAM)`、`sync()`(裸 barrier),加 `allReduce/allGather/broadcast/reduceScatter`。目的是喂模拟器**任意 plan** 去测,故刻意把 placement/通信全显式暴露。精确对位:

| Voxel 原语 | 本文 ddf 对应 | 差别 |
|---|---|---|
| `compute(op_tile, core_id)` | `ddf.k.matmul`(落某核) | 基本同义 |
| `copy_data(src, dest)` | `ddf.move.dram_to_l1` / `write_notify` | Voxel 能指向**远端 bank**(私有 DRAM 本文无此选项) |
| `allReduce/allGather/broadcast` | `ddf.cc.reduce/allgather/broadcast` | 名字几乎一样 |
| `sync()` | `ddf.wait` | **Voxel 是 barrier;本文是无 barrier 完成计数**(§3.1.1 KPN) |

结论:**Voxel 把"显式放置+搬运+collective+同步"这一层当顶层暴露(假设上游编译器产出);本文把同一层埋成编译器内部产物,在它上面加声明式 authoring 层(§3.2 / 档2 注册 reduction_state)、在它下面复用 PTO/AscendC tile IR(§3.4)、在它周围套 KPN+verifier 正确性理论(§3.1.1 / §3.3.8)。** 故 Voxel **没有"算子作者"这个角色**、无死锁自由 / 确定性保证——因为它是模拟器,不生成上硅的码。接 §3.0 谱系:Groq/Cerebras = 导图编译(用户不写算子)| CSL/GroqAPI = 全手写专家旁路 | **Voxel = 给编译器的执行计划描述语言** | 本文 = 半自动算子授权。

### 一条因果链:杠杆不同

把硬件分叉推到底,两者全部分歧都是它的果:

- **Voxel:远端 DRAM 可达 ⇒ "张量摆哪个 bank / tile 摆哪个核"成一阶杠杆**(实测 software-aware tensor-to-bank 省 row-buffer 冲突 **80.68%**、dimension-ordered tile-to-core 省 NoC hop **57.48%**)⇒ 界面必须显式暴露 bank/core ⇒ 计算模式用 compute-shift 就近 circulate 躲远端取数。**杠杆 = 映射(mapping)。**
- **WSE:私有 DRAM ⇒ 跨核只能 replicate / split-k 收缩吃掉 / L1→L1 collective ⇒ 归约的代数成唯一杠杆** ⇒ 界面把 collective 藏成 lowering、把 reduction_state 立成一等抽象 ⇒ 计算模式用 tensor-parallel-within-op + 无 barrier notify 树。**杠杆 = 归约的代数。**

> 同一类内存层次,只因"远端 DRAM 可不可访问"一位,长出两套软件哲学:**Voxel 押映射,WSE 押归约代数。**

### decode-only 裁决:各强一半

decode 本质两件事:① **打满 S0**(DRAM 侧:真拿得到 `BW_dram` 吗)② **把 S1/S2 藏到 S0 之下**(重叠/通信侧)。两家正好各强一半:

- **Voxel 强在 ①(DRAM 微架构现实主义)**:它老实建模 row-buffer 冲突 / bank 并行 / core-group——实测**高带宽下冲突仍吃 43.35% decode**。这恰是本文 `S0=Σbytes/BW_dram` 一笔带过的半边(详见 §5.2)。
- **WSE 强在 ②(重叠/通信/授权)**:无 barrier notify 树、reduction_state 搬紧凑 state 不搬原始数据、replicate-and-recompute(§2.4)拿空闲 S1 换 S2、KPN 单 token 延迟纪律。这是 Voxel 命令式 barrier 界面 + 无流式归约处理不好的半边。

> **decode 最优 = WSE 的上半(②)叠在 Voxel 的下半(DRAM 现实主义)之上。** 注意 decode-only 时 Voxel 自己的头牌 compute-shift 也失效(decode 对 NoC 不敏感)——它的 decode 价值**全在 DRAM 建模,不在计算范式**。本文当前对 decode 的薄弱处正集中在 ①,详见第五部分。

**来源**(2026-06 核访):Voxel 论文 arXiv:2604.26821。

---

# 第四部分 · 实例参考:DeepSeek V4 decode 一层

> **【已整合 · 以 ffn 为准】** 本部分的完整可执行实例(第一层 DSL → 第二层 ddf IR → 第三层 tile IR 三层 capstone + 三处 collective 走查)已整合进 `ffn-flash-ring-opus-code.md` **§9(落到真实模型:DeepSeek V4)**。本文档此部分保留 spec 视角;**实例细节以 ffn §9 为准**(避免两份漂移)。


一个 decode step、batch=1、单 token、上下文 `L_cache=128K`。**真实结构据 `deepseekV4-decode_128k_ascii_shapes.md`(基于 model.py / kernel.py)**——那份按 MP=8 给 local shape,本文按 **WSE 256 核**重标放置(差异见 §4.1)。

**关键常量**:D=7168;**61 层(31 层 ratio=128 + 30 层 ratio=4 交替)**;heads H=128 × head_dim 512(nope 448 + rope 64);Q 低秩 q_lora=1536;输出低秩 o_lora=1024 / o_groups=16;experts=**384 routed + 1 shared、每 token 选 6**、moe_inter=3072;window=128、index_heads=64、attention_topk=1152。

**两个 V4 特征(早先"朴素 MLA + dense FFN"忽略了,这里补上)**:
- **超连接(HC):残差流是 `[1,1,4,7168]`**(hc_mult=4,4 路并行流);每个 attn/ffn 前后有 hc_mix 把 4 路混成 `[1,1,7168]` 再展开回 4 路。
- **注意力是稀疏的,不是 dense over S**:每层只 attend **top-1152 行**(window 128 + 压缩/选中 1024),非全 128K。ratio=128 层直接用压缩缓存;ratio=4 层多一个 **indexer**(从 32768 压缩块 topk 选 1024)。

一层骨架(Block.forward):

```
block_in[1,1,4,7168]
  ─hc_pre_attn→[7168]─RMSNorm─ Attention(ratio 128/4,稀疏 top-1152)→attn_out[7168]─hc_post_attn→[1,1,4,7168]
  ─hc_pre_ffn →[7168]─RMSNorm─ MoE(gate→6 routed + 1 shared)──────→moe_out[7168]─hc_post_ffn→block_out[1,1,4,7168]
```

## 4.1 init / 放置(根决策;WSE 256 核 vs shape map 的 MP=8)

部署 / init 期定每个张量"住哪、怎么切"。**和 shape map 的 MP=8 分野最大**:MP=8 把注意力按 **head 切**、KV cache **每 rank 整份复制**(8 份放得下);**WSE 256 核复制不起** 128K 压缩 KV(ratio=4 一层 `[262272,512]` bf16≈268MB,×30 层、再 ×256 核远超片上),故 **KV / 压缩 / indexer cache 必须沿 S / 压缩块 shard 到各核 local DRAM**。

| 张量(真实) | WSE 放置 | 驻留 → 流水 | 为什么 |
|---|---|---|---|
| 大权重:wq_b[65536,1536]、wo_b[7168,16384]、expert w1/w3[3072,7168]、w2[7168,3072]、indexer.wq_b[8192,1536] | **shard** | local DRAM → S0 | 巨大,weight-stationary |
| 小权重 / norm / HC:wq_a、wkv[512,7168]、各 norm、gate[384,7168]、hc_*_fn[24,28672]、attn_sink | shard 或 **replica**(够小就复制) | norm/HC/gate replica@l1 | 小,replica 免通信 |
| **KV / 压缩 / indexer cache**:window[1,128,512]、压缩[1,8320 或 262272,512]、indexer[1,32768,128] | **shard\<S / 压缩块\>** | local DRAM → S0 | 巨大且随 S 增长,256 核复制不起 ⇒ 必须分布 |
| 激活:HC 残差流[1,1,4,7168]、各[1,1,7168]、q[128,512]、moe_x | **replica@l1**(q 中途 split-n→`shard<head>`,再 all-gather 回 `repl`,§4.4.1) | L1 常驻 | 小;钉 L1 不抢 S0 |

```mlir
ddf.placement @deepseek_v4_decode {          // WSE 256 核(非 shape map 的 MP=8 头并行 + KV 复制)
  weights         : shard           @ldram   // 大权重切存储,经 S0 流入
  kv_compress_idx : shard<S/block>  @ldram   // window/压缩/indexer cache 沿 S(压缩块)切——256 核复制不起
  small_w_norm_hc : repl            @l1       // norm / HC / gate / 小投影,复制免通信
  activation      : repl            @l1       // HC 残差流 + 各激活,常驻不 spill
}
// 放置一旦定,partial / 通信全由它推出(§2.5):
//   KV/压缩 cache shard<S> ⇒ 稀疏注意力 gather + online-softmax 跨核;
//   wo_b / w2 收缩轴 shard ⇒ 输出投影 / MoE 末端 partial → all-reduce;
//   indexer 64 index head shard ⇒ 打分末端跨核 reduce(仅 ratio=4)。
```

## 4.2 真实算子 → map / partial / 集合通信(逐一归位)

把 shape map 这一层的真实算子全摊到 §2 框架(map=本地产出、partial=欠归约、collective=消解 partial):

| 真实算子(shape map) | 性质 | placement | 跨核 collective? |
|---|---|---|---|
| **hc_pre/post_attn/ffn**(4 路超连接混合,hc_*_fn[24,28672] + sinkhorn) | map(小矩阵) | replica | 无 |
| **RMSNorm**(attn/ffn/q/kv_norm) | map(Σx² 退化 sum) | replica | 无(本地) |
| **q 投影** wq_a→q_norm→wq_b(出 q[128,512]) | map + 小 reduce | wq_a split-k、wq_b split-n;q 末端 gather 成 `repl` | **小**:qr all-reduce(1536)+ q all-gather(128KB),藏 S0 下 |
| **KV 投影 wkv + 压缩器 wkv/wgate**(更新 kv_state/score_state) | map | 小,replica/shard | 无 |
| **indexer 打分**(einsum over 32768 压缩块 → relu+加权和 over 64 index head → topk1024)**仅 ratio=4** | map + **reduction over index head** | indexer cache `shard<块>`、index head shard | **是**:64 index head 跨核 → `cc.reduce`@sum(= model.py all_reduce) |
| **稀疏注意力**(选 top-1152 行 → online softmax → acc·V,18 tiles×64) | map + **online-softmax reduction** | KV `shard<S>` ⇒ 各核处理本核选中行 | **是**:各核 online-softmax 本核选中行 → `cc.reduce`@online_softmax 段合并(WSE 因 KV 沿 S shard) |
| **输出投影** wo_a 分组 einsum → wo_b RowParallel[7168,16384] | map,收缩 head·group 轴 | wo_b split-k ⇒ partial | **是**:`cc.reduce`@sum → all-reduce(= wo_b RowParallel all_reduce) |
| **MoE gate**[384,7168] + 路由 topk6(L0-L2 hash) | map(小)+ 选择 | replica | 无(每核都得 scores) |
| **routed×6 + shared expert**:w1/w3[3072,7168] split-n → SwiGLU → w2[7168,3072] split-k | map | w1/w3 `shard<inter>`、w2 partial | **是**:w2 + 专家加权和 → `cc.reduce`@sum all-reduce |

**一层真正的核间 reduce(对齐 model.py 的 all_reduce)**:① 稀疏注意力 online-softmax 段合并(WSE shard\<S\> 特有)② 输出投影 wo_b(RowParallel)③ MoE w2 + 专家合并;**ratio=4 层额外**一个 indexer 的 index-head reduce。其余 HC、RMSNorm、gate 零通信;q/kv 投影另有两次**小** collective(qr all-reduce + q all-gather,KB 级、藏 S0 下、不在关键路径)——见 §4.4.1。

**最关键区别仍成立:FFN / 输出投影 / indexer 的 reduce 是"选择"(切收缩轴的代价,放置可改),稀疏注意力的 online-softmax 是"内在"(必须先 max 再 sum 再归一,不能换 gather)。** 这正是 §2.4 两轴:容量 streaming(沿 inter / 沿选中行)与分布 reduction(收缩轴 / index head / S 被 shard)各自独立。

## 4.3 全层走查:collective 在哪(残差流 = HC[1,1,4,7168] 全程 `repl@l1`)

按 Block.forward 顺序,collective 只在 §4.2 标"是"处出现;其余 placement 传播全程 `repl→repl` 或 `shard→shard`,零通信:

```
hc_pre_attn(repl)─RMSNorm(repl)─q 投影(→repl,2 次小 collective 藏 S0)─[ratio=4: indexer einsum over 32768 块 ─⓪cc.reduce@sum(over 64 index head)→ topk1024]
   ─稀疏注意力(各核 online-softmax 本核选中行)──①cc.reduce@online_softmax(段合并→repl)──
   ─输出投影(wo_b split-k→partial)──②cc.reduce@sum all-reduce→repl──hc_post_attn(repl)
   ─hc_pre_ffn(repl)─RMSNorm(repl)─gate(repl,选 6)─experts up/gate(→shard<inter>)─silu·mul─down(split-k→partial)
   ──③cc.reduce@sum all-reduce(含专家加权和)→repl──hc_post_ffn(repl)→下一层
```

**每层 collective 数**:ratio=128 层 **3 处**(① 注意力段合并 + ② 输出投影 + ③ MoE);ratio=4 层 **4 处**(多 ⓪ indexer index-head reduce)。**全部解析成 `repl` ⇒ HC 残差流全程 `repl`、层间零通信。** HC 混合、RMSNorm、gate 零通信;q/kv 投影另有 2 次小 collective(qr all-reduce + q all-gather,KB 级、藏 S0 下、不计入关键路径,见 §4.4.1)。注:若像 shape map 的 MP=8 把 KV 按 head 复制,段合并 ① 退化、并入输出投影那次 reduce,且 q 保持 `shard<head>` 免 all-gather;WSE 256 核 shard KV 才有独立的 ① 与 q 的 all-gather(§4.1)。

## 4.4 三层层层分解:两个真实算子段

整层骨架见 §4 引言、collective 全景见 §4.3。这里取两个有代表性的真实算子段,各自从第一层 DSL 降到第三层 tile IR 走通:**段一 Q 低秩投影**(示范 split-k 小下投影 + 本地 RMSNorm + split-n column-parallel),**段二 routed expert FFN**(示范列并行→行并行配对、末端一次 reduce)。

### 4.4.1 段一:Q 低秩投影(`x[7168] → q[128,512]`)

真实算子链(shape map · model.py:496-499):

```
x[1,1,7168] ─wq_a[1536,7168]→ qr[1536] ─RMSNorm(q_norm)→ q_latent[1536]
            ─wq_b[65536,1536](ColumnParallel)→ q_flat[65536] ─reshape+逐头RMS+RoPE(末64)→ q[1,1,128,512]
```

**第一层 DSL**:

```python
qr       = wse.matmul(x, w.wq_a) @wse.shard("k")          # split-k(切收缩轴 7168)⇒ 自动 partial→小 all-reduce→qr repl
q_latent = wse.rmsnorm(qr, w.q_norm)                      # 本地,[1536]
q_flat   = wse.matmul(q_latent, w.wq_b) @wse.shard("n")   # ColumnParallel:split-n → shard<head>[65536]
q        = wse.rope(wse.per_head_rms(q_flat.reshape(128,512)))   # 逐头 RMS + RoPE(末 64 维)
```

**第二层 ddf IR**:

```mlir
// wq_a 必须 shard(11M×61层,256 核复制不下);沿哪轴切次要(权重字节一样、collective 只在 1536 小向量)。
// 关键约束:qr 必须落 repl —— q_norm 对整 1536 归约、wq_b split-n 要 repl 输入,这个 RMSNorm 断开列→行融合 ⇒ 末端必有一次小 reduce。
%qp = ddf.stream axis=k(7168) { dram_to_l1 %wq_a[%i,:]; %qp = ddf.k.matmul %x, ·, acc=%qp }   // split-k → partial<1536>
%qr = ddf.cc.reduce %qp, @sum, out=repl                  // 小 all-reduce(1536)→ qr repl(split-n→shard 等价,只是要再 all-gather)
%ql = <RMSNorm %qr, %q_norm>                             // 本地 → q_latent repl[1536]
// wq_b:q_latent repl,沿输出轴 65536 split-n ⇒ shard<head>,无 reduce
%qf = ddf.stream axis=n(65536) { dram_to_l1 %wq_b[:,%i]; %qf = ddf.k.matmul %ql, · }   // shard<head>[65536]
%qh = ddf.k.rope (ddf.k.per_head_rms (reshape %qf,[128,512]))   // 本核 head 段逐头 RMS+RoPE → shard<head>
%q  = ddf.cc.allgather %qh, out=repl                     // WSE 序列并行(KV 沿 S shard,§4.1)每核需全 head ⇒ gather 成 repl[128,512](q 仅 128KB)
```

要点:**wq_a 必须 shard**(11M 参数 ×61 层,256 核复制不下——所以"复制 wq_a 免通信"在这里**不成立**);沿哪根轴切是**次要的**(读的权重字节一样多、产生的 collective 只落在 1536 小向量上、被 S0 盖住)。**真正的约束:qr 必须落成 `repl`**——中间 q_norm 要对整 1536 做 RMSNorm、下游 wq_b(split-n)又要 q_latent `repl` 输入,这个 RMSNorm **断开了列→行融合**,所以 wq_a 末端**必有一次小 reduce** 收成 repl。取 split-k→all-reduce(直接出 repl);split-n→shard<1536> 等价、只是要再 all-gather 喂 RMSNorm。**q 自身**:wq_b split-n 出 `shard<head>`,但 WSE 序列并行(KV 沿 S shard,§4.1)要每核有全 head ⇒ 再 all-gather 成 `repl`(q 仅 128KB)。两次 collective 都在小张量、藏在 wq_a/wq_b 的 S0 权重流之下。

**第三层 tile IR**:

**(1) 两个 matmul → Cmct(§3.4)**:`wq_a` 切 K ⇒ `KernelMatmulStreamK` + `BlockEpilogueStreamK`(跨块 partial 归约从 `workspaceGlobal_` 迁到上面的 `cc.reduce`);`wq_b` 切 N、无跨块 reduce ⇒ `BlockMmad`(L1Tile `GemmShape<128,256,256>` + L0 ping-pong)。

**(2) `RMSNorm(q_norm)` → AscendC 向量**(对照 `norm/rms_norm/op_kernel/arch35/rms_norm_regbase.h`):

```cpp
TPipe pipe;
TQue<VECIN, /*DOUBLE_BUFFER*/2> inQueueX, inQueueGamma;     // x、gain 双缓冲流入
TQue<VECOUT, 2>  outQueueY, outQueueRstd;
TBuf<VECCALC>    xFp32Buf, workBuf;                          // fp32 累加 + reduce 暂存
pipe.InitBuffer(inQueueX, 2, colLen * sizeof(DX)); /* ... */
// 计算流(qr[1536] 一趟、装得下 L1,无需 stream):
//   x→fp32(xFp32Buf);  Mul(x, x) = x²
//   ReduceSumHalfInterval + WholeReduceSum → Σx²   ← 二分累加,与 softmax_v2 的 cache 折叠同构(reduce_common.h)
//   rstd = Rsqrt(Σx² / 1536 + eps)
//   Mul(x, rstd); Mul(·, gamma) → y → outQueueY     (rstd 顺带写出 outQueueRstd)
```

逐头 RMS 走同一模板,只是 reduce 轴换成 head_dim(每头 512 内归约)。

**(3) `RoPE`(末 64 维)→** `apply_rotary_emb`(model.py:232-244)的 AscendC 旋转:载 cos/sin 表,rotate-half(`Mul`+`Mul`+`Sub`/`Add`)只作用在 q 的 rope 段;全程 `LocalTensor` 核内、无跨核 DataCopy。

### 4.4.2 段二:routed expert FFN(`expert_x[7168] → expert_out[7168]`)

真实算子链(shape map · model.py:596-606):

```
expert_x[1,7168] ─w1[3072,7168]→ gate[3072]
                 ─w3[3072,7168]→ up[3072]
gate,up ─clamp+silu(gate)*up*route_w→ expert_hidden[3072] ─w2[7168,3072]→ expert_out[7168]
```

down 投影(w2,收缩 inter)有**两种合法切分**,对照鲜明 —— 用户只改 w2 一个 placement 注解,collective 形态(reduce vs gather)由 §3.3.6 placement 传播 derive。**decode 默认 A**;**B** 用来显形"allgather 与计算 / load_dram 并发"(send-as-produced + 到达即算)。本质上同一个 `Σ_inter`:**A = reduce-of-partials(末端归约)、B = gather-then-local-sum(前端搬齐再本核独立归约)**。

#### 策略 A(decode 默认):split-k 行并行 → 末端一次 all-reduce

**第一层 DSL**:

```python
g   = wse.matmul(expert_x, w.w1) @wse.shard("n")     # ColumnParallel → shard<inter>[3072]
u   = wse.matmul(expert_x, w.w3) @wse.shard("n")     # 同
h   = wse.silu(wse.clamp(g)) * u * route_w           # SwiGLU + 路由权重,stream<inter> 不落地
out = wse.matmul(h, w.w2) @wse.shard("k")            # RowParallel:split-k → partial → all-reduce
```

**第二层 ddf IR**(列并行→行并行配对,中间 `shard<inter>` 被 w2 就地吃掉):

```mlir
%yp = ddf.l1.alloc [7168], f32                       // partial(hidden)累加器
ddf.stream axis=inter, tiles=%n {                    // 沿 inter 流 w1/w3/w2 权重(容量 streaming)
^stage(%i):
   %g = ddf.k.matmul %ex, (dram_to_l1 %w1[:,%i])     // split-n → 本核 inter 段
   %u = ddf.k.matmul %ex, (dram_to_l1 %w3[:,%i])     // split-n
   %h = ddf.k.ew (ddf.k.act(ddf.k.clamp %g),"silu"), %u, "mul"    // SwiGLU,stream<inter> 不落地
   %yp= ddf.k.matmul %h, (dram_to_l1 %w2[%i,:]), acc=%yp, scale=%route_w   // split-k:核内累加进 partial(乘路由权重)
}
%out = ddf.cc.reduce %yp, @sum, out=repl             // 末端一次 all-reduce → expert_out repl[7168]
```

要点:**整段只在末端一次 `cc.reduce`**——w1/w3 切输出轴 → `shard<inter>`(无 reduce),silu·mul·route 逐元素留 shard,w2 切收缩轴 inter → `partial<hidden>` → all-reduce。这正是 §3.3.6 **列并行→行并行配对**:中间 `shard<inter>` 从不 gather、被 w2 收缩就地消化。`scale=%route_w` 把门控乘进 partial,**多个选中专家(+shared)的 partial 累加后共用这一次 reduce**(§4.5)。

**第三层 tile IR**:

**(1) 三个 matmul → Cmct**:`w1`/`w3` 切 N ⇒ `BlockMmad`(各出本核 inter 段);`w2` 切 K ⇒ `KernelMatmulStreamK`(跨块 partial 归约迁到上面的 `cc.reduce`)。

**(2) `clamp + silu(gate)*up*route_w` → AscendC SwiGLU 向量**(对照 `activation/swi_glu/op_kernel/arch35/swi_glu_bf16.hpp`):

```cpp
TQue<VECIN, 2> inQueueA, inQueueB;     // A=gate、B=up 双缓冲(本核 inter 段)
TQue<VECOUT,2> outQueueC;  TBuf inTmp, outTmp;              // fp32 计算
pipe.InitBuffer(inQueueA, 2, tileLen * sizeof(inType)); /* ... */
// 计算流(stream<inter>,不落地):
//   (clamp:Min/Max 限幅)
//   Muls(c, gate, β); Exp(c, c); → sigmoid(βgate) = 1/(1+e^{-βgate});  Mul(c, gate)   // = gate·sigmoid = silu
//   Mul(c, up);  Muls(c, route_w) → expert_hidden 段 → outQueueC                       // ×up ×路由权重
```

只产 `shard<inter>` 的本核段、不出核,直接喂 `w2`(split-k),partial 末端一次 `cc.reduce`(§4.5)。

> 两段都体现三流水(§1.4 / §3.3.7):`dram_to_l1`=S0(流权重)、`k.matmul`/`k.ew`=S1、末端 `cc.reduce`=S2;S2 藏在下一段的 S0 权重流之下,S0 一路打满。

**并发时序(A)** —— split-k 下 `yp` 没算完不是合法 partial(每个 inter-tile 都写满整个 hidden),所以**必须整段算完才发一次**;各核长短不一,reduce 是**末端一小尾**,只能靠"别核错峰 + 下段 S0"来藏:

```
 核   │←──── S0 载权重 + S1 算 g/u/h/yp(整段;yp 没算完不能发)────→│ S2:发+merge
 c1   │██████████████████████│▸发 ┄┄┄┄┄┄┄┄┄┄┄┄┄┄(最先完,先挂树上等)
 c3   │████████████████████████████│▸发 ┐
 c2   │██████████████████████████████████│▸发─merge(c2,c3) ┐
 c0   │████████████████████████████████████████│▸发─merge(全)→finalize→回程
        └ c1/c3/c2 都在 c0 完成前就发完、已在两两 merge → 这些 S2 全叠在 c0 还在算的时间里
 ───────────────────────────────────────────────────────────────────────────
 S0口 ▶▶▶ 下一段/下一层权重一直在 local-DRAM 口流(reduce 走 NoC,两条道不抢)▶▶▶
```

读法:**每条 = 一个核**,横向长度 = 它算自己整段 inter 的时间(S0+S1 融成一条);条尾 `▸发` = yp 定稿后**一次性**上树;`merge/finalize/回程` 是 reduce 的**末端小尾**。慢核 c0 还在算时,快核早已发完并在 merge —— S2 整段叠在 S1/S0 影子里,只剩 `O(log K)` 尾(256 核 = 8 层)。

- **完成才发、一发到底**:split-k 输出被抹满 ⇒ 必"算完才发";decode 的 `yp` 仅 14KB ⇒ **不切 chunk、每核只 notify 一次**(prefill 的 `[seq,7168]` 才把 7168 自由轴切 chunk 做 transfer∥merge,§3.3.7)。
- **跨核重叠免费**:快核早早上树不等慢核;父核两两 merge 时慢核还在算 ⇒ **S2 的 merge 叠在慢核 S0/S1 之上**;根只把**早已到齐**的操作数合最后一次 + 回程,残尾仅 `O(log K)`。
- **与 load_dram 并发 = 不同物理通道**:merge / 回程跑 NoC + 控制总线,下一段权重跑 local-DRAM 端口(两套搬运指令)⇒ **物理不抢**,这条 reduce 尾整段不进关键路径(藏进下一段 S0,§1.4)。
- **唯一不能重叠的是本核产 `yp` 的那串 matmul**(split-k 抹满输出):因此 A 的 collective 只能吊在末端,靠跨核 skew + 下一段 S0 隐藏。**想让 collective 与产出它的 matmul 重叠,就得换成段终态的 allgather —— 这正是下面策略 B 的并发形态。**

#### 策略 B(对照):split-n 列并行 → 前端 all-gather(h),把 collective 摊进计算

同一段 FFN,把 down 投影 w2 改切**输出轴 hidden**(列并行):每核只算自己的 `out[H_p]` 段,但每核都需要**整条** `h[3072]` ⇒ 中间 h 必须**前端 all-gather** 成 repl;收缩轴 inter 在本核内部做完,输出直接 `shard<hidden>`(**无 partial、无末端 reduce**)。**collective 从"末端 reduce 输出"(A)挪到"前端 gather 输入 h"(B)。**

**第一层 DSL**(只改 w2 一个注解,gather 由编译器 derive,§3.3.6):

```python
g   = wse.matmul(expert_x, w.w1) @wse.shard("n")     # 同 A → shard<inter>[3072]
u   = wse.matmul(expert_x, w.w3) @wse.shard("n")
h   = wse.silu(wse.clamp(g)) * u * route_w           # shard<inter>,每个 inter 段是 SwiGLU 终态
out = wse.matmul(h, w.w2) @wse.shard("n")            # ★唯一改动:w2 切输出轴 hidden(split-n)
#   ↑ placement 传播:w2 split-n 要 repl 输入 ⇒ 自动在 h 上插前端 all-gather;out=shard<hidden>,无 reduce
```

**第二层 ddf IR**(把 gather 写成沿 inter 段的**数据驱动累加**,而非"先 gather 满再算";注:下面 `^on_arrive(%hj from core %j)` 是 **source-tagged** 事件——`%j` 决定 `%w2[%Hp,%Ij]` 取哪段,**裸 counter 给不出 `%j`、配不了权重**,其 source-tag/epoch/lowering/bitwise 机制见 §3.3.7「数据驱动 allgather」):

```mlir
// w1/w3 同 A → %h shard<inter>[3072];本核 inter 段一经 SwiGLU 即 broadcast(send-as-produced,不等)
ddf.cc.allgather %h, out=repl, async         // ★ 段终态即发;P 个远端段陆续到(derived 自 w2 split-n)
%op = ddf.l1.alloc [7168/P], f32             // 本核 out 段累加器(shard<hidden>,注意不是 partial)
ddf.stream axis=inter_seg, segs=%P {         // 按 gather 到达的 inter 段流水,非等 hf 收齐
^on_arrive(%hj from core %j):                // ★ h_j 一到就算
   %wb = dram_to_l1 %w2[%Hp, %Ij]            // 本核 out 段 × 该 inter 段的 w2 块(S0)
   %op = ddf.k.matmul %hj, %wb, acc=%op      // 到达即累加(S1)
}                                            // P 段到齐 ⇒ %op = out[H_p] 终态(收缩已在本核闭合,无跨核 partial)
// %out = ddf.cc.allgather %op, out=repl     // 仅当下游(residual/RMSNorm)要整 hidden 才需;否则保持 shard<hidden>
```

**并发看点(allgather 与计算 / load_dram 并发)—— B 的全部价值在此**:

```
本核算自己的 out[H_q],沿 inter 段 i=0,1,2,3… 流水。竖看一列 = 同一时刻;斜看 = 一段的旅程。

           t0    t1    t2    t3    t4    t5
 S2 收h │  h0    h1    h2    h3                收别核 h 段(别核都"算完一段即发")
 S0 载块│        B0    B1    B2    B3          到一段配一块 w2[H_q,段i],local-DRAM 口取
 S1 累加│              +0    +1    +2    +3    out[H_q]+=hi·Bi(P 段齐即终态,无 reduce)
                       ↑
                  t2 这一刻:正收 h2、正载 B1、正算 +0 —— 三段同时在管线里跑

 图例:hi = 别核第 i 段的 h(已终态);Bi = w2[H_q] 的第 i 段权重块;+i = 把 hi·Bi 累加进 out[H_q]
```

读法:**每列 = 一个时刻,三行 = S2/S0/S1 三条流水**。一段 h 进来(S2)→ 配一块权重(S0)→ 累加(S1),错一拍排开就成楼梯:任一时刻都有"收一段、载一段、算一段"在同时跑。**collective 被切碎、和 load/算 交错满了整个 w2**,不像 A 吊在末端。本核自己那段 h(SwiGLU 终态)一算完就 broadcast 给别人 —— 就是别核 S2 行里 hi 的来源(send-as-produced)。

- **send-as-produced(S2 出)**:本核 SwiGLU 算完自己 inter 段即刻 broadcast,**不等整段** —— 段是终态(对比 A 的 partial 必须**整段** k 累加完才发)。
- **consume-on-arrival(S1)**:收到任一远端 h 段就立即 matmul-累加进本核 out 段,**不等 `hf` 收齐**。
- **load_dram 并发(S0)**:每个到达的 inter 段配一块 `w2[H_p, I_j]` 从 local DRAM 流入,与 gather、matmul 在该段对齐。
- ⇒ 在 inter 的 P 段上 **gather(S2)∥ w2-load(S0)∥ matmul-acc(S1)三流水**,collective 被**摊进整个 w2 计算**、不像 A 吊末端 —— 这就是"allgather 与计算及 load_dram 并发"的具体形态。
- 第三层 tile IR 与 A 同构(`BlockMmad` + AscendC swiglu),只是 w2 改切 N、epilogue 不再有跨核 partial(收缩在本核闭合)。

#### A vs B 抉择

| | **A:split-k 行并行**(decode 默认) | **B:split-n 列并行**(对照) |
|---|---|---|
| w2 切哪根轴 | 收缩轴 inter(行并行) | 输出轴 hidden(列并行) |
| 中间 h | 保持 `shard<inter>`,**不 gather** | **前端 all-gather** h → `repl[3072]` |
| `Σ_inter` 怎么消 | reduce-of-partials(末端归约) | gather-then-local-sum(搬齐再本核归约) |
| w2 输出 | `partial<hidden>` → 末端 all-reduce | `shard<hidden>`(无 partial、无 reduce) |
| collective 次数 | **1**(reduce 输出 7168) | **2**(gather h 3072 + 尾端 gather out 7168) |
| collective 与计算 | 吊在**末端**(算完才发)、藏进下一段 S0 | **摊进 w2 计算**(到达即算)、gather∥load∥matmul |
| 并发形态 | 跨核 skew + 跨段隐藏 | **send-as-produced + consume-on-arrival** |

**decode 默认 A**:列并行→行并行配对让 inter 轴被 w2 收缩"内部"吃掉 ⇒ **零 h gather**、全段仅 1 次输出 reduce;B 要先 gather h(且每核重做全 inter 收缩)、再 gather 输出 = **2 次 collective**,decode 不划算(§3.3.6"中间量大、gather 贵 vs 结果小、reduce 便宜")。**B 的价值是显形 allgather 的并发范式**:当 collective 必须搬大**输入**(attention 要 gather KV、或下游确实消费 `shard<hidden>`)时,"send-as-produced + 到达即算 + 配套 load_dram" 就是把 collective 藏进 compute 的标准手法(§3.3.7"allgather 可边算边发")。

**看图最直白**:A 的图是"一长条 + 末尾一小尾"(reduce 吊在末端、只能靠错峰藏),B 的图是"楼梯流水"(gather 被切碎、摊进整个 w2)—— 这形状差异,就是 split-k reduce 与 split-n allgather 的全部。

## 4.5 核间通信全景 + cost

| 真实算子 | partial? | 核间原语 | 在关键路径? |
|---|---|---|---|
| HC mix / RMSNorm / gate | 无(repl) | **无** | 否 |
| q/kv 投影 | 有(小) | qr `cc.reduce`(all-reduce)+ q `cc.allgather` | 否(KB 级,藏 S0) |
| indexer 打分(**仅 ratio=4**) | 有(64 index head shard) | `cc.reduce`@sum(over index head) | 是 |
| 稀疏注意力 | 有(KV shard<S>,选中行散在各核) | `cc.reduce`@online_softmax(段合并) | 是(reduction_tail) |
| 输出投影 wo_b(RowParallel) | 有(收缩 head·group 轴 shard) | `cc.reduce`@sum all-reduce | 是 |
| MoE experts down(split-k) | 有(inter shard) | `cc.reduce`@sum all-reduce(含专家加权和) | 是 |

**每层 3 处核间 reduce(注意力段合并 + 输出投影 + MoE),ratio=4 层 +1(indexer);其余靠放置消掉。** 跨核通信加在 cost model 的 `reduction_tail`(reduce 树 `O(log K)` × mesh hop),该被 S0 盖住、盖不住才进关键路径。**注意稀疏注意力的归约轴只有 1152(选中行)、很小;真正大的是被 shard 的压缩 / indexer cache(gather 从它读)——印证 §2.4"归约要不要跨核 = 归约轴是否绑定必须分布的大张量"。** shape map 的 MP=8 是头并行 + KV 复制(故只有输出投影那次 reduce);WSE 256 核 shard KV 才多出段合并(§4.1)。

**MoE router / top-k 动态 dispatch(一期不实现,机制已定)**:每个 expert 权重 shard 到**全部** 256 核(任选 k 个 expert 都用满全核、无闲);`resident.lookup @expert[id]` 按运行期 id 查表拿 handle、零搬运;router 是小 matmul、出 `repl` top-k(每核都知选了谁、零通信);persistent kernel 据此**条件流式**选中 expert 的权重(S0)、`on_arrive` 数据驱动;k 个 expert 的门控加权和**折进同一次 `cc.reduce`**(累加 gate_e·partial_e 后再上树)⇒ 整个 MoE FFN 仍只一次跨核 reduce。一期只跑确定性 gated-MLP 路径、不接条件分支。

---

# 第五部分 · 当前使用方式的风险与改进(decode 纯权重路径)

> 本部分聚焦**最窄、也最该立住的场景:decode、单 token、不涉及 KV_cache 的纯权重 GEMV**(= §1.4 一期范围的"FFN 确定性权重计算 + 投影")。此场景下 §2–§4 的"通信/归约"半边已完整;真正的风险**几乎全被 throughput-S0 框架盖住**,集中在三处:S0 之上的容量层、设定 S0 的位宽旋钮、被单 token 延迟暴露的接缝。与 §3.5 的 decode 裁决互锁(Voxel 强的 ① DRAM 现实主义,正是本文薄弱处)。按影响排序:

## 5.1 容量边界:大 MoE 装不下 → S0 其实是两级,bound 可能在片外

§1.2 把 S0 钉在"local DRAM→L1",前提是**权重常驻 local DRAM**。但片上仅 256×300MB≈75GB;一个 DeepSeek 量级 MoE 层(384 expert ×(w1+w3+w2≈66M 参数))≈ **25GB/层**,75GB 只够 ~3 层,**全模型(~1.5T 参数,fp8≈1.5TB)差约 20×**。§1.2"整层甚至数层放得下"字面成立,但**不等于全模型常驻**。

后果:模型 >75GB 时权重必须从片外(batch_memory)逐层流入,而 decode 每权重每 token 只用一次、batch=1 无复用摊销 ⇒ **真正的屋脊线是"片外↔片上",不是 local-DRAM→L1**;而 batch_memory 恰是本文忽略的层(§1.3)。**对装不下的模型,S0 被钉错了层级。**

**改进**:把 weight-stationary 成立的**容量边界写成显式前提**——≤75GB(fp8 ~150B / int4 ~300B)时 §1.4 框架完全正确;超过则须**建模两级 S0**(片外→ldram→L1,decode 下第一级才是 bound),或明确退到多片 scale-out(重新引入片间通信)。这是纯权重 decode 的头号未决项,它决定你优化的是哪条带宽。

## 5.2 S0 现实主义:`Σbytes/BW` 太乐观,要 NZ-format + 操作数分 bank + scale 同页

`S0=Σbytes/BW_dram` 默认能拿到标称带宽——这正是 Voxel 全文要反的(§3.5)。私有 DRAM 已躲掉**跨核** bank 共享(本文结构红利),但**核内**仍有 row-buffer 风险,纯权重也跑不掉:

- **布局 vs 遍历序不匹配 = 昇腾的 ND vs NZ 问题**:W[K,N] 朴素行主存储、decode 列并行读一列,地址步长 N×2 字节,N=7168 时每步跨整页 ⇒ 几乎每元素一次 row 切换。**必须把权重在部署期预格式化成"BlockMmad 遍历序下连续"的 packed layout(NZ-like)**,否则 strided thrash。
- **并发操作数共用 bank**:w1/w3 一起消费、多 expert 预取 ⇒ 落同 bank 不同行则 conflict。修法静态:w1/w3 交织或分到不相交 bank。(同一张量预取 i+1 地址相邻、反而吃 bank 并行,无风险。)
- **量化元数据 vs packed 权重**:scale/zp 须与权重块**同 page** 打包,否则每块多一次 conflict。

与 KV gather 的本质区别:KV 是**运行期动态散布**(布局救不了),纯权重全是**静态已知**(做对布局就根治)。故此风险**从"物理性"降为"布局 pass 有没有做对"**——昇腾的 NZ reformat 语义搬进 WSE 部署期即可。**改进**:把以上三条定为**部署期硬约束**(同 §3.3.9 ragged 静态决定);cost model 把 `S0` 改为 `Σ_region bytes /(BW × η_region)`(权重 η≈1、KV gather η 看 bank 摊开度)。

## 5.3 量化是 decode 第一杠杆,只到 fp8 太保守

纯权重 decode 里 `S0=权重字节`,**位宽减半≈延迟减半**——比任何调度都大一个量级。文档把 mx<32>/int8 放进类型系统,但只到 fp8/int8,且当"类型属性"而非"decode 中心优化"。**改进**:把 **sub-byte(int4/int3)权重做成一等 decode 路径**——补 ① 4-bit packed layout 的页/bank 对齐(接 §5.2);② dequant 融进 matmul epilogue、骑空闲 S1(decode 算力本闲,免费);③ **per-tensor / per-layer 混合位宽**作 cost-model 旋钮(敏感层 fp8、其余 int4),非全模型一个位宽。

## 5.4 decode 是单 token 延迟约束,不是吞吐约束——接缝气泡不被摊销

§1.4 目标是"让所有核 S0 同时打满"(throughput 语言),屋脊线 `T≈Σbytes/BW`。但 batch=1 decode 是**一条 token 串行穿 61 层、无其他 token 填气泡**,真实延迟 = ΣS0 + Σ**接缝气泡**:大权重算子间夹的小算子(RMSNorm/HC/RoPE)**无 S0 可藏**、reduce 尾若下段权重流未起则裸露、每 kernel 的 fill/drain。**改进**:目标函数从"S0 利用率"换成"单 token 关键路径延迟",给每个算子接缝记气泡预算,据此决定多层合并进一个 persistent kernel(减 kernel 边界)、把小 glue 算子与相邻 S0 重叠。

## 5.5 MoE 动态分发的依赖气泡(纯权重 decode 的主力算子)

不涉及 KV 的 decode 主体即 MoE FFN,但 §4.5 把动态 dispatch 列入"一期不实现"——**等于一期没真正覆盖 MoE decode**。机制上有 decode 特有串行气泡:**router(gate 小 matmul)→ top-6 选择 → 选中 expert 的 S0 流**,expert 地址要等选择才知道 ⇒ **S0 在 router 期间空转**。**改进**:① **shared expert 永远被选 → router 期间无条件预取它的权重**填空转;② router 与**前一算子的 S0 重叠**(算上一段权重流时把 gate 算了),让选择在 expert 流需要前就绪;③ 一期至少打通"条件流式 + on_arrive 数据驱动"(§4.5 机制已定),否则主力算子缺位。

## 5.6 跨算子权重预取纪律 + L1 预算,要落到可验证

"S2/glue 藏在下段 S0 之下"成立的前提是**下一算子权重流在当前算子算完前已在跑**——要求调度把**权重预取与激活依赖解耦**(算子 N+1 的权重不依赖 N 的输出,只有激活依赖)。mega-kernel 隐含了这点,但未写成硬不变量,也未做 **L1 预算账**:同时容纳(当前激活 + reduction state + 当前权重 tile + 下一算子预取 tile)要多大 L1?Voxel 实测 decode 预取窗口 ~8MB 才饱和。**改进**:把"权重预取领先激活数据流 ≥1 算子"定为调度不变量;给 decode 做 L1 容量账,确认藏住最坏接缝的预取深度装得下。

## 5.7 reduce 尾是延迟约束 → notify 树要 mesh-aware

§1.3 把 256 核拓扑当"二阶、近似均匀 NoC"——对**带宽**对,但 14KB 小 all-reduce 是**延迟约束**(payload 小到 bandwidth 无所谓、纯看跳数×单跳延迟),一棵不管 mesh 距离的 log 树 8 跳可能走很长物理路径。Voxel 实测 dimension-ordered mapping 砍跳数 57%。**改进**:**reduce 树边映射到短 mesh 路径(mesh-aware tree)**。为带宽把拓扑降二阶是对的,但 reduce 尾延迟里它升回一阶——这正是 Voxel tile-to-core 结论反哺本文处。

## 5.8(小)GEMV ≠ GEMM:decode 的 lowering 浪费

decode 是 GEMV(M=1),§3.4 复用 GEMM 向的 Cmct,M=1 padding 到 systolic array 是空间浪费(Voxel 的 spatial-underutilization)。延迟上不亏(S1 本闲),但**能耗/面积亏,且 GEMM-tile 读序未必是 GEMV 想要的读序**(回到 §5.2 NZ-format)。**改进**:给 decode 一条 GEMV 专用 lowering,读序与 §5.2 packed layout 对齐。

---

**收口**:纯权重 decode 路径,改进**不在通信侧**(那半已完整),全在三处被 throughput-S0 框架盖住的地方——① **S0 上面的容量层**(大 MoE 装不下、瓶颈上移,§5.1,最该先定边界);② **设定 S0 的位宽旋钮**(量化推到 sub-byte,§5.3,最大杠杆);③ **被单 token 延迟暴露的接缝**(§5.2 / 5.4–5.8)。一句话:**decode 纯权重路径要从"把 S0 打满"的吞吐心智,切换到"把容量分级 + 把位宽压到底 + 把关键路径接缝填平"的延迟心智。**

---

# 第六部分 · 大激活区(prefill):屋脊线翻面 + batch 与 seq 分叉

> **【已整合 · 以 ffn 为准】** 本部分 prefill 大激活区分析(屋脊线翻面 / batch·seq 分叉 / Groq·Cerebras 对照 / 旧界面适配)已整合进 `ffn-flash-ring-opus-code.md` **§5(prefill 大激活区)**。本文档此部分保留 spec 视角;**细节以 ffn §5 为准**。


> 一期(§1.4)钉死 decode、batch=1、小激活;本部分是它的**反面**。激活一大,decode 那套(钉 S0、把 S1/S2 藏到它影子下、激活全程驻 L1)整个翻面。**两条把激活变大的路——batch 大、seq 长——在线性层里同构,在注意力里分叉**;长 seq 处确实要 ring-attention 一类操作,但在本模型里它不是新原语,是 §2(online-softmax monoid)+ §3.5(compute-shift 循环)两半的合成。本部分仍属 prefill 区、超出一期 decode 范围,但据上半设计判断:**不需发明新抽象**。周边参考(Voxel compute-shift = Cannon systolic / Ring Attention / Striped 因果均衡 / FlashAttention / Megatron SP·CP + Ulysses 的 ring-vs-all-to-all / Groq·Cerebras 在 prefill 的实测取舍)随文标注,来源见节末。

## 6.1 屋脊线翻面:reuse=M ⇒ bound 从 S0 转到 S1/S2

decode 的根是 reuse=1(每权重字节每 token 只用一次,§1.2)⇒ bound 在 S0(DRAM→L1 带宽)。大激活把 **M(= batch×seq 的 token 行数)**从 1 抬到几百几千,**每权重字节被复用 M 次** ⇒ 算术强度从 O(1) 升到 O(M)(Roofline:越过 ridge point 从 memory-bound 翻成 compute-bound,Williams 2009)⇒ **S0 被摊薄、bound 转到 S1(算力)或 S2(NoC)**。这正是 Voxel 实测的两区:decode = DRAM 带宽 bound(Fig.14b),**prefill = 算力 / NoC bound**(Fig.14a:decode 对 NoC 不敏感,prefill 低于 32 B/cycle 就变慢——因每个权重被 prompt 的众多 token 复用、跨核共享激增)。

| | decode(一期) | 大激活(prefill 区) |
|---|---|---|
| M = token 行 | 1 | batch×seq(几百~几千) |
| 算子形态 | GEMV,reuse=1 | GEMM,reuse=M |
| 算术强度 | O(1) | O(M) |
| bound | **S0**(DRAM→L1) | **S1 算力 / S2 NoC** |
| "激活驻 L1"铁律 | 成立(单 token 极小) | **破**——须 tile 激活;只剩恒定大小 reduction state 驻 L1 |
| 屋脊线 | `Σbytes/BW_dram` | `max(S1, S2)`(S0 被复用摊薄) |

**铁律唯一留存的部分**:online-softmax 的 state(m,l,acc)恒定大小、L1 驻留(§3.3.4)——这是大激活下"还能不 materialize S×S"的根(见 §6.4)。

## 6.2 线性层(FFN / QKV / 输出投影):batch 与 seq 完全同构

对 FFN/投影,激活 `[M, hidden]` 的 M 是 batch、seq、还是 batch×seq **无区别**——每个 token 行独立穿过权重。把 decode 的 GEMV 还原成它本就该是的 **GEMM**:

- **沿 M tile 进 L1**:外层流权重 tile(S0),内层让常驻 M-block 穿过累加(Cmct `BlockMmad` 的 L1/L0 blocking 本就这么做,M=1 才退化 GEMV,§3.4)。权重每字节复用 M_block 次 ⇒ S0 per-token 降 M×;§5.8 的"GEMV 浪费 systolic array"自动消失(M>1 喂满阵列)。
- **放置结构不变**:保留 decode 的 TP 权重 shard + 末端 `cc.reduce`(§3.3.6);**M 是纯并行轴、不产生新的跨核 partial**,reduce 对象从 `[1,N]` 变 `[M_block,N]`、树照旧。
- **compute-shift 在这里登场,且就是 Cannon**:GEMM 的跨核形态正是 Voxel 的 compute-shift——共享操作数沿核环**最近邻循环移位、不复制、partial 原地累加**;这就是 **Cannon 算法**(1969):`√P×√P` mesh 上先 skew 对齐、再 `2√P−2` 次循环移位,纯最近邻、比广播/SUMMA 低 O(log P) 延迟,**完美贴 2D mesh**。Voxel 实测 prefill compute-shift 胜 SPMD **46.73%**、胜 dataflow **17.74%**(SPMD 的阻塞 reduce 吃 **49.08%** NoC,Fig.9);dimension-ordered tile-to-core 再砍 NoC hop 至 ≤2 跳、prefill 快 **46%**(2D mesh)。**与本文一贯主张一致**:§3.5 已判 compute-shift 属 prefill;线性层大激活正是它主场(reuse 摊得起环移延迟)。

所以线性层这半:**batch 大与 seq 长用同一套——M-tile GEMM + compute-shift 环,保 TP + cc.reduce,不需新东西。** 差别只在注意力。

## 6.3 注意力 · batch 大(短 seq):batch-并行,不需要 ring

B 条序列互相独立,每条注意力自成一体:
- 注意力按 **batch 切到核 / 核组**,每核独立做自己几条序列的 online-softmax,**归约结构与 decode 一模一样**(只是 B 份)、无跨序列交互 ⇒ **不需要 ring**。
- 真正痛点是**容量**:KV `[B,S,...]`,B 一大装不下(回 §5.1 容量边界);MLA 已把 KV 压成单 latent(head_dim 512、`num_kv_heads=1`,见配置)大幅缓解,但 B×S 仍线性涨。
- **负载均衡**:B 不整除 256 核走 §3.3.9 ragged;真实 serving 各序列 prompt 长度不齐时,**按 token 总数而非序列数摊核**(类 continuous batching),否则长序列把核拖尾(违反 §1.4 不让核闲)。

## 6.4 注意力 · seq 长(prefill):Q&KV 双 sequence-shard → ring 最优

长 S 时 Q、K、V 都是 `[S,d]` 大张量,**Q 也大到没法复制**——这是与 decode 的根本区别(decode 是 1 个 query × 沿 S 切的 KV,§4.1 已沿 S shard KV)。每个 Q 块要见每个 KV 块,四条路:

| 做法 | 通信 | 每核内存 | mesh 上代价 | 裁决 |
|---|---|---|---|---|
| all-gather KV 到每核再本地算 | O(KV×P) | O(全 KV) | — | 长 S **不可行** |
| 每 query 块广播 + 各核本地 KV 段 → merge 树 | O(Q 广播×块)+ 状态 merge | 小 | 有根 / 广播热点 | 可行,有热点 |
| **all-to-all → head-parallel**(DeepSpeed-Ulysses 2309.14509) | all-to-all | O(全 S 的一个 head) | **O(P) 跳 + bisection 热点**,SP 度**被 KV head 数卡死** | **MLA 死路**(见下) |
| **ring:循环 KV 块**(Ring Attention 2310.01889) | O(KV 循环)、**与计算重叠** | 每核一个 KV 块 | **纯最近邻,完美贴 mesh** | **最优** |

**所以长 seq 需要 ring-attention 一类操作**:每核持一个 Q 段 + 一个 KV 段,KV 段沿核环最近邻循环移位,每核对到达的 KV 段做 online-softmax 增量 update,转一圈见全 KV(comm 藏在 attention compute 下 —— Ring Attention 的定义性质,= BPT 2305.19370 的 blockwise attention+FFN 分发到环上)。

**为什么 ring 而非 all-to-all(对本芯片尤其关键)**:Ulysses 用 all-to-all 切到 head-parallel,在 2D mesh 上是 O(P) 跳 + bisection 热点;且 SP 度被 **KV head 数**卡死——**MLA 实质只有 1 个共享 latent KV head**(配置 `num_key_value_heads=1`):128 个 query head 可切,但都 attend 同一 latent ⇒ KV 无法按 head 切、每核仍需全序列 latent ⇒ **Ulysses 解决不了长上下文的 KV 内存**。只能靠 ring 沿 S 切 KV latent。ring/striped 纯最近邻、无 head 上限(USP 2405.07719、LoongTrain 2406.18485 共识:够多 head 时 all-to-all 省、否则 ring;**mesh + 少 KV head 强烈偏 ring**)。

**merge 树(decode)↔ ring(prefill)就是 §3.3.6 / §4.4.2 的 A↔B 翻面搬到注意力**:

| | query | KV | 通信原语 | 搬什么 | = 策略 |
|---|---|---|---|---|---|
| decode | 复制(1 token,小) | shard\<S\> | **merge 树**(§3.3.7) | 小状态 m,l,acc | A 味(末端归约) |
| prefill | shard\<S\>(大) | shard\<S\> | **ring 循环** | KV 块,与算重叠 | B 味(send-as-produced 循环) |

翻面根因仍是 §3.5 的操作数复用:decode reuse=1、无可循环的大共享操作数,只能把小状态 merge 上树;prefill 沿 seq 有复用、KV 是值得循环的大操作数。

**causal 负载均衡(必做)**:causal 下沿 S 朴素连续切核是三角形(后面的 query 见更多 key)、device0 几乎空转;**striped/zig-zag 置换**(Striped Attention 2311.09431:序列条带交错摊核,或 zig-zag 把 chunk `i` 与 `2P−1−i` 配同核)使每轮工作量齐平,实测 256k 时 **1.45×**、786k 时 **1.65×**。WSE 上必做(否则违反 §1.4 不让核闲)。

## 6.5 ring 落到本模型:online-softmax monoid 沿 compute-shift 环循环

**ring attention 不是新原语**——是本文档已有两半的合成:
1. **online-softmax = reduction_state 满配态**(§2.2 online reduction monoid):流式过 key 轴、state 恒定、不 materialize S×S = FlashAttention 的核(2205.14135 / FA-2 2307.08691),这半已有。
2. **KV 环形循环 = compute-shift / 策略 B 的 send-as-produced**(§3.5 / §4.4.2):策略 B 的 `cc` 循环 + `on_arrive` 数据驱动 + 配套 load 就是它的并发骨架(楼梯流水),这半也已有。

落到 ddf(复用 §4.4.2 策略 B 骨架,把 `@sum` 换成 `@online_softmax`,把 collective 换成最近邻环):

```mlir
// 每核持 Q 段(shard<S_q>)+ 一个 KV 段;沿核环循环 KV,online-softmax 增量累积
%st = ddf.reduce.init @online_softmax                         // (m,l,acc) 恒定大小,L1 驻留
ddf.ring axis=core, rounds=%P, carry=%st {                    // 最近邻环 = Cannon 循环移位 / compute-shift
^round(%kv_j : !ddf.dtensor<...repl_seg...>, %s):
   ddf.move.write_notify %kv_local -> next_neighbor, %slot, incr %ctr   // send-as-produced:手上 KV 段推给下一核
   %s1 = ddf.reduce.update @online_softmax, %s, (%Q_local, %kv_j)        // 到达即算(consume-on-arrival),收缩在本核
   ddf.yield %s1
}                                                             // P 轮后每个 Q 段见全 KV ⇒ finalize(%st)
```

与策略 B 楼梯同构:**KV 循环(S2)∥ KV-load(S0)∥ attention-compute(S1)三流水**,comm 藏在 compute 下。**唯一新增**的是"环"这个通信拓扑(§3.3.7 的 notify 树之外再加一种 nearest-neighbor 环)+ zig-zag 的 Q/KV 条带置换——其余全是既有原语。

## 6.6 落到 DeepSeek V4:稀疏 + MLA 把 ring 大半消解,真痛点在容量 / S2

**V4 的长 seq 不是教科书 dense attention**(据本仓 `deepseekV4-inference/` 实测):
- **MLA + 稀疏**:KV 压成单 512-d latent(Compressor 学习门控池化),每层只 attend **top-1152**(window 128 + 压缩/选中 1024;ratio=4 层多一个 indexer 从最多 32768 压缩块 topk 选 1024)。`sparse_attn` 已是 FlashAttention 式 online-softmax + 只 gather 选中行(block=64)+ attn_sink。⇒ **注意力计算不随 S² 爆**,长 S 下每 query 仍只算 ~1152 个 key。
- **确有 prefill 路径,但无 chunked prefill、无任何 sequence/context parallel**:`forward` 按 `start_pos==0`(S>1)分支,`generate.py` 一次性灌整个 prompt;MP=8 只切 head/expert/vocab(纯 TP),**全序列在每 rank 整算**。⇒ "长 seq 的序列并行 / ring"在 DeepSeek 参考实现里**是缺口**——正是本节补的那块。
- **MLA 无权重吸收**(参考实现为清晰 materialize 全 per-head Q):decode 可吸收省带宽,prefill compute-bound 下吸收收益小。

所以 V4 长 seq 的真痛点**不在 ring 本身**,而在:
1. **容量 / S0(接 §5.1)**:压缩 KV / indexer cache 随 S 线性涨(`max_position=1M`;ratio=4 一层压缩 cache 可达 `[262272,512]`),沿 S / 压缩块 shard 到各核 local DRAM,且 indexer 扫 32768 块的选择开销;
2. **S2 升为一等约束**:prefill 下 S2 藏不进 S0(权重被复用、S0 变小),naive SPMD 阻塞 reduce 吃 ~49% NoC(Voxel)⇒ 必须 ring 循环/重叠 + dimension-ordered tile-to-core(Voxel 砍 hop 57%)+ mesh-aware tree(§5.7);
3. **ring 真正服务面**:密集长上下文、或 prefill 阶段**构建压缩表征**(Compressor 对全 S 池化、indexer 对全压缩 cache 打分)这些"必须扫全 S"的步骤;选中后的 1152 是 sparse-gather 后的小密集块。

## 6.7 对照 · 无 S0 的两家(Groq / Cerebras)在 prefill 怎么做 + 收敛裁决

承 §定位 / §3.0:两家无 local DRAM ⇒ 无 S0,prefill 的 bound 与"怎么不 materialize 大激活"故事都不同。

**Groq —— 纯 SRAM、静态 compute-shift;prefill 也 compute-bound,但被 SRAM 容量逼着 scale-out**:
- MXM = systolic(4×320×320 MACC),**数据 E-W 流、指令 N-S 流、无 cache/仲裁/分支预测** ⇒ 片内本就是 compute-shift(**Groq TSP, ISCA 2020**)。prefill compute-bound(大 M 喂满阵列、不吃带宽),decode memory/latency-bound(Groq 自陈);大 M GEMM 由编译器静态 cycle-exact 排过 320-lane × 时间。
- 纯 SRAM(230MB→Groq3 500MB)装不下 ⇒ Llama-70B 要 **~576 片(9 机架,v1;SemiAnalysis 系)**;权重/激活/KV **全在 SRAM、按 TP 把单层切到多片**,上下文长度被聚合 SRAM 逼着(KV 与权重抢 SRAM)。片间 = **软件调度 Dragonfly**(路由编译期排掉、无动态 all-reduce、HAC 256-cycle 同步;**Groq 软件定义 scale-out TSP, ISCA 2022 / Hot Chips 34**)⇒ **rack 尺度的 compute-shift**。即便如此 prefill 仍有实测代价("64k @ 1000 tok/s prefill = 一分多钟",SemiAnalysis)。

**Cerebras —— wafer 是 decode 引擎、不是 prefill 引擎;它甚至把 prefill 卸给别人**:
- wafer = 数据触发空间 dataflow(~90 万 PE,32-bit wavelet,5-bit color tag,CSL,静态布局;**Cerebras SDK / CSL 文档**)⇒ **wafer 尺度 compute-shift**(激活穿过空间铺开的 layer 流水)。Pipelined(整模型铺 wafer,≤44GB)vs Weight-Streaming(权重经 MemoryX 逐层流入、激活驻 wafer;**Cerebras Weight-Streaming / MemoryX blog**)。
- 大模型按 layer 切多片 wafer(Llama-70B 跨 **4× WSE-3 = 176GB**)、**只传激活**;per-layer 高带宽 collective "被直接排除"——因为 **off-wafer ~150GB/s** 太窄("Island Problem:带宽即几何";**SemiAnalysis《Cerebras — Faster Tokens Please》,本仓本地副本**)。
- **关键**:wafer 带宽富、FLOPs 贫(**dense FP16 仅 ~15.6 PFLOPS**;标称 125 PFLOPS 是 8:1 稀疏的"Feldman 公式"营销数;**SemiAnalysis**),**天生是 decode 引擎**;故对长上下文 prefill 正在**解耦**——AWS 集成里 **prefill 跑 Trainium、把 KV 交给 CS-3 做 decode**(**AWS×Cerebras 官宣**),等于承认 prefill 是 wafer 的弱项。公开端点上下文上限 **128k**,1M(DeepSeek-V4)难经济服务;生产最大模型只到 ~120B(70B/405B 已下线;SemiAnalysis)。最优算术强度 ≈ 0.74 ⇒ 正适合 m=1 超低强度 decode,不适合高强度 prefill GEMM。

**裁决 · prefill 让 local-DRAM 芯片"收敛向治 fabric",但只收敛一半**:

承 §定位"S0 一旦不存在,S2 就成主角"——Groq/Cerebras 无 S0 ⇒ 永远 fabric/SRAM-bound,且都用同一招:**把"all-gather 大激活"换成"小激活流过静止的算力",把 fabric/调度当一等资源、从不把整张激活落进内存层次**(Groq 静态 streaming、Cerebras 空间 dataflow)。WSE 有 local DRAM:decode bound 在 S0;**prefill 下 reuse=M、权重被摊薄 ⇒ S0 不再是 binder ⇒ bound 迁向片上算力 + 跨核 fabric(S2),方向上收敛到两家的"治 fabric"命题**。但**只收敛一半**,三条差异是 WSE 的结构优势:

1. **local DRAM 是容量泄压阀**:不被逼进 Groq 的"片数爆炸"或 Cerebras 的 44GB 挤压;长上下文 KV / 全权重可落 DRAM,上限远高。
2. **fabric 是动态相干 NoC(非静态 compute-shift)**:换来灵活,代价是 Groq/Cerebras 用静态/构造性消掉的运行期 sync/all-reduce,WSE 要付——所以 §6.4 的 ring/striped + §5.7 mesh-aware tree 才是把这笔 S2 重新藏好的关键。
3. **regime-dependent**:大 batch / 长 prompt 收敛向 fabric/compute,一旦掉回 decode(M=1)binder 立刻弹回 S0;两家没有 DRAM 轴、永远 fabric/SRAM-bound。

**设计落点**:prefill 路径应**像 SRAM 机器那样设计**(最大化片上激活复用、权重尽量驻留、把跨核/跨片 fabric 的带宽 + 归约调度当 prefill 设计中心 = compute-shift/ring),而 **local DRAM 退居 decode 相 + 长上下文 KV 的泄压阀**;同一块硅、两个 regime、两个 binder。**且 Cerebras 把 prefill 卸给 Trainium 反过来印证**:纯 SRAM 是 decode 引擎、prefill 是其弱项;**有 local DRAM 的芯片反而更适合 prefill**(能从 DRAM 摊销权重 + 容量阀)——所以 WSE 不该学 Cerebras 卸 prefill,而应**在片上用 compute-shift/ring 把 prefill 做掉、把 S2 当设计中心**。

## 6.8 旧编程界面(§3 三层)支不支持 prefill?——核心抽象原样成立,只两处真改

把 §3 的三层界面逐层对 prefill 体检:**map + reduction_state、三层分工、KPN 原样成立(印证 §6.0"不需发明新抽象"),增量集中在两处真改 + 两处小扩展**。

| 层 / 机制 | prefill 支持度 | 增量 |
|---|---|---|
| **第三层 tile IR**(§3.4) | **天然支持、甚至更适配** | Cmct GEMM 本就是 M>1 的 GEMM(decode 的 M=1 才是退化、§5.8 浪费阵列),prefill 把阵列喂满;FlashAttention 式 `sparse_attn` 已在(V4 kernel.py)。**无改动** |
| **第一层 DSL**(§3.2) | 基本支持 | 激活多一根 M(batch/seq)轴;placement 代数(借 DTensor,§3.1.2)本就能切任意轴,只需把 **M 轴 shard(batch-/sequence-parallel)列成一等放置**;online-softmax monoid 已可注册(§3.3.4)。**小扩展** |
| **第二层 ddf IR**(§3.3) | 大体支持,缺一种拓扑 | `stream`(M-tile + key 轴流式)、完成计数、`on_arrive`、send-as-produced(策略 B)全 carry over;**唯缺最近邻"环"拓扑**——现有 `cc.*` 是 notify **树**(扇入归约),prefill 的 compute-shift/ring 是操作数**转圈**。**真改①:加 `ddf.ring`**(但只是组合既有 `write_notify`+`on_arrive`+`load`,非新机制,§6.5) |
| **Verifier**(§3.3.8 规则8) | **被 ring 触发、要打补丁** | 规则 8 要 dataflow 图**无环**,而 ring 物理拓扑**就是环**(核 i 依赖 i−1 依赖…依赖 i)。**真改②**(见下) |
| **cost model / 屋脊线**(§1.4) | 公式 carry over | `max(S0,S1,S2)` 结构不变;reuse=M 让 S0 摊薄、bound 自然滑到 S1/S2。"钉 S0"是 decode 建议、非结构约束;"激活全程驻 L1"铁律松绑成"**tile+stream 激活、但 reduction state 仍驻 L1**"(§6.1)。**只换主导项** |

**两处"真改"里 verifier 那条最该讲清(也最漂亮)**:ring 看着违反"无环",其实不违反——**它的环依赖是跨轮的**(第 r 轮消费第 r−1 轮转过来的 KV 块)。解法不是放弃无环铁律,而是让 verifier 认识到:只要(a)循环槽**双缓冲**(收第 r+1 轮入槽 B、同时算第 r 轮槽 A)、(b)**有限轮数 P**、(c)**仅最近邻**,**按轮展开后就是无环的 P 级流水** ⇒ 仍 deadlock-free——这正是 systolic / Cannon 的死锁自由论证(§6.2)。所以 verifier 加一条:**ring 的 carried 依赖按轮流水(双缓冲 + 有限 + 最近邻)即合法**,"无环"对展开图仍成立。

**一句话**:界面的**抽象层**(map+reduction_state、KPN、三层)对 prefill **零改动**;**实现层**只补 ddf 的 ring 拓扑(+ verifier 给它的有界环放行)、DSL 的 M 轴放置、cost-model 换主导项。而 ring 本身 = online-softmax monoid(§2.2)沿 compute-shift 环(§3.5)——两半都已是一等公民,所以"支持 prefill"本质是**把已有两半接起来 + 给环写一条死锁证明**,不是重做界面。

## 收口 + 来源

**一句话**:大激活 = 离开 decode 的 S0-bound 区、屋脊线翻到 S1/S2。**线性层 batch 与 seq 同构**(M-tile GEMM + compute-shift 环 = Cannon,保 TP + cc.reduce);**注意力分叉**——batch 大 = batch-并行无 ring(痛点容量),seq 长 = ring/striped(= online-softmax monoid 沿 compute-shift 环循环 + zig-zag 均衡),且 mesh + MLA 单 latent KV head 下 **ring 压倒 all-to-all**。V4 因稀疏 + MLA 把 dense ring 大半消解,真痛点回到容量(§5.1)与 S2(§5.7)。对照 Groq/Cerebras:无 S0 者永远治 fabric、且 Cerebras 已把 prefill 卸出 wafer;**WSE 大激活下收敛向治 fabric 但只一半——local DRAM 仍是容量泄压阀,反而比纯 SRAM 更适合自做 prefill**。**全程不需发明新抽象**:map + reduction_state(§2)+ compute-shift/ring(§3.5)已够,缺的只是把"环拓扑 + 因果 zig-zag 均衡 + S2 屋脊线"显式化。

**来源**(2026-06 核访):
- Voxel(compute-shift = Cannon 式 systolic 环;prefill NoC):arXiv:2604.26821(§4.1 Fig.9 / Fig.14)
- Ring Attention:arXiv:2310.01889|Striped(因果均衡):arXiv:2311.09431|FlashAttention / FA-2:arXiv:2205.14135 / 2307.08691|BPT:arXiv:2305.19370
- Megatron 序列并行:arXiv:2205.05198|DeepSpeed-Ulysses(all-to-all):arXiv:2309.14509|ring-vs-all-to-all 共识:USP arXiv:2405.07719、LoongTrain arXiv:2406.18485
- Cannon 算法:Cannon 1969 thesis;Lee et al. ICS 1997(generalized)|Roofline:Williams/Waterman/Patterson, CACM 52(4) 2009
- Groq:TSP ISCA 2020(MXM/functional-slice/确定性)、Software-defined scale-out TSP ISCA 2022(Dragonfly/HAC)、https://groq.com/lpu-architecture ;576 片/Llama-70B(SemiAnalysis 系)
- Cerebras:Weight-Streaming / MemoryX https://www.cerebras.ai/blog/linear-scaling-made-possible-with-weight-streaming 、CS-3 vs Groq、AWS×Cerebras 解耦 prefill/decode;**SemiAnalysis "Cerebras — Faster Tokens Please"**(dense 15.6 vs 稀疏 125 PFLOPS、off-wafer 150GB/s、Island Problem)——本仓本地副本 `Cerebras_Faster_Tokens_Please_extracted.txt`
- DeepSeek V4 prefill / MLA / 稀疏 / MP=8:本仓 `deepseekV4-inference/`(model.py / generate.py / kernel.py)、`deepseekV4-config.json`
