# WSE 双文档对抗式审视 · 完整报告

> **审视对象**:`wse_local_memory_programming_model.md`(设计文档)+ `ffn-flash-ring-opus-code.md`(实现补充)
> **日期**:2026-06-29 · **方法**:多 agent 对抗式审视 + 重读核验 + web 外部事实核查 · **产出方**:Claude Opus 4.8
> **性质**:审视报告(诊断),非修订件;P0/P1/P2/P3 修订清单见末尾。结论以"对抗核验后裁决"为准,非原始 critic 主张。

---

## 0 · 方法与可信度

| 环节 | 规模 | 结果 |
|---|---|---|
| 内部对抗 critic(四轴:thesis 完备性 ×2 / IR soundness ×2 / V4 实例 ×1 / 跨文档一致性 ×1) | 6 条 | 36 findings |
| 对抗核验(skeptic 重读原文,默认怀疑批评) | 24 verify | **real 10 / overstated 7 / misread 6 / invalid 1** |
| thesis 反例终审(单独补验) | 4 verify | real 1(降级)/ overstated 3 |
| 外部 web 事实核查(抽取 16 条外部声明逐条求证) | 16 claim | **confirmed 13 / partly 3 / refuted 0** |

**对抗核验挡掉了 ~29% 的假阳性**(6 误读 + 1 不成立)——下列 real 均经得起重读。

**执行说明(留档备查)**:首轮 workflow 中 thesis 反例 critic 卡死在 StructuredOutput 序列化死循环,而 `await pipeline` 的整体 barrier 要求所有 mission 完成才放行,导致后续 web 事实核查整段未启动。findings 从 30 份 subagent transcript 抢救后,thesis 反例与 web 核查以精简 workflow 单独补跑。故 thesis 反例这一条的核验与其余 5 条 critic 略有错位,已在轴一注明。

---

## 一句话总评

> **设计内核扛住了对抗**:online_softmax 的 monoid 结合律经数值核查成立、类型系统(PLACEMENT×STORAGE 正交 + shard≠partial)立得住、**16 条外部事实 0 条被推翻**。真问题不在 thesis,在两处:**① DeepSeek V4 实例有 7 个具体硬伤;② 两条完备性/soundness 表述过度声明、需收窄域**。scan 反例是真但窄的分类学缺口,不掀翻完备性。

---

## 轴一 · 核心 thesis 完备性 —— 扛住,但口号要收窄、scan 要具名

**结论:thesis 比 critic 指控的更强。** 四条攻击里三条被核验判为 overstated。

- ✅ **online_softmax 的 merge 真满足 monoid 结合律**(concept critic 数值核查),且文档诚实区分"数学结合律(给编译器选树)vs bitwise 复现(P-ary 按源 fold 因 fp 不结合 ⇒ 需固定 drain 序)"——`ffn §6.4 行865` 已写明两档,thesis-5"自承裂缝未处理"是**误读,文档恰恰处理了**。
- ⚠️ **thesis-1(real,但降 critical→major)**:口号"一切算子 = map + reduction_state"是全称断言,实际只构造性证明了"三类操作数溢出 × 两根部署轴 + monoid 归约"这个真子集。落差**为真**,但文档在 `ffn §0.1 / §0.3 step5 / §8.5.2 / 行1148` **四处显式围栏**("诚实边界:不覆盖数据依赖动态 dispatch")——是 framing 松弛,非"假完备性证明"。
- ⚠️ **thesis-2 / thesis-3(scan/cumsum,降为 overstated)** —— 缺口真、但 critic 把理由讲错了:
  - **真的部分**:cumsum 确实无法表达为该文档的 reduction_state(`finalize(state)→单一 result`,而 scan 要逐位置出 N 个前缀);两文档 grep `scan/cumsum/prefix/前缀` **零命中**;"selection 正交 dispatch"的排除(`§8.5.2`,只罩"决定地址集合"的 MoE/稀疏选块)**确实罩不住 scan**(scan 数据无关、出值不出地址)。它是 thesis 两类原语之外的**第三种 dataflow 形状**。
  - **critic 错的部分**:它说 cumsum"严格串行、state=O(输出长度)"——**错**,结合性前缀和是教科书 parallel-scan(Blelloch),carry 是 O(1) running prefix。真正原因不是"串行",是"带 carry 逐元素出值"这个形状。
  - **为何不致命**:完备性命题自限于"撑爆 L1 的容量溢出"轴,而 scan 多是小轴廉价算子(MoE 容量路由 token-count cumsum、top-p CDF、indexer 累计阈值切点,轴长几千),**不在该轴**;且文档已有 `ddf.stream carry=` / `ddf.ring` systolic 两种 carry substrate,可表达性未被证伪。

**轴一修订**:① 口号收紧为"**撑爆 L1 的三类操作数** = map + reduction_state";② 在 `§8.5.2` 第四类边界旁补一句"**串行/scan(逐位置输出、非定长归约)同属正交第三形状,一期不下硅**"——像点名 selection 那样点名 scan,缺口即消解。

---

## 轴二 · 三层 IR soundness —— 强且自省,但 verifier 有一处真漏检

**结论:这是最难破的一轴**(两条 critic 都主动承认文档预判了多数攻击点)。类型系统 PLACEMENT×STORAGE 正交 + shard≠partial 是 solid 的核心。3 条真问题:

- 🔴 **real:verifier 规则 7 只做容量配平、不查"循环 buffer 占用"**(`ffn §7.6` / `MAIN §3.3.8`)。与被判 overstated 的"无环 by construction ⇒ 死锁自由"是**一体两面**:结论(死锁自由)被夸大且有自省,**但底层 verifier 漏检是实的**——persistent mega-kernel 里多个 reduce 共用虚通道时,**有限 NoC buffer 的资源死锁(buffer 占满的循环等待)≠ 数据依赖环**,能从规则 7 下逃逸。这是无 global memory + 长驻留 mega-kernel 架构下的真风险,值得补一条"循环占用/credit 不变量"。
- 🔴 **real:epoch/slot 生命周期未提升为全局不变量**(`ffn §7.2(8)`)。"旧轮 notify 污染新轮 = 跨 token 数据竞争"被识别为正确性关键,却只出现在 `§3.3.7` 流式 allgather 局部。decode 逐 token 复用同一批 buffer,这个该是全局规则。
- 🔴 **real:Stream-K 只借了名字**(`ffn §3.4`)——见轴五 web 印证,合并陈述。
- ⚠️ overstated:"S2 与 S0 不同物理通道、不抢带宽"被当作"S2 全藏进 S0"的硬前提,但这是对**未定型硬件**的强假设(S2 落地端仍是远端核 L1 写入);"类型系统全静态、无法表达数据依赖 placement"——成立但文档已把它划进第四类排除。

---

## 轴三 · DeepSeek V4 实例 —— 重灾区,7 个具体硬伤(real 最密集)

**web 已确认 V4-Pro 是真实模型(2026-04-24 开源)、常量正确**,所以这些不是"模型理解错",是**三层分解落地时的具体标注错误**,逐条可改:

| # | 错误 | 位置 |
|---|---|---|
| 🔴1 | **config 里根本无 `num_kv_heads=1` 字段却称"见配置"**——行为对(`num_key_value_heads=1`),但引的字段名/文件错(root `deepseekV4-config.json` 无此键;HF/inference config 用 `num_key_value_heads`) | `MAIN §6.4 行1059 / §5.7 行1043` |
| 🔴2 | **`partial<384tok>` 维度 384 错误** | `ffn §9.5 行1228` |
| 🔴3 | **`wo_b` 收缩轴 16384 语义标"head·group"错**,真实来源是 `o_groups × o_lora_rank` | `MAIN §4.1 行351 / §4.2 / §4.5` |
| 🔴4 | **⓪ indexer placement 自相矛盾**:同处同时 `idx_cache shard<block>` 和 `64 index-head shard`(互斥),且推导方向用反 | `ffn §9.5 行1226-1230` |
| 🔴5 | **MLA KV 侧低秩压缩(wkv→kv_norm→RoPE→写 KV cache)在 capstone 三层分解整段缺失**——只写了 Q 侧 | `ffn §9.5 行1210-1220` |
| 🔴6 | **`wkv` 定性三处冲突**:§4.1"小权重 replica" / §4.2"无跨核 collective" / ffn §9.1"权重过大→场景一" | 跨三处 |
| 🔴7 | **q/kv 投影小 collective 计数表述不一致** | `MAIN §4.2 行706 vs 705/713` |

**外加 web 揪出的架构标签问题(partly)**:**把 V4 标成 "MLA" 是过时/错误的标签**,且"512-d 共享 latent KV"把两种机制混为一谈。operational 结论(KV 不能按 head 切 ⇒ Ulysses/all-to-all 死路)对,但**"MLA"这个词在 V4 上 web 核为不准确**——建议全文复核 V4 的注意力架构命名。

✅ 经核验确认对的:`num_kv_heads=1 ⇒ KV 只能 over-S/block shard、不能 over-head shard`(判断本身对,尽管引的字段名错)。

---

## 轴四 · 跨文档一致性 & 冗余 —— 术语守得好,但导航有系统性裂缝

- ✅ **锁定术语零回退**:全仓 grep 无"四件套/四个洞/契约/中性元/schedule 开关",也没用"算子"指代 operation——这一项 solid。
- 🟡 **overstated 但确需改:主文档 §4/§6 标了"已整合 stub",实则仍保留 ~340 行全文**(行654/1009)——违背 CLAUDE.md"逐字重复只在 ffn",是真漂移源。
- 🟡 **裸 §号二义**:`§3.4`(MAIN=第三层 tile IR vs FFN=ddf.ring 拓扑)、`§6.4`(MAIN vs FFN)消歧规则自己不自洽,行651 指向错误。decode/MoE 专家最需要精确导航处恰在这。
- ⚪ misread:"四件分离缺位主文档"(§2.3 其实有,只是叫法不同)、"放置传播'唯一地'过强"(§3.3.6 其实列了 cost-model)——批评误读,文档无碍。

---

## 轴五 · 外部事实核查(web) —— 几乎全对,3 处 partly 是真 insight

**13 confirmed / 0 refuted**——逐条核实无误:

- **Cerebras WSE-3**:900K 核 / 44GB SRAM / 21 PB·s / 48KB 每核(官方 + IEEE Spectrum + HotChips 2024)。
- **Cerebras 算力**:dense FP16 ~15.6 PFLOPS,标称 125 PFLOPS 是 8:1 稀疏营销数(SemiAnalysis,本仓本地 PDF 逐字吻合)。
- **Groq**:230MB·80TB/s(gen1)→ 500MB·150TB/s(Groq3,NVIDIA 官方 blog 印证);纯 SRAM 无 DRAM 层。
- **Groq TSP**(ISCA 2020):全静态 cycle-exact 调度、确定性 ISA、无 cache/无动态仲裁——逐条吻合。
- **Groq 组网**:Llama-70B ~576 片、软件调度 Dragonfly——确证(机架数见订正)。
- **GroqFlow / cstorch=XLA / CSL dataflow**:高层与低层栈描述全部确证。
- **DeepSeek-V4-Pro**:hidden 7168 / 61 层 / 128 head×512 / q_lora 1536 等常量与 HF 官方 config 逐字一致;**确认是真实开源 MoE 模型,非类比**。
- **61 层 ratio 128/4**:`compress_ratios` 解析为 31×128 + 30×4 + 1×0(MTP block,idx61),确证。
- **FlashAttention / online-softmax**:恒定 state (m,l,acc) + running-max rescale + finalize=acc/l,与 FA-2 Algorithm 1 吻合。
- **GPU Inductor flex_decoding / flash_api**:跨 block combine 落 kernel 之外、独立 combine kernel,与 PyTorch Flash-Decoding 博客一致。
- **Ring / Striped / Ulysses / Cannon** 文献:Ring(2310.01889)comm-compute 重叠纯最近邻、Striped(2311.09431)拉平 causal 负载——全部确证。

**3 处 partly(都咬住内部审查同一点):**
1. **Stream-K**(印证轴二 real):机制对(MAC 迭代量均衡切 K 避尾块、fixup 合 partial),但**被当作 CATLASS 源码逐字引用的命名空间/常量名/文件路径与公开 CATLASS 对不上**——"代码细节失真"。配合内部"Stream-K 只借名字、没体现 occupancy 驱动动态 K 负载均衡"——**要么补全语义、要么别用 CATLASS 真实符号名**。
2. **DeepSeek V4 "MLA" 标签**(印证轴三):过时/错误标签,见轴三。
3. **helion `pto`/pypto**:私有内部 fork,web 查不到 → **unverifiable 非 refuted**(结构性论断 confirmed)。

**一处小订正**:Groq Llama-70B 组网,文档"9 机架"应为"**8 机架**"(文档自引的 SemiAnalysis 源即 8)。

---

## 修订清单(按优先级)

**P0 — 事实错误,必改(全在 V4 实例):** ✅ **已执行 2026-06-29**

> 全 7 条已落地(MAIN 7 处 + ffn 10 处编辑,逐条对照本地 `deepseekV4-inference/model.py` + `config.json` ground-truth)。**#7 翻案**:`Attention` docstring 自称 "Multi-head Latent Attention (MLA)"、config 亦无异名字段 ⇒ **MLA 标签正确、保留**;web 的"过时标签"高估,实修的是 latent(=`wkv` 单投影)与 Compressor(块压缩)被混为一谈。完成批注见各条。
1. ✅ "见配置 `num_kv_heads=1`" 伪引。**更正报告自身**:config **既无 `num_kv_heads` 也无 `num_key_value_heads`**——1 KV 头是结构属性(`wkv:Linear(7168→512)` 单投影、128 query 共享)。已删伪引、改述 wkv 结构。
2. 改 `ffn §9.5 行1228` `partial<384tok>` 维度。
3. 改 `MAIN` wo_b 收缩轴语义"head·group"→`o_groups × o_lora_rank`。
4. 修 `ffn §9.5` ⓪ indexer placement 自相矛盾(二选一 + 摆正推导方向)。
5. 补 `ffn §9.5` capstone 缺失的 MLA KV 侧压缩 append 路径。
6. 统一 wkv 在 `§4.1/§4.2/§9.1` 三处的定性。
7. ✅ ~~复核 V4 "MLA" 标签~~ → **MLA 经 model.py 核实正确、保留**;改为澄清 latent(`wkv` 单投影)vs Compressor(块压缩)的混用(`MAIN §6.6` / `ffn §5.4`)。

**P1 — soundness 漏洞,该补:** ✅ **已执行 2026-06-29**
8. ✅ verifier 从 9 条扩到 **11 条**:新增**规则 10(资源/buffer 死锁自由**:有界 slot 循环占用——slot 等待图无环 + `depth≥outstanding` 静态查,非 runtime credit);全文"无环⇒死锁自由"收窄为"无**数据依赖**环⇒无数据依赖死锁"(KPN 执行模型 §3.2、KPN→ddf 表 §3.3、§3.3.8 不变量 ④、§7.6 规则 8 一致改)。
9. ✅ 新增**规则 11(epoch 闭合)**:epoch 从 §3.3.7 流式 allgather 局部**提升为全局**(reduce 树/ring/allgather 皆适用);§3.3.8 核心不变量补 ⑤⑥。
10. ✅ **按用户决定:停用 CATLASS 真实符号名**(不补 occupancy 语义)。两文档所有 CATLASS(`Cmct`/`BlockMmad`/`KernelMatmulStreamK`/`BlockEpilogueStreamK`/`workspaceGlobal_`/`SplitkReduceAdd`)与 AscendC(`SoftmaxFlashV2`/`TQue`/`LocalTensor`/文件路径等)**具体符号全通用化**(`stream_k_matmul`/`block_mmad`/`online_softmax_flash`/`dbuf<depth=2>` 等),三段 C++ 块整段改写;**保留**:Stream-K 算法名(已发表、真实)、CATLASS/AscendC 各处生态指代一次(注"符号名示意、不逐字绑定")、`Ddf*` 自有名、pypto。独立 grep 验证专有符号残留 = 0、围栏配对。

**P2 — thesis 表述收窄(不动内核,只动 framing):** ✅ **已执行 2026-06-29**
11. ✅ **按用户决定:口号旁加半句、不换口号**。MAIN §0 一句话 + §2.1 thesis 旁各加边界注"(指撑爆 L1、需切分的算子;dispatch 与 scan/前缀属正交类,见 ffn §8.5.2)";签名口号"一切算子 = map + reduction_state"**保留**。
12. ✅ ffn §8.5.2 把 **scan / 前缀(carry-and-emit)** 像 selection 一样**具名排除**;机制写对了——轴保持出 N 个逐位置值、与 reduction **共用同一 online monoid**(只差 emit-at-`update` vs emit-at-`finalize`)、**可并行非串行**(up-sweep 复用 reduce 树 + down-sweep,O(log n) 深度 O(1) carry)、硬件可表达但未列一等 operation,**避开 critic 的"串行/O(n) state"误区**。

**P3 — 一致性卫生:** ✅ **已执行 2026-06-29**
13. ✅ **按用户决定:砍成设计级骨架(非全 stub)**。MAIN §4.4(三层 MLIR 走查)→ 指针 + 设计要点、§4.5 cost 表 → 指针、§6.5 `ddf.ring` MLIR → 指针;**保留** §4.1 放置决策(WSE-vs-MP=8)、§4.2 算子归位 + "选择vs内在"、§4.3 collective 计数、§4.5 cost 原理 + MoE dispatch、§6 全部 prefill 设计分析(屋脊线翻面/batch·seq 同构/ring 四路/Groq·Cerebras 对照/旧界面体检)。MAIN **−217 行**(1155→938);§4.4.1/§4.4.2 交叉引用(两文档 21 处)同步改 §4.4、FFN dbuf 引用改指 §2.5、围栏配对。
14. ✅ FFN 4 处裸 `§3.4`/`§6.4`(实指 MAIN 却没前缀)加"主文档"前缀;其余裸引经逐条核对都指 FFN 自己或已带"基准/主文档"前缀、正确(finding 担心的"行651"现为行643、本就是"基准 §3.4"、对)。
15. ✅ Groq "9 机架"→"8 机架"(MAIN;FFN 无此数)。

---

*附:本报告由 6 critic(四轴对抗)+ 24 verify(重读核验)+ 4 thesis 终审 + 16 web 事实核查合成;原始 finding 与 verdict、web 来源 URL 留存于会话 workflow transcript。*
