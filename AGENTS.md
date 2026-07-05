# AGENTS.md — WSE 算子编程模型设计

## 最高原则：八荣八耻

以下规则作为本仓库内 agent 协作与执行任务的最高原则：

- 以臆想接口为耻，以查档求证为荣。
- 以模糊开工为耻，以对齐需求为荣。
- 以脑补业务为耻，以请示规则为荣。
- 以新增冗余为耻，以复用存量为荣。
- 以省略校验为耻，以完备测试为荣。
- 以乱改架构为耻，以恪守规范为荣。
- 以不懂装懂为耻，以坦诚存疑为荣。
- 以批量乱改为耻，以分步迭代为荣。

## 项目
为华为昇腾新的 **Groq/Cerebras-like 芯片("WSE")** 提炼算子编程语言 / DSL / IR 的**设计与论证**(不是写生产代码):提出"一切算子 = map + reduction_state"的编程界面、论证它对这台**无 global memory** 的硬件完备、落到三层 IR + DeepSeek V4 实例。内容全在 `software-analysis/`(repo 规划分多个顶层目录,这是第一个)。

## 硬件前提(一切机制判断的基础)
- 每核 = 计算单元 + **L1**(SRAM、全局编址、计算只写本核 L1、可 NoC 写远端 L1)+ 私有 **local DRAM**(~300MB、不跨核、只与本核 L1 显式 copy)。**无 global memory / HBM / L2**。~256 核 2D mesh/torus(拓扑距离是二阶优化)。
- 比 Groq **多一层 local DRAM** = 容量红利(weight-stationary 装得下)+ 带宽约束(decode 的 bound 在 `local DRAM→L1` 这条流)。
- 第一优先 workload:单 token 低延迟 decode、mega-kernel 融合。

## 核心 thesis(贯穿全部文档)
**一切算子 = `map`(本地产出,可能 partial)+ `reduction_state`(消解 partial)+ `placement` + `movement`。**
- `reduction_state` = **online reduction monoid**,四个 `operation`:`init` / `update` / `merge` / `finalize`。**`sum` 退化态**(merge 裸加、无 finalize)↔ **`online_softmax` 满配态**(merge 带 running-max rescale、finalize = `acc/l`)。走相同 lowering、只 merge 不同。
- **两正交轴**:容量 streaming(核内 `update`,轴装不下 L1 触发)/ 分布 reduction(核间 `merge`,归约轴被 shard 产 `partial` 触发)。
- **三 movement**:`stream`(核内容量流,S0,数据不动)/ `ring`(跨核 systolic dataflow,S2,KV 绕环、**无 merge**)/ `reduce_tree`(跨核 collective,S2,state 上树、**有 merge**)。
- **`shard` ≠ `partial`**:`shard`=切存储(concat 重建、无需归约,权重/KV);`partial`=切计算(reduce 重建、必须归约,split-k 输出/跨核 attention state)。
- **三层 IR**:① 用户 DSL ② ddf IR(分布数据流)③ PTO-like tile IR(复用 CATLASS `BlockMmad`/Stream-K + AscendC `SoftmaxFlashV2` + pypto/helion)。
- **S0/S1/S2 屋脊线**:S0 = `local DRAM→L1` 搬运 / S1 = 核内计算 / S2 = 核间通信;decode 钉 S0、S1·S2 藏其影子下;prefill(reuse=M)屋脊线翻面、bound 转 S1/S2。

## 文档地图(读前必看 —— 含分工与"别碰的")
- **`software-analysis/wse_local_memory_programming_model.md`** = **设计文档(入口)**:硬件 + 核心思想 + 三层 IR **原理** + 第五部分风险分析 + Voxel/Groq/Cerebras 对照。持**设计理念 / 原理 / 要求**。
- **`software-analysis/ffn-flash-ring-opus-code.md`** = **实现补充**:可执行四场景(FFN/Flash/Ring/RMSNorm)+ 完备性证明 + **ddf 规范全本(§7)** + DeepSeek decode capstone(§9)+ helion 对照。持**规范全本 / 可执行 / 证明**。
- 两者**双向交叉引用、各自完整**——逐字会重复的"规范全本 / 代码"只在 ffn;改其一时注意另一份是否需同步(设计理念以主文档为准、规范与实现以 ffn 为准)。
- reduction_state 深挖要点已并入**主文档 §3.3.4 + ffn §7.5**;`wse_reduction_state_dataflow.md` **保留为历史存档(不再维护、不作参考对象)**。
- `wse_distributed_dataflow_ir.md` = **已整合进 ffn §7 并删除**(不再单列)。
- **不改内容**:`ffn-gpt-code.md`、`wse-gpt.md`、`*-review-gpt.md`(均为 GPT 产物);review 文件保留(`ffn-flash-ring-opus-code-review-opus.md` 是"第一层动词准入判据"的出处)。
- `deepseekV4-config.json` / `deepseekV4-decode_128k_ascii_shapes.md` / `deepseekV4-inference/` = V4 配置与 shape 参考。

## 工作约定
- 用户 = 华为昇腾 NPU 软件架构师:要**机制级技术判断、中文、不要 sycophantic**(方案要多思考、别"我说啥就是啥")。
- **术语已锁定(全英文)**:`online reduction monoid`、四个 `operation`(**不说"算子"**——那指 kernel)、`init/update/merge/finalize`、`stream/ring/reduce_tree`、`sum` 退化态 / `online_softmax` 满配态。**别回退**成 "四件套 / 四个洞 / 契约 / 中性元 / schedule 开关"。
- 第一层 DSL = **四件分离**(`score`/`mask` map · `reduction_state` · `movement`),**不提供 `attend`/`softmax`/`rmsnorm` 大动词**(准入判据:只有 map 配当动词;组合算子由用户组合;selection=top-k 是正交 dispatch、非归约)。
- DeepSeek V4 常量:hidden 7168、128 head × head_dim 512、**MLA `num_kv_heads=1`**、moe_inter 3072、384 routed + 1 shared 选 6、61 层(ratio 128/4 交替)、稀疏 top-1152(window 128 + 压缩/选中 1024)。

## Git
- 私有 repo `github.com/nalinaly/local_memory_program`,身份 `nalinaly <nalinaly@163.com>`,commit message 结尾:`Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`。
- **`.env` 绝不提交**(已 `.gitignore`);`.claude/` 已 ignore。commit / push 仅在用户明确要求时;在默认分支上先开分支。
