# WSE docs 信息保真补充执行计划：保留原始稿关键判断，同时保持前两个文档精简

## 0. 本计划目的

本计划用于指导 Codex CLI 对当前 `docs/` 最新版文档做一轮**信息保真补充**。

本轮核心原则：

> 尽量不丢失原始稿中有价值的技术判断，但不要破坏前两个文档的精简性。

也就是说：

```text
wse_operator_language_requirements.md
wse_ir_and_hardware_mapping.md
```

这两个文档已经是主线和规范入口，不应继续扩写成大而全的旧稿。

原始稿中被压缩掉但仍有价值的信息，主要应放入：

```text
wse_operator_examples.md
wse_appendix_and_open_issues.md
```

其中：

- examples 承接“例证 / 反例 / casebook”；
- appendix 承接“横向对照 / roadmap / open issues / 后续设计空间”。

---

## 1. 输入文件

Codex 执行时需要参考：

```text
docs/
  README.md
  wse_operator_language_requirements.md
  wse_ir_and_hardware_mapping.md
  wse_operator_examples.md
  wse_appendix_and_open_issues.md

原始稿：
  wse_local_memory_programming_model.md
  ffn-flash-ring-opus-code.md
  wse_reduction_state_dataflow.md
```

如果本地文件名带编号，例如：

```text
wse_local_memory_programming_model(2).md
ffn-flash-ring-opus-code(1).md
wse_reduction_state_dataflow(1).md
```

请以用户最新上传的原始稿为准。

---

## 2. 本轮总体策略

### 2.1 前两个文档只允许“小补丁”

以下文件只允许短补丁，不允许长篇扩写：

```text
docs/wse_operator_language_requirements.md
docs/wse_ir_and_hardware_mapping.md
```

主文档 `wse_operator_language_requirements.md` 原则上不动。  
IR 文档 `wse_ir_and_hardware_mapping.md` 只允许补两个短段：

1. Alg 层动词准入判据；
2. 自定义 `reduction_state` 开放注册 + verifier 守门。

### 2.2 主要补充到后两个文档

主要改：

```text
docs/wse_operator_examples.md
docs/wse_appendix_and_open_issues.md
```

具体：

```text
wse_operator_examples.md：
  - movement 为什么必须一等：helion / GPU / WSE 对照；
  - RMSNorm：装得下但仍不作为 opaque op；
  - DeepSeek V4 realism note：HC / sparse attention / indexer。

wse_appendix_and_open_issues.md：
  - Voxel：远端 DRAM 可达 vs WSE 私有 DRAM，Voxel 押 mapping / WSE 押 reduction algebra；
  - Prefill：屋脊线翻面，decode S0-bound -> prefill S1/S2-bound；
  - Open Issues：DRAM bank / row-buffer / quant layout / prefetch / mesh-aware reduce tree 等少量条目。
```

### 2.3 不要恢复旧稿的大段代码

不要把原始稿中的以下内容搬回：

```text
大段 Python / numpy reference DSL；
完整 ddf 指令全集；
完整 DeepSeek 全层逐算子走查；
完整硬件数字和链接清单；
长篇 FFN / Flash / Ring 可执行代码；
长篇 NZ-format / fp8 / bank / quant 性能细节。
```

只恢复**技术判断**，不要恢复旧稿的“代码体量”。

---

## 3. 需要恢复的信息总表

| 原始稿信息 | 是否恢复 | 放入位置 | 形式 |
|---|---:|---|---|
| movement 必须一等：helion / GPU / WSE 对照 | 是 | `wse_operator_examples.md` | 新增 case |
| 第一层 / Alg 层动词准入判据 | 是 | `wse_ir_and_hardware_mapping.md` | 短表格 |
| RMSNorm 装得下但仍不 opaque | 是 | `wse_operator_examples.md` | 新增基础 case |
| DeepSeek V4 HC / sparse attention / indexer / top-1152 | 部分恢复 | `wse_operator_examples.md` | realism note |
| Prefill 屋脊线翻面 | 是 | `wse_appendix_and_open_issues.md` | roadmap 小节 |
| Voxel 押 mapping / WSE 押 reduction algebra | 是 | `wse_appendix_and_open_issues.md` | 2.6 补充段 |
| 自定义 reduction_state 开放注册 + verifier 守门 | 是 | `wse_ir_and_hardware_mapping.md` | 短段 |
| Python 可执行 DSL / 自测代码 | 否 | 不放 | — |
| 完整 ddf 指令全集 | 否 | 不放 | 已由 IR 文档承载 |
| DeepSeek 全层大走查 | 否 | 不完整恢复 | 只保留 realism note |
| NZ-format / fp8 / bank / quant 细节 | 少量恢复 | appendix Open Issues | bullet |

---

# Phase 1：IR 文档短补丁

目标文件：

```text
docs/wse_ir_and_hardware_mapping.md
```

## 4. 补丁一：Alg 层动词准入判据

### 4.1 放置位置

放在 Alg 层介绍附近，建议位置：

```text
Spec / Alg / DDF / HW 分层说明之后
reduction_state declaration 之前
```

如果文档已有类似小节，请合并，不要重复。

### 4.2 目的

恢复原始稿中的关键判据：

> Alg 层能不能出现某个“动词”，不是按高级 / 低级划分，而是按类别划分。高阶 map 可以是动词；全轴归约应写成 `reduction_state`；movement 应写成 topology / dataflow；组合算子不应作为 opaque op。

### 4.3 建议新增小节

建议标题：

```markdown
### Alg 层动词准入判据
```

建议正文：

```markdown
Alg 层是否允许某个操作作为“动词”，不按“高阶 / 低阶”划分，而按语义类别划分。高阶 map 可以作为动词；真正不能作为 opaque 动词的是 full-axis reduction、movement topology 和组合算子。

| 想进入 Alg 层的东西 | 类别 | 判据 | Alg 层处理方式 |
|---|---|---|---|
| `matmul` / `silu` / `scale` / `score` / `mask` / RoPE | map | 出第一个结果不需要看完整归约轴，不跨核 | 可以作为 local / tile map 动词 |
| `sum` / `online_softmax` / layernorm / RMSNorm | reduction | 必须看完整归约轴或维护可合并 state | 注册为 `reduction_state`，按名引用，不作为 opaque op |
| `stream` / `ring` / `reduce_tree` / `allgather` | movement / topology | 跨核供数、合并 state 或改变 owner | 由 DDF 表达为 movement / collective / event dataflow |
| attention / FFN / MoE expert block | combination | map + reduction_state + movement 的组合 | 用户组合或模板展开，不作为 DDF opaque op |
| top-k / indexer / sparse selection | data-dependent dispatch | 决定动态地址集合，非单纯 reduction | 属于后续控制流 / dispatch 扩展，不伪装成 reduction_state |

这条准入规则的重点是：`softmax` / `attention` 不能作为 DDF opaque op，不是因为它们“太高级”，而是因为它们会隐藏 `reduction_state`、`finalize` 边界和 movement topology。反过来，`matmul` 虽然也是高阶操作，但只要它在当前 tile 内是 local map，就可以作为 Alg 层动词。
```

### 4.4 不要做的事

不要把这个小节写成“算子分类大全”。  
不要列太多 op。  
不要在主文档复制这一节。

---

## 5. 补丁二：自定义 reduction_state 开放注册 + verifier 守门

### 5.1 放置位置

放在 `reduction_state Declaration` / `reduction_state` schema 附近。

### 5.2 目的

恢复原始稿中的一个关键边界：

> WSE 允许用户定义新的 `reduction_state`，但这不是命令式通信接口。Verifier 只接受恒定 state、纯本地 update/merge/finalize、合法 semantic tier 的声明式归约；跨核 movement 和 topology 仍由 DDF/HW 生成。

### 5.3 建议新增段落

```markdown
Alg 层允许用户注册自定义 `reduction_state`，但它不是命令式通信接口。用户只定义 `state / init / update / merge / finalize / semantic tier`，不直接写 send / recv / wait / NoC 指令。

Verifier 至少需要检查：

- state 大小恒定，不依赖归约轴长度；
- `update / merge / finalize` 是本地 tile 计算，不引用远端 core，不发起 I/O，不分配无界 state；
- `merge` 的 semantic tier 与 DDF 选择的 topology / 到达顺序匹配；
- `finalize` 只在完整 state 完成后执行，不提前进入 partial merge；
- 若声明 associative / commutative，必须由用户或库规则承担数值语义责任。

因此，`reduction_state` 是开放的声明式归约接口，而不是让用户手写跨核通信脚本。跨核 movement、slot/counter/epoch、collective lowering 和 fallback 仍由 DDF / HW 层生成。
```

### 5.4 不要大幅扩写

这个补丁保持 1～2 段 + bullet 即可。

---

# Phase 2：examples 文档补充 case

目标文件：

```text
docs/wse_operator_examples.md
```

## 6. 新增 case 一：movement 为什么必须一等

### 6.1 放置位置

建议放在综合示例区域，位置可选：

```text
Case 3.2 FlashAttention 之后
Case 3.4 Ring movement 之前或之后
```

如果当前编号已存在，请使用下一个合适编号，并同步目录和覆盖表。

建议标题：

```markdown
### Case 3.x：为什么 movement 必须一等：helion / GPU / WSE 对照
```

### 6.2 目的

恢复原始稿中的关键论证：

```text
helion / Triton / SIMT tile DSL 可以表达核内 stream；
GPU split-KV / Flash-Decoding 的跨 block combine 依赖 global memory accum buffer + 独立 combine kernel；
WSE 无 global memory / GM，因此跨核 movement 和 state merge 不能藏在框架外部，必须进入 DDF。
```

### 6.3 建议正文

```markdown
### Case 3.x：为什么 movement 必须一等：helion / GPU / WSE 对照

本例说明为什么 WSE 不能把 movement 藏在 `attention` 参数或后端黑盒中，而必须把 `stream / ring / reduce_tree / allgather` 作为 DDF 层的一等 movement / topology。

#### helion / Triton 类 tile DSL

helion / Triton / SIMT tile DSL 可以很好表达核内 tile loop：

```text
load K/V tile
score = dot(Q, K_tile)
online update m / l / acc
repeat
finalize acc / l
```

这覆盖的是核内容量 streaming：KV tile 在同一 program / CTA / core 内被流式消费，state 是 loop-carried 本地状态。

#### GPU split-KV / Flash-Decoding

当 GPU attention 需要跨 block combine 时，常见做法是：

```text
每个 block 计算一段 partial state / partial output；
partial 写入 global memory accum buffer；
再启动独立 combine kernel 读回并归并。
```

也就是说，跨 block movement / combine 被 global memory 和 kernel boundary 承接。高层 tile DSL 不一定需要显式表达这一步，因为 GM 提供了中间落点。

#### WSE 的差异

WSE 没有核间共享 GM / HBM / global workspace。local DRAM 是每核私有，不能作为所有 core 共享的 partial buffer。跨核数据只能通过：

```text
L1 -> remote L1
NoC collective
write_notify / on_arrive
```

完成。

因此，GPU 中可以藏在 global memory + 第二个 kernel 里的 movement，在 WSE 中必须进入 DDF：

| movement | 含义 | 是否跨核 | 典型用途 |
|---|---|---:|---|
| `stream` | 本核沿容量轴流式吃 tile | 否 | FlashAttention local KV stream |
| `ring` | KV segment 沿 core ring 流动 | 是 | prefill / KV circulation |
| `reduce_tree` | partial state 沿树合并 | 是 | decode KV shard state merge |
| `allgather / broadcast / multicast` | owner-changing movement 或复制视图 | 是 | shard -> repl，Q/KV 分发 |

本例要点：

```text
movement 一等，不是为了让用户手写通信脚本；
而是为了让 DDF 能显式表达“数据从哪里来、按什么 topology 到达、到达后如何触发 update / merge”。
```

对应 IR 规则：

```text
Spec 只给数学目标；
Alg 定义 map / reduction_state；
DDF 显式表达 movement topology；
HW 决定 NoC collective、write_notify fallback 或 pack/unpack。
```
```

### 6.4 不要做的事

不要展开 GPU 具体源码路径。  
不要写成长篇 helion 教程。  
不要重复主文档的完整 local memory 因果链。

---

## 7. 新增 case 二：RMSNorm 装得下但仍不 opaque

### 7.1 放置位置

建议放在基础 case 区域，与 `softmax / attention 不 opaque`、`@attn_online_state`、`cc.reduce` case 邻近。

建议标题：

```markdown
### Case 2.x：RMSNorm：装得下但仍不作为 opaque op
```

### 7.2 目的

恢复原始稿的重要反例：

> 不把 full-axis reduction 做成 opaque op，不只是因为某些轴装不下；即使 RMSNorm 的 hidden 维装得下，也不应该把 reduction_state / finalize 冻结在一个 `wse.rmsnorm` 黑盒里。

### 7.3 建议正文

```markdown
### Case 2.x：RMSNorm：装得下但仍不作为 opaque op

RMSNorm 是一个重要反例：它的 hidden 维通常可以装进本核 L1，因此从容量角度看，不一定需要 streaming 或跨核 movement。但它仍不应该作为 DDF opaque op。

原因不是硬件合法性，而是抽象边界：

```text
RMSNorm = map(square) + reduction_state(sum_sq) + finalize(rsqrt / scale)
```

如果把它固化为 `ddf.rmsnorm` 黑盒，就会隐藏：

- `sum_sq` state；
- `finalize` 中 eps 放置、rsqrt、scale 的融合边界；
- LayerNorm / QK-norm / norm-scale fusion 等变体；
- placement 对是否需要 cross-core merge 的影响。

#### Alg 语义定义

```text
@rms_state:
  state = (count, sum_sq)

update(state, x_tile):
  count += numel(x_tile)
  sum_sq += sum(x_tile * x_tile)

merge(a, b):
  count = count_a + count_b
  sum_sq = sum_sq_a + sum_sq_b

finalize(x, state):
  x * rsqrt(sum_sq / count + eps) * gamma
```

#### placement 影响

当输入为 replicate：

```text
x: repl
```

每个 core 都有完整 hidden vector，可本地完成 update / finalize：

```text
zero movement
zero cross-core merge
```

当 hidden 维被 shard：

```text
x: shard(axis=H)
```

每个 core 只有局部 `sum_sq`，dense finalize 前必须先：

```text
cc.reduce @sum_sq
```

#### 本例要点

```text
reduction_state 与 placement 是正交的；
同一个 reduction_state，在 replicate placement 下可以零 movement；
在 shard placement 下才触发 cross-core merge。

因此，RMSNorm 不作为 opaque op，不是因为它一定装不下，
而是因为 Alg 层需要暴露 reduction_state / finalize / placement 这些可组合边界。
```
```

### 7.4 不要做的事

不要把 RMSNorm 写成复杂算子教程。  
不要引入完整 LayerNorm 公式。  
不要让这个 case 过长。

---

## 8. 新增 DeepSeek V4 realism note

### 8.1 放置位置

放在 `wse_operator_examples.md` 的 DeepSeek 轻量组合映射章节中。

建议标题：

```markdown
### DeepSeek V4 realism note：HC、稀疏 attention 与 indexer
```

### 8.2 目的

恢复原始稿中 DeepSeek V4 的关键现实性提醒，但不恢复完整全层走查。

### 8.3 建议正文

```markdown
### DeepSeek V4 realism note：HC、稀疏 attention 与 indexer

前文 case 使用 FFN / FlashAttention / KV shard / Ring 说明语言机制。真实 DeepSeek V4 映射还需要注意几个现实性差异，避免把它画成朴素 dense attention。

1. **HC / residual stream shape**  
   原始分析中 DeepSeek V4 的残差流不是普通 `[B, S, H]` 一路到底，而存在类似 `[1, 1, 4, 7168]` 的超连接 / 分组形态。画数据路径时应避免把所有激活都画成单一 dense vector。

2. **attention 不是 dense over full S**  
   某些层不是对完整 128K KV 做 dense attention，而是通过压缩、索引或 top-k 机制选择部分 KV 行，例如 top-1152 一类稀疏访问模式。  
   因此，KV shard case 表达的是“KV ownership + state merge”的机制，不等于完整描述 DeepSeek 的所有 sparse selection。

3. **ratio=128 与 ratio=4 层行为不同**  
   ratio=128 层可直接使用压缩缓存；ratio=4 层可能多 indexer / index-head 路径，从压缩块中选择更细粒度 KV。  
   这类 indexer 更接近 data-dependent dispatch，不应伪装成普通 reduction_state。

4. **WSE 256 核下 KV / compressed cache / indexer cache 不宜全复制**  
   这些大状态更自然沿 sequence / compressed-block 维度 shard。由此会触发：
   - Q broadcast / multicast；
   - local state update；
   - cross-core state merge；
   - indexer 相关的后续 dispatch 扩展。

本 note 不展开完整 DeepSeek 全层走查，只提醒：真实模型映射不是朴素 dense attention，而是 sparse KV ownership、state merge 与 indexer / dispatch 扩展的组合。
```

### 8.4 不要做的事

不要恢复原始稿完整 DeepSeek 全层逐算子大走查。  
不要把 indexer 当作 reduction_state。  
不要强行把 DeepSeek 的 sparse selection 画进当前一期核心机制。

---

# Phase 3：appendix 补充横向对照与 roadmap

目标文件：

```text
docs/wse_appendix_and_open_issues.md
```

## 9. 补充 Voxel：远端 DRAM 可达 vs WSE 私有 DRAM

### 9.1 放置位置

放在：

```text
## 2. 架构与编程模型对照
### 2.6 Voxel
```

或对应 Voxel 小节末尾。

### 9.2 目的

恢复原始稿中的判断：

```text
同样是 per-core DRAM + NoC 这类架构，只因远端 DRAM 是否可达，会分叉出不同的软件哲学：
Voxel 押 mapping；
WSE 押 reduction algebra / movement / state merge。
```

### 9.3 建议新增段落

```markdown
从 WSE 视角看，Voxel 最值得保留的启发是：同样接近 per-core DRAM + NoC 的硬件设想，只因“远端 DRAM 是否可由 NoC 访问”这一点不同，软件栈重心会明显分叉。

- Voxel 模型中，远端 DRAM / NUMA 式访问可被模拟和调度，因此 tensor-to-bank、tile-to-core、core-group、row-buffer、NoC 争用等 mapping 变量成为一阶杠杆；
- 本文 WSE 假设中，local DRAM 是每核私有，不作为跨核共享 workspace。跨核数据交换只能通过 L1 / NoC collective / write_notify 完成，因此主要杠杆转向 placement、movement、reduction_state 和 DDF/HW 可映射性。

可以概括为：

```text
Voxel 更像是在问：同一张图如何映射到 per-core DRAM / bank / NoC 上最优？
WSE 更像是在问：无共享 DRAM 兜底时，算子语言如何显式表达 owner、movement 和可合并 state？
```
```

### 9.4 不要做的事

不要把 Voxel 写成已量产芯片。  
不要写成长篇 Voxel 论文总结。

---

## 10. 补强 Prefill：屋脊线翻面

### 10.1 放置位置

放在：

```text
## 3. Roadmap
```

中的 prefill 小节，或新增：

```markdown
### 3.x Prefill：屋脊线翻面
```

### 10.2 目的

恢复原始稿中的重要判断：

```text
decode bound 在 S0 local DRAM stream；
prefill 中权重被多 token 复用，S0 被摊薄；
瓶颈转向 S1 compute + S2 fabric / NoC；
这使 WSE 在 prefill 上部分接近 Groq / Cerebras 的“治 fabric”命题，但又不同于它们。
```

### 10.3 建议正文

```markdown
### Prefill：屋脊线翻面

当前主文档主要钉住 decode：单 token GEMV 中，每个权重字节复用度低，`local DRAM -> L1` 的 S0 权重流通常是主瓶颈。

Prefill regime 不同。batch / sequence 变大后，同一权重 tile 会被多个 token 复用：

```text
reuse ↑
effective S0 cost per token ↓
```

此时 roofline 会从 decode 的：

```text
S0 local DRAM stream bound
```

逐步翻向：

```text
S1 compute + S2 NoC / fabric bound
```

这意味着 prefill 会更接近 Groq / Cerebras 所面对的“治片上 fabric / dataflow / placement”问题。但 WSE 与它们仍有三点差异：

1. **local DRAM 仍是容量泄压阀**  
   WSE 不像纯 SRAM 机器那样完全被 SRAM 容量硬墙约束。

2. **fabric 是动态 NoC，不是全局静态 schedule**  
   WSE 更适合 event-driven pipeline、collective lowerability 和 cost model，而不是完全照搬 Groq 式 cycle-exact。

3. **regime-dependent**  
   同一模型回到 decode 后，瓶颈会重新弹回 S0；因此 WSE 编译栈需要同时支持 decode 的 S0-bound 和 prefill 的 S1/S2-bound。
```

### 10.4 不要做的事

不要把 prefill 展开成完整 attention 算法设计。  
不要把 roadmap 写成第二个 examples 文档。

---

## 11. Open Issues 补少量性能设计项

### 11.1 放置位置

放在 appendix 的 Open Issues 末尾。

### 11.2 建议新增 bullet

```markdown
- Decode cost model 还需要纳入实际 local DRAM bank、row-buffer、tensor-to-bank mapping 和 quant metadata layout 的影响；总带宽不是唯一变量。
- 量化与 packed layout 应进入 memory space / layout type，而不是仅作为数值 dtype；scale / zero-point / fp8 元数据是否同页、同 bank 或单独流，需要后续实测。
- mesh-aware reduce tree、ring order、core grouping 与 prefetch depth 需要结合 NoC 拓扑和 DRAM bank 行为共同调优。
- 对 MoE top-k、indexer 和 sparse KV selection，应将其视为 data-dependent dispatch / selection 扩展，而不是伪装成普通 reduction_state。
```

### 11.3 不要展开

这些只作为 open issues，不展开成正文。

---

# Phase 4：README 可选同步

目标文件：

```text
docs/README.md
```

## 12. 可选修改

如果 README 有文档导航，可将 examples / appendix 描述稍微改得更准确：

```markdown
- `wse_operator_examples.md`：示例手册，除核心 IR case 外，还保留 helion/GPU 对照、RMSNorm 反例和 DeepSeek realism note 等用于防止误读的案例。
- `wse_appendix_and_open_issues.md`：附录与开放问题，保留架构/编程模型对照、Voxel / prefill 等设计空间，以及尚未进入一期语言核心的风险项。
```

如果 README 已经足够清晰，可以不改。

---

# Phase 5：一致性检查

## 13. grep 检查

执行：

```bash
grep -R "helion" docs/ || true
grep -R "Triton" docs/ || true
grep -R "RMSNorm" docs/ || true
grep -R "DeepSeek V4 realism" docs/ || true
grep -R "Voxel" docs/wse_appendix_and_open_issues.md || true
grep -R "屋脊线翻面" docs/wse_appendix_and_open_issues.md || true
grep -R "动词准入" docs/wse_ir_and_hardware_mapping.md || true
grep -R "开放注册" docs/wse_ir_and_hardware_mapping.md || true
```

这些关键词应能搜到新增内容。

## 14. 禁用术语检查

执行：

```bash
grep -R "合同" docs/ || true
grep -R "L1 语义" docs/ || true
grep -R "online_softmax" docs/ || true
grep -R "ddf.softmax" docs/ || true
grep -R "ddf.attention" docs/ || true
```

期望：

- 不重新引入“合同”作为核心术语；
- 不使用 L1 指代语义层；
- 不把 `online_softmax` 作为 opaque op；
- 不出现 `ddf.softmax` / `ddf.attention` opaque op。

## 15. 文档边界检查

人工检查：

1. 主文档是否基本未变；
2. IR 文档是否只新增短判据和短 verifier 边界；
3. examples 是否承担了反例和 casebook；
4. appendix 是否承担了横向对照和 roadmap；
5. 是否没有搬回大段原始 Python 代码；
6. 是否没有把 DeepSeek 大走查完整恢复；
7. 是否没有让前两个文档重新变臃肿。

---

## 16. 不要做的事

Codex 执行本计划时不要：

1. 不要大改 `wse_operator_language_requirements.md`；
2. 不要把 `wse_ir_and_hardware_mapping.md` 扩写成旧稿；
3. 不要恢复原始稿的大段 Python / numpy DSL；
4. 不要恢复完整 ddf 指令全集；
5. 不要恢复完整 DeepSeek 全层走查；
6. 不要把 `examples` 写成算法教程；
7. 不要把 `appendix` 写成第二个主文档；
8. 不要把 indexer / top-k / sparse selection 写成普通 reduction_state；
9. 不要把 RMSNorm 写成 opaque DDF op；
10. 不要让 movement 又藏回 attention / flash_attention 黑盒；
11. 不要重新引入“合同”术语；
12. 不要使用 `L1` 指代语义层。

---

## 17. 验收标准

完成后应满足：

1. 前两个文档仍然精简，没有显著膨胀；
2. IR 文档新增 Alg 动词准入判据；
3. IR 文档新增自定义 `reduction_state` 开放注册 + verifier 守门说明；
4. examples 新增或补强 movement 一等性的 helion/GPU/WSE 对照；
5. examples 新增 RMSNorm 反例，说明“装得下也不 opaque”；
6. examples DeepSeek 章节新增 realism note，提醒 HC / sparse attention / indexer；
7. appendix Voxel 小节补充“Voxel 押 mapping / WSE 押 reduction algebra”；
8. appendix Roadmap 补充 prefill 屋脊线翻面；
9. appendix Open Issues 增加少量性能设计项；
10. 没有恢复不必要的大段旧稿代码；
11. 没有破坏四文档分工；
12. 全文仍保持 Spec / Alg / DDF / HW 分层口径。

---

## 18. Codex 输出要求

修改完成后，请 Codex 输出：

```text
1. 修改了哪些文件；
2. 前两个文档是否保持精简；
3. IR 文档新增了哪些短补丁；
4. examples 新增了哪些 case / note；
5. appendix 新增了哪些对照 / roadmap / open issue；
6. 哪些原始稿信息被明确选择不恢复；
7. grep 检查结果；
8. 是否还有需要人工判断的内容；
9. 提供 diff。
```

---

## 19. 给 Codex 的简短启动指令

可以直接对 Codex 说：

```text
请根据 `wse_docs_information_preservation_plan.md` 做一轮信息保真补充。

原则：
1. 尽量不丢失原始稿中有价值的技术判断；
2. 不破坏前两个文档的精简性；
3. 主文档基本不动；
4. IR 文档只补短段；
5. 主要把反例、对照和 roadmap 放到 examples / appendix。

需要补充：
- IR 文档：Alg 层动词准入判据；自定义 reduction_state 开放注册 + verifier 守门。
- examples：movement 必须一等的 helion/GPU/WSE 对照；RMSNorm 装得下但仍不 opaque；DeepSeek V4 realism note。
- appendix：Voxel 押 mapping / WSE 押 reduction algebra；Prefill 屋脊线翻面；少量 Open Issues。

不要恢复大段 Python 代码、完整 ddf 指令全集或完整 DeepSeek 全层走查。完成后输出修改说明、grep 检查结果和 diff。
```
