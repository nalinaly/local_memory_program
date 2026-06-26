# Cerebras KV cache 问题展开

来源：`Cerebras - Faster Tokens Please.pdf`，重点参考文中关于 SRAM machines、WSE-3/CS-3 架构、Pipeline Parallelism is Forced、Trainium / CS-3 Disaggregated PD Setup 等章节。

## 1. 先把问题说清楚

文章讨论 Cerebras 时，KV cache 是理解其优势和短板的核心。Cerebras WSE-3 的强项是片上 SRAM 带宽极高，文章给出的 WSE-3 规格是 44GB SRAM 和约 21PB/s SRAM 带宽。对 decode 阶段来说，这很诱人，因为 decode 每生成一个 token 都要反复读取历史 KV cache，典型瓶颈就是内存带宽和延迟。

但同一件事也构成了限制：WSE-3 的 SRAM 虽然快，但容量只有 44GB，而且这 44GB 不是专门留给 KV cache 的。它还要放模型权重、中间状态、运行时需要的数据结构。长上下文、大模型、高并发一叠加，KV cache 很容易成为容量约束。

所以 Cerebras 的问题不是“能不能很快读 KV cache”，而是：

- KV cache 能不能放进 WSE 的片上 SRAM；
- 如果放不进，能不能以足够低的代价搬进搬出；
- 如果要用多片 WSE 分摊，跨 wafer 的通信和流水线开销会不会吃掉 fast token 优势；
- 在 AWS 的 prefill/decode 分离方案里，Trainium 能不能真正替 WSE 消掉 KV cache 压力。

文章的答案很谨慎：AWS 方案能缓解 prefill 侧压力，但没有从根上消除 decode 侧 KV cache 容量和 I/O 问题。

## 2. KV cache 在推理里的生命周期

以 decoder-only Transformer 为例，一次请求大致分成两个阶段。

**Prefill 阶段**：模型读入整段 prompt，一次性计算 prompt 里每个 token 在每一层的 key/value，并生成 KV cache。长上下文场景下，prefill 计算量大，激活和注意力计算也重，更偏 compute-bound。

**Decode 阶段**：模型每次生成一个新 token。每生成一步，都要读取此前所有 token 对应的 KV cache，做 attention，然后把新 token 的 K/V 追加到 cache。这个阶段每步新增计算不大，但要反复读历史上下文，因此更偏 memory bandwidth 和 latency-bound。

KV cache 大小大致随这些因素线性增长：

- 上下文长度越长，KV cache 越大；
- 并发请求越多，KV cache 越大；
- 层数越多，KV cache 越大；
- KV head 数、head dimension、精度越高，KV cache 越大；
- pipeline 里同时挂着的 microbatch 越多，活跃 KV cache 越多。

这也是文章为什么强调：更多内存容量能支持更大模型、更多并发和更长上下文。GPU/TPU/Trainium 的 HBM 容量路线，天然更适合把“容量”堆上去；Cerebras 的 SRAM 路线，则是用容量换带宽和低延迟。

## 3. Cerebras 为什么会被 KV cache 卡住

文章给出 WSE-3 的几个关键数字：

- WSE-3 有 44GB SRAM；
- 片上 SRAM 带宽约 21PB/s；
- CS-3 片外 I/O 是 12 x 100GbE，约 150GB/s；
- 这 150GB/s 是整片 wafer 对外的带宽。

这形成了一个非常极端的结构：片内快得离谱，片外相对很窄。也就是说，只要权重和 KV cache 都在 SRAM 上，decode 可以非常快；一旦需要频繁访问片外内存，性能轮廓就完全变了。

文章说 WSE-3 的 SRAM 用来存模型权重和 KV cache。问题是，大模型权重本身就会吃掉很多 SRAM，KV cache 只能挤在剩余空间里。上下文再变长，或者并发再提高，就会出现几类压力：

1. 单片 WSE 放不下完整模型权重；
2. 即使模型权重勉强放下，也放不下足够长上下文的 KV cache；
3. 即使单个请求能放下，多并发时每个 in-flight microbatch 都带自己的 KV cache；
4. 如果把 KV cache offload 到片外，每轮搬运都会遇到 150GB/s I/O 窄口。

这就是 Cerebras 的核心张力：它最擅长的是“小 batch、低延迟、高速 decode”；但真实 agentic workload 往往是长上下文、高 cache 压力、多轮工具调用。这类负载正好会把 SRAM 容量和片外 I/O 两个短板都顶出来。

## 4. 文章里的 “pipeline parallelism is forced”

当模型和 KV cache 放不进单片 WSE 时，文章认为 Cerebras 主要只能走 pipeline parallelism，而不是常见 GPU 集群里的高带宽 tensor parallel / all-reduce 路线。

原因是 WSE 的片外 I/O 太窄。文章明确说，任何需要每层高带宽 collective 的 sharding 策略基本不可行，因为大 tensor 不能靠 150GB/s 的外部带宽频繁进出 wafer。

所以更现实的办法是：

- 按 layer 把模型切到多片 WSE；
- 每片 WSE 负责一段连续层；
- 权重尽量常驻在各自 WSE 的 SRAM；
- 对应层的 KV cache 也尽量留在该 WSE；
- wafer 之间只传 activation，因为 activation 相比权重和 KV cache 小得多。

文章举例说 Llama 3 70B 可以被 sharded 到 4 片 WSE-3 上，片间主要传 activation，从而落在可用 I/O 范围内。

但 pipeline parallelism 会带来几个新问题：

- **Pipeline bubble**：N 个 pipeline stage 至少需要 N 个 in-flight microbatch 才能填满流水线。
- **KV cache 随 microbatch 增加**：每个 in-flight microbatch 都有自己的 KV cache，进一步占用 SRAM。
- **跨 wafer latency 累加**：模型越大，切的 WSE 越多，每个 decode step 经过的 wafer stage 越多，activation transfer 的固定延迟越明显。
- **背离 wafer 初衷**：Cerebras 的理想优势是小 batch 极快 token；但为了填 pipeline 和隐藏延迟，系统可能被迫提高并发，牺牲交互延迟或调度简单性。

这也是文章比较尖锐的一点：生产中如果为了大模型不得不把 wafer 当 pipeline stage 使用，就在某种程度上违背了 WSE “极快小 batch decode” 的原始精神。

## 5. KVSS offload 能做什么

文章提到每台 CS server 还有一个 KVSS 节点：双路 AMD CPU，加 6TB DDR5 RDIMM，用于 KVCache offload。

这说明 Cerebras 确实为 KV cache 放不下 SRAM 的情况准备了外部容量池。这个设计的含义是：

- SRAM 承担最热、最需要低延迟访问的部分；
- CPU DDR 提供大容量，用于 offload 或 staging；
- 系统可以在容量不够时把一部分 KV cache 放到片外。

但这里的代价很明显。WSE 片上 SRAM 是 PB/s 级，片外 I/O 约 150GB/s；数量级差距太大。只要 decode 的关键路径依赖频繁从 KVSS 取 KV，就会影响：

- TTFT，因为 prefill 后的 KV 需要搬迁或整理；
- TPOT，因为每个生成步可能受外部 cache 调度影响；
- 利用率，因为系统需要隐藏 KV cache 搬运延迟；
- 成本效率，因为多出来的 CPU、DDR、网络、调度都不是免费的。

所以 KVSS 更像是容量补丁，不是性能等价的 SRAM 扩展。它能让系统“跑得起来”或支持更长上下文，但不保证还能保持 Cerebras 最值钱的极高 tokens/sec/user。

## 6. KV cache 压缩为什么重要

文章多次提到 DeepSeek 这类模型的 KV cache 压缩技术可以缓解 Cerebras 的问题，尤其是 MLA 等机制显著降低 KV cache footprint。

这对 Cerebras 很关键，因为压缩 KV cache 等于同时缓解两件事：

- SRAM 容量压力下降；
- 片外搬运数据量下降。

如果一个 1T+ 参数模型通过架构设计把 KV cache 做得很小，那么它在 Cerebras 上的可行性会明显提高。文章也因此保留了一个乐观判断：在现代 KV cache 压缩技术和足够并发配合下，Cerebras 也可能对某些 1T+ 模型有吸引力。

但压缩不是万能的：

- 它依赖模型架构，不是现成模型都能无痛套用；
- 压缩过强可能影响长上下文质量；
- 它降低 cache 体积，但不改变 WSE 片外 I/O 的结构性窄口；
- 对 1M context、超高并发、多 agent 会话来说，线性增长压力仍然存在。

换句话说，KV cache 压缩能把 Cerebras 从“不经济”推向“可能经济”，但不能把 SRAM 容量问题变没。

## 7. DeepSeek 这类 MoE 动态选 expert 的影响

文章没有单独展开 MoE expert routing，但它给出的 WSE SRAM 容量、片外 I/O、pipeline parallelism 约束，可以推出一个很重要的结论：DeepSeek 这类 MoE 模型对 Cerebras 是“有利有弊”，而且利和弊不在同一个地方。

有利的一面是，MoE 每个 token 只激活少数 expert，active compute 比 dense 1T+ 模型低得多；再加上 DeepSeek 系列使用 MLA 等技术显著压缩 KV cache，这会降低长上下文 decode 的 KV footprint。对 Cerebras 来说，KV cache 变小非常关键，因为它直接缓解 44GB SRAM 和片外 I/O 的压力。

不利的一面是，MoE 的 total parameters 很大。即使每个 token 只用少数 expert，系统仍然需要把大量 expert 权重放在某个可访问的位置。Cerebras 的理想状态是权重和 KV cache 都常驻 WSE SRAM，但 44GB SRAM 很难容纳大 MoE 的所有 expert。把 expert 放在片外，再在 decode 时动态拉取，基本会撞上 150GB/s 片外 I/O 窄口，延迟也会变差。

MoE 动态 routing 还会带来一个比 KV cache 更麻烦的系统问题：token 在每个 MoE layer 会被 router 分配到不同 expert。如果 expert 分散在多片 WSE 上，系统就可能需要在 MoE layer 做跨 wafer token/activation dispatch。这和文章批评的高带宽 collective 很像，会破坏 Cerebras 只在片间传小 activation、尽量不搬大 tensor 的理想部署方式。

因此，Cerebras 面对 MoE 动态选 expert，大概率不能采用“任意 token 动态访问任意远端 expert”的通用做法，而需要做硬件感知的模型和调度约束：

- **expert 常驻分片**：把 expert 固定放在某些 WSE 上，尽量让每个 pipeline stage 内的 expert 本地可访问。
- **限制远端 expert routing**：训练或推理调度上偏向本地 expert，减少跨 wafer expert dispatch。
- **复制热门 expert**：对高频 expert 做多副本，降低负载倾斜和远端访问。
- **按 routing pattern 做 batching**：把相似 expert 路由的 token 聚在一起，减少碎片化和跨片通信。
- **依赖 KV/权重量化和 MLA**：让 KV cache 和 expert 权重 footprint 尽可能小。
- **必要时请求路由**：把适合 Cerebras 的 MoE 小工作集、高速 decode 请求放到 WSE，把超长上下文或 expert 工作集过大的请求交给 HBM/Trainium/GPU 后端。

这里要区分两个概念：MoE 动态选 expert 本身通常不会按 expert 倍增 KV cache，因为 KV cache 主要来自 attention 层的 K/V；MoE 更主要增加的是 expert 权重容量和动态 dispatch 压力。DeepSeek 的 MLA 对 Cerebras 是正向因素，能压缩 KV cache；DeepSeek 的大 MoE expert 池则是负向因素，会放大权重常驻和跨 WSE routing 的难题。

所以补充结论是：Cerebras 可以受益于 DeepSeek 类 MoE 的低 active compute 和 KV 压缩，但不适合无约束的动态 expert all-to-all。它要跑好这类模型，核心不是简单支持 MoE 算子，而是把 expert placement、router 策略、pipeline stage、KV cache 压缩和请求调度一起 co-design。否则 MoE 的动态性会把 WSE 的片外 I/O 短板暴露得比 dense 模型更明显。

## 8. AWS Trainium + CS-3 PD 分离方案到底解决了什么

AWS 的方案是 prefill/decode disaggregation：

- Trainium 做 prefill；
- Cerebras WSE 做 decode；
- Trainium 生成 KV cache 后，把 KV cache 转移给 WSE；
- WSE 继续负责后续 token 的 decode。

这个分工本身很合理。文章也解释了原因：

- prefill 更偏 compute-bound；
- decode 更偏 memory bandwidth 和 latency-bound；
- Trainium/HBM 系统适合承接长 prompt 的 prefill；
- Cerebras/SRAM 系统适合高带宽低延迟 decode。

因此，AWS 方案解决的是：不要让 Cerebras 独自承担长 prompt prefill 的计算压力，也不要把 WSE 浪费在它不最擅长的阶段。它把 WSE 放到最适合它的位置：decode engine。

但问题在于，decode 不是只需要模型权重，还需要 prefill 生成的历史 KV cache。Trainium 生成 KV cache 后，WSE 要接手 decode，就必须能访问这些 KV。

文章对此的核心质疑是：无论怎么 disaggregate，所有 KV cache 还是要经过同样的交换机和网络接口，从 Trainium 到 WSE。PD 分离没有改变 WSE 的片外 I/O 约束。

## 9. AWS 方案没有解决的 decode KV cache 问题

AWS 方案至少留下四个问题。

**第一，KV cache 仍要进入 WSE 的 decode 工作集。**

Trainium 可以生成 KV cache，但 decode 每一步都要读历史 KV。除非 WSE 只读一小部分或者采用特殊注意力机制，否则活跃 KV 仍然必须在 WSE 可快速访问的位置。最理想当然是 SRAM；如果放不进 SRAM，就必须 offload 或分片。

**第二，KV transfer 本身是瓶颈。**

文章提到 AWS 方案中 Trainium 生成 KV cache 后需要转移到 WSE，并且每个 switch hop 约有 5 微秒延迟。更重要的是，所有 KV cache 都要经过 WSE 的网络接口。对小 cache 这可能可接受；对长上下文大 batch，就会变成显著成本。

**第三，PD 分离没有增加 WSE SRAM。**

Trainium 帮你做 prefill，不等于 WSE 的 44GB SRAM 变大。长上下文 decode 期间，KV cache 仍要占用 WSE 侧容量，或者被切到更多 WSE / 外部 KV store。

**第四，decode 阶段的并发越高，cache 压力越大。**

为了让 pipeline 满载，系统可能需要更多 in-flight microbatch；每个 microbatch 都携带 KV cache。这会让“提高吞吐”的方法反过来推高 SRAM 压力。

所以 AWS 方案不是“KV cache 容量魔法”。它更像是把整个推理流程拆成两个专用工位：Trainium 负责把长上下文吃进去，Cerebras 负责尽可能快地吐 token。但中间的 KV cache 交接，是这套系统能否规模化的核心考题。

## 10. 如果 decode KV cache 仍放不下，AWS/Cerebras 可能怎么处理

基于文章逻辑，可以把可能路线分成几类。

**路线一：只服务适配 Cerebras 的模型和上下文。**

例如较小模型、蒸馏模型、较短上下文、高价值 fast mode 请求。文章提到 OpenAI 的 GPT-5.3-Codex-Spark 是 120B 级别蒸馏模型，跑在 Cerebras 上很快。这类模型更容易把权重和 KV cache 控制在合理范围内。

**路线二：依赖 KV cache 压缩。**

通过 MLA、GQA/MQA、低比特 KV、稀疏注意力、滑动窗口或其他架构设计，把 KV footprint 压下来。这是最符合 Cerebras 硬件特点的方向，因为它同时减少 SRAM 占用和 I/O 搬运。

**路线三：多片 WSE 按层切分。**

让每片 WSE 只保存自己负责层的权重和 KV cache，片间传 activation。这是文章认为最现实的多 wafer 扩展方式。但它带来 pipeline bubble、跨 wafer 固定延迟和更多并发需求。

**路线四：KVSS / 外部内存 offload。**

把不那么热的 KV cache 放到 CPU DDR 或其他外部容量池。它能缓解容量，但不能无损替代 SRAM。只要 decode 热路径频繁访问外部 KV，tokens/sec/user 就会下降。

**路线五：请求路由。**

AWS/Bedrock 可以把不同请求路由到不同后端。短上下文、高交互、高溢价请求给 Cerebras；长上下文、超大模型、吞吐优先请求给 Trainium/GPU/HBM 集群。这是商业上很现实的做法。

**路线六：未来硬件补 I/O 或补容量。**

文章提到 Cerebras 探索 wafer-on-wafer 的 DRAM/SRAM 扩展，以及 photonic I/O wafer。前者补容量，后者补片外带宽。但这属于长期路线，技术风险很高，包括热、机械应力、良率、bonding、光耦合等问题。

## 11. 一个简化判断框架

判断某个模型/请求适不适合 AWS Trainium + Cerebras，可以看四个问题：

1. Prefill 是否足够重，值得交给 Trainium？
2. Decode 阶段的 KV cache 是否能放进 WSE SRAM，或通过压缩/分片后放进去？
3. Trainium 到 WSE 的 KV transfer 是否足够少，能被 TTFT 或调度隐藏？
4. 用户是否愿意为 Cerebras 带来的高速 decode 支付溢价？

如果四个答案都是“是”，AWS 方案就很漂亮：Trainium 做重 prefill，Cerebras 提供 fast tokens。

如果第二或第三个答案是“否”，问题就会暴露：Cerebras decode 的速度优势会被 KV cache 容量和 I/O 搬运抵消。

## 12. 我的综合理解

文章对 AWS 方案的态度可以概括为：架构方向对，但规模化还需要证明。

PD 分离本身是合理的，因为它把 prefill 和 decode 分给更适合的硬件。但对 Cerebras 来说，decode 阶段真正值钱的是“KV cache 在 SRAM 上高速可读”。如果长上下文导致 KV cache 不能常驻 SRAM，那么系统必须在压缩、多 WSE、offload、路由之间做取舍。

AWS 的方案缓解了 prefill 计算压力，却没有改变 WSE 的两条硬约束：

- 单片 WSE SRAM 只有 44GB；
- 整片 wafer 对外 I/O 约 150GB/s。

因此，AWS 方案能否成功，关键不只是 Trainium 和 Cerebras 能不能连起来，而是能不能把真实 Bedrock/Claude 类流量的 KV cache 控制在 WSE 可承受的工作集里。真正的胜负手可能不是硬件连接图，而是模型架构、KV 压缩、请求路由、cache 调度和商业定价共同作用后的系统经济性。

最简洁地说：AWS 方案把 Cerebras 放在了最擅长的 decode 位置，但 decode 的 KV cache 仍是它必须正面处理的约束。它不是被 PD 分离消失了，只是被重新安排到了系统边界上。
