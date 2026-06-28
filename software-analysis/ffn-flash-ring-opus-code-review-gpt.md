# `wse.attend` 抽象过高，建议拆成可组合的 attention pipeline

## 结论

我同意这个担心：当前示例里的

```python
return wse.attend(q, k, v, reduce="online_softmax", over="Skv",
                  schedule="stream", causal=causal, kv_tile=kv_tile).data
```

把 attention 最关键的几件事都吞进了一个动词里：

- score 怎么算：`QK^T`、缩放、RoPE/ALiBi/bias、MLA 解压、GQA/MQA 映射。
- mask/selection 怎么做：causal、window、block sparse、sink、indexer top-k、prefix/paged KV。
- online state 怎么更新：running max、lse、acc、sink 分母、dropout 或其他 normalize 变体。
- 数据怎么动：单核 KV stream、decode 的 shard-KV merge tree、prefill 的 ring/striped ring、all-to-all/head parallel。
- reduction 发生在哪条轴：容量 streaming 轴、分布式 sequence 轴、head 轴、block selection 轴。

这会制造一个误导：读者会以为 attention 是 WSE DSL 的一等大算子，而不是本文反复强调的 `map + reduction_state + placement + ddf movement` 的组合。更严重的是，后续一旦讨论 sparse attention、MLA、attention sink、paged KV、blockwise top-k、linear attention、retention、hybrid attention，`wse.attend(...)` 的参数会不可避免地膨胀成一个“万能高阶黑盒”，最后反而把模型想表达的本质藏起来。

## 建议方向

保留 `online_softmax` 作为一等 `reduction_state`，保留 `ddf.stream` / `ddf.ring` / `cc.reduce` 作为一等数据运动拓扑，但不要把 `attend` 作为核心 DSL primitive。`attend` 最多只能是教学用 macro/sugar，并且必须在文档中明确展示它如何 desugar。

也就是说，一层 DSL 应该表达成：

```python
def flash_attention(Q, K, V, kv_tile, causal=False):
    q = wse.tensor(Q, wse.replicate())
    k = wse.tensor(K, wse.shard("S"), storage="ldram")
    v = wse.tensor(V, wse.shard("S"), storage="ldram")

    st = wse.reduce_init("online_softmax", rows=q.axis("M"), value_dim=v.axis("D"))

    for kt, vt, meta in wse.stream(k, v, axis="S", tile=kv_tile):
        logits = wse.score.dot(q, kt, scale="rsqrt_d")
        logits = wse.mask.apply(logits, causal=causal, q_axis="M", k_axis=meta.axis("S"))
        st = wse.reduce_update("online_softmax", st, logits=logits, values=vt)

    return wse.reduce_finalize("online_softmax", st).data
```

对应 ring/prefill 也不应换成 `schedule="ring"` 塞回 `attend`，而应显式换外层 movement：

```python
def ring_attention(Q, K, V, P, causal=False, layout="striped"):
    q = wse.tensor(Q, wse.shard("S"))
    k = wse.tensor(K, wse.shard("S"), storage="ldram")
    v = wse.tensor(V, wse.shard("S"), storage="ldram")

    st = wse.reduce_init("online_softmax", rows=q.local_axis("S"), value_dim=v.axis("D"))

    for kt, vt, meta in wse.ring(k, v, axis="S", rounds=P, slots=2, layout=layout):
        logits = wse.score.dot(q.local(), kt, scale="rsqrt_d")
        logits = wse.mask.apply(logits, causal=causal, q_axis=q.local_axis("S"), k_axis=meta.global_axis("S"))
        st = wse.reduce_update("online_softmax", st, logits=logits, values=vt)

    return wse.reduce_finalize("online_softmax", st).data
```

这样 Flash 和 Ring 的关系反而更清楚：两者共享同一个 score/update/finalize 内核，差异只在外层 `wse.stream(...)` 与 `wse.ring(...)` 的数据供应方式。

## 更合适的抽象切分

我建议把 attention 拆成四个独立可替换部件：

1. `score_fn`

   例如 dot product、MLA latent 展开、ALiBi/bias 融合、RoPE 后打分、block-sparse score、kernelized score。它是 map，不是 reduction。

2. `mask_or_select`

   例如 causal/window/block mask、sink token、paged KV 地址映射、indexer top-k 后的 gather。这里要特别区分：mask 是逐元素 map；top-k/indexer 是数据依赖 dispatch，不应该伪装成 `online_softmax` reduction。

3. `reduction_state`

   例如 `online_softmax`、`sum`、`max_lse`、可能的 linear attention state。它只负责 `init/update/merge/finalize`，不负责 KV 从哪来，也不负责 score 怎么算。

4. `movement/topology`

   例如 `stream`、`ring`、`tree_merge`、`allgather`、`all_to_all`、`broadcast_query`。这是 WSE 编程模型里最应该显式暴露的部分，因为 S0/S1/S2 roofline 正是靠它解释。

这个切分和原文的核心 thesis 更一致：attention 不是例外；它只是“score map + online reduction_state + 某种数据运动拓扑”。

## 文档层面的具体修改建议

建议把 `ffn-flash-ring-opus-code.md` 里的第一层 `wse.attend` 改成“显式展开版”，并把现在的 `wse.attend` 放到附录或脚注，作为如下 macro：

```python
def attend(q, k, v, *, reduce, over, schedule, **opts):
    if schedule == "stream":
        return lower_to_stream_score_reduce(q, k, v, reduce=reduce, over=over, **opts)
    if schedule == "ring":
        return lower_to_ring_score_reduce(q, k, v, reduce=reduce, over=over, **opts)
    raise ValueError(schedule)
```

但正文不要以它作为主表达。正文应该让读者看到：

- Flash 是 `for KV tile in stream: reduce.update(online_softmax, score(q, kv))`。
- Ring 是 `for KV segment in ring: reduce.update(online_softmax, score(q_local, kv_segment))`。
- Decode shard-KV merge tree 是多个 per-core stream attention state 的 `reduce.merge(online_softmax)`。
- Sparse/MLA 只是在 `score_fn` 和 `mask_or_select` 上替换，不需要发明新的 `attend` 参数宇宙。

## 对现有论证的修正

原文说“与 Flash 全部 DSL 差异 = 一个注解对：Q `replicate()→shard("S")` + schedule `stream→ring`”。这个表述可以保留，但最好改成：

> 两者的 `score_fn` 与 `online_softmax` state 完全相同；差异只在 placement 与 movement topology：Flash 由 `stream(axis=Skv)` 供 KV，Ring 由 `ring(axis=core, rounds=P)` 供 KV。

这样不会让 `schedule` 看起来像一个神秘开关，而是明确它只是拓扑选择。拓扑选择应该下降到 `ddf`/movement 层，而不是藏在 attention 算子参数里。

## 最小迁移方案

短期可以做三步：

1. 在第一层 DSL 中新增 `wse.stream(...)`、`wse.ring(...)`、`wse.score.dot(...)`、`wse.reduce_{init,update,finalize}(...)` 的示例接口。
2. 把 `flash_attention` 和 `ring_attention` 改写成展开版，正文优先展示展开版。
3. 保留 `wse.attend` 作为 “convenience wrapper”，但标注为非核心原语，并附上 desugar 代码。

这样改完以后，后续 attention 变体会自然落在组合点上，而不是逼迫 `wse.attend` 继续长参数。这个方向也更符合 WSE 文档最有价值的观点：编程模型的一等对象应该是 placement、movement、reduction_state 和 verifier 可检查的数据流，而不是一个看似方便、实际遮蔽关键路径的大型 attention API。
