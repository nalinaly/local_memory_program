# WSE 文档发布级清理与技术修正执行计划

## 0. 本计划目的

本计划用于指导 Codex 对当前 `software-analysis/docs` 目录中的 WSE 文档做下一轮小修。

本轮不是推倒重构，不改变当前已经形成的“四文档 + README”结构，而是做：

1. 发布级清理；
2. 内部链接修正；
3. 过程性文字清除；
4. 少量技术边界修正；
5. 术语统一；
6. 个别示例表述校准。

当前文档整体方向是正确的，已经基本达成：

```text
README.md
wse_operator_language_requirements.md
wse_ir_and_hardware_mapping.md
wse_operator_examples.md
wse_appendix_and_open_issues.md
```

本轮目标是把这些文档从“重构过程稿”推进到“可发布的设计说明稿”。

---

## 1. 总体执行原则

### 1.1 不要改动文档总体结构

保持当前结构：

```text
docs/
  README.md
  wse_operator_language_requirements.md
  wse_ir_and_hardware_mapping.md
  wse_operator_examples.md
  wse_appendix_and_open_issues.md
```

不要重新拆分成 8 个文件。
不要合并成 1 个超长文件。
不要重写主文档主线。

### 1.2 本轮只做小修

本轮重点是：

- 链接修正；
- 删除过程性章节；
- 修正 `partial` / `allgather` 的技术边界；
- 统一 reduction 语义档位；
- 补充 `hw.noc.reduce` 与 programmable merge 的边界；
- 微调 FFN split-n / allgather 的表述。

不要新增大段内容。
不要再次引入大量架构对照。
不要在主文档中加入长代码。

### 1.3 保留当前成功改动

不要删除或弱化以下已经成功进入主文档的核心内容：

1. `allgather / broadcast / multicast / reduce` 是第二层语义一等公民；
2. `allgather / broadcast / multicast / reduce` 也是第三层硬件一等公民；
3. NoC 硬化 collective 不应默认 lowering 成普通 load/store 拼装；
4. 结合律 / 交换律决定通信拓扑和到达顺序自由度；
5. 硬化 collective 要求规则地址；
6. 跨核流水需要前同步与后并发；
7. `on_arrive / notify / counter / epoch / slot` 是 WSE 跨核流水核心；
8. DRAM 波动使全局 cycle-exact 编译不可行；
9. WSE 需要 async prefetch + multibuffer + slack window；
10. CUDA / Ascend C 对照应保留，但不要写成长篇教程。

---

## 2. 需要修改的文件

本轮可能涉及以下文件：

```text
docs/README.md
docs/wse_operator_language_requirements.md
docs/wse_ir_and_hardware_mapping.md
docs/wse_operator_examples.md
docs/wse_appendix_and_open_issues.md
```

---

## 3. 修改项一：全部内部链接改为相对路径

### 3.1 当前问题

当前文档中存在本地绝对路径链接，例如：

```md
[主文档](/mnt/d/codex_workspace/WSE/software-analysis/docs/wse_operator_language_requirements.md)
```

这类链接在 GitHub、其他机器和文档站点上都会失效。

### 3.2 修改要求

将所有 `/mnt/.../docs/...` 形式的绝对路径改为相对路径。

示例：

```md
[主文档](/mnt/d/codex_workspace/WSE/software-analysis/docs/wse_operator_language_requirements.md)
```

改为：

```md
[主文档](./wse_operator_language_requirements.md)
```

### 3.3 需要重点搜索

请全局搜索：

```text
/mnt/
codex_workspace
software-analysis/docs
```

并逐一替换为相对路径。

### 3.4 推荐映射

```text
/mnt/d/codex_workspace/WSE/software-analysis/docs/wse_operator_language_requirements.md
    -> ./wse_operator_language_requirements.md

/mnt/d/codex_workspace/WSE/software-analysis/docs/wse_ir_and_hardware_mapping.md
    -> ./wse_ir_and_hardware_mapping.md

/mnt/d/codex_workspace/WSE/software-analysis/docs/wse_operator_examples.md
    -> ./wse_operator_examples.md

/mnt/d/codex_workspace/WSE/software-analysis/docs/wse_appendix_and_open_issues.md
    -> ./wse_appendix_and_open_issues.md

/mnt/d/codex_workspace/WSE/software-analysis/docs/README.md
    -> ./README.md
```

### 3.5 验收标准

完成后，以下命令不应再搜到结果：

```bash
grep -R "/mnt/" docs/
grep -R "codex_workspace" docs/
grep -R "software-analysis/docs" docs/
```

---

## 4. 修改项二：删除各文档末尾的“来源 / 状态”过程性章节

### 4.1 当前问题

部分文档末尾包含类似章节：

```md
## 来源

...

## 状态

本轮重构完成...
```

这些内容对重构过程有用，但不适合作为最终设计文档正文。它们会让读者感觉文档仍是临时过程稿。

### 4.2 修改要求

删除各正文文档末尾的：

```md
## 来源
## 状态
```

以及其下相关内容。

涉及文件可能包括：

```text
docs/README.md
docs/wse_operator_language_requirements.md
docs/wse_ir_and_hardware_mapping.md
docs/wse_operator_examples.md
docs/wse_appendix_and_open_issues.md
```

### 4.3 可保留的信息

如果确实需要保留历史说明，可在 `README.md` 底部用一句话说明：

```md
本目录文档由原始 WSE 分析材料重构而来，主文档负责设计主线，其他文档提供 IR、示例和附录支撑。
```

不要在每个文档末尾反复写来源和状态。

### 4.4 修改主文档末尾过程性表达

如果主文档末尾存在类似：

```md
后续文档应继续拆分，而不是把所有内容塞回主文档。
```

请改成正式表达：

```md
更多 IR 细节、示例推导和开放问题见以下支撑文档：
- [WSE ddf IR 与 Hardware Mapping](./wse_ir_and_hardware_mapping.md)
- [WSE 算子示例](./wse_operator_examples.md)
- [WSE 附录与开放问题](./wse_appendix_and_open_issues.md)
```

### 4.5 验收标准

完成后，全局搜索：

```bash
grep -R "## 来源" docs/
grep -R "## 状态" docs/
```

不应再出现结果，除非 README 中保留了非常短的一句历史说明，且不是章节化过程说明。

---

## 5. 修改项三：修正 `partial` / `allgather` 的技术边界

### 5.1 当前问题

在 `wse_ir_and_hardware_mapping.md` 的 verifier 或 placement closure 规则中，存在类似表述：

```text
partial 被 dense 消费前必须经 cc.reduce、cc.allgather 或等价解析路径。
```

这个说法不严谨。

### 5.2 正确语义

必须区分：

1. `partial<axis, op>` 是部分归约结果；
2. `shard<axis>` 是分片完整值；
3. `partial` 不能仅通过 `allgather` 变成正确 dense value；
4. `partial` 被 dense 消费前必须通过匹配的 reduce / merge 路径解析；
5. `shard` 若被需要 `repl` 的 consumer 消费，才通过 allgather / broadcast / multicast 等 movement 解析。

### 5.3 修改建议

将原有 placement closure 规则改为：

```md
placement closure：

- `partial<axis, op>` 被 dense / repl consumer 消费前，必须经匹配的 `cc.reduce`、`reduce-scatter`、或合法的 `reduction_state.merge` 路径解析；
- `shard<axis>` 若被需要 `repl` 的 consumer 消费，必须经 `cc.allgather`、broadcast / multicast 派生路径，或将 consumer 改写为 shard-aware；
- 不得把 `partial` 仅通过 `cc.allgather` 当作最终 dense value 使用；
- `cc.allgather` 可以收集多个 partial 作为后续 reduce 的输入，但它本身不是 partial 的最终解析语义。
```

### 5.4 需要修改的文件

主要修改：

```text
docs/wse_ir_and_hardware_mapping.md
```

如主文档或示例文档中也出现类似说法，请同步修正。

### 5.5 验收标准

完成后，文档中不能再出现“partial 通过 allgather 解析为 dense”的含混表述。

---

## 6. 修改项四：统一 reduction 语义档位命名

### 6.1 当前问题

当前文档中可能同时存在多套命名：

```text
strict_ordered
pairwise_tree
associative_reorderable
commutative_unordered
```

以及：

```text
fixed order
associative
associative + commutative
```

建议统一为四档，避免主文档和附录术语不一致。

### 6.2 统一命名

全局统一使用以下四档：

```text
strict_ordered
pairwise_tree
associative_reorderable
commutative_unordered
```

### 6.3 四档含义

请在主文档和附录中保持一致。

| 语义档位 | 含义 | 编译器允许的通信策略 |
|---|---|---|
| `strict_ordered` | 固定顺序，偏向 bitwise 稳定 | 固定 reduce order，不允许乱序合并 |
| `pairwise_tree` | 指定确定性两两树形相加 | 可使用固定 tree，结果可复现 |
| `associative_reorderable` | 允许结合律重排，但不默认允许乱序 | 可选择不同 tree / k-ary tree |
| `commutative_unordered` | 允许结合律 + 交换律，允许乱序到达与合并 | 可使用 `on_arrive` / counter / unordered collective |

### 6.4 必须补充的一句话

在表格后补充：

```md
`pairwise_tree` 是 deterministic tree，不等同于 arbitrary associative reorder；它用于表达“允许树形相加，但要求固定树拓扑和可复现顺序”的场景。
```

### 6.5 需要修改的文件

至少检查并修改：

```text
docs/wse_operator_language_requirements.md
docs/wse_appendix_and_open_issues.md
docs/wse_ir_and_hardware_mapping.md
```

### 6.6 验收标准

完成后，全文不应再出现作为语义档位的：

```text
fixed order
associative
associative + commutative
```

除非是在解释旧称或对照旧称时出现，但不建议保留。

---

## 7. 修改项五：补充 `hw.noc.reduce` 与 user-defined merge 的边界

### 7.1 当前风险

当前文档已经强调：

```text
cc.reduce 可以 lowering 到 hw.noc.reduce
```

这对简单硬件原生归约是对的，但容易让读者误解为：

> 任意 `reduction_state.merge` 都可以直接映射到硬件 reduce 指令。

这不一定成立。

### 7.2 需要补充的技术边界

请在 `docs/wse_ir_and_hardware_mapping.md` 的 lowering rules 或 hardware collective 章节中补充：

```md
`hw.noc.reduce(op=sum)` 这类硬化 reduce 更适合 `sum / max / min` 等硬件原生归约。对于 `online_softmax.merge` 这类带 running max、rescale 和多字段 state 的 user-defined merge，第三层通常需要 programmable merge node、runtime hook，或 lowering 成 `write_notify + local merge` 的 reduce tree，而不应假设硬件 reduce 指令天然支持任意用户自定义 merge。
```

### 7.3 可以加入一个小表

```md
| reduction 类型 | 可能 lowering |
|---|---|
| `sum` / `max` / `min` | `hw.noc.reduce` 或硬化 collective |
| deterministic pairwise sum | 固定拓扑 `hw.noc.reduce` 或显式 tree |
| `online_softmax.merge` | programmable merge node / runtime hook / `write_notify + local merge` |
| arbitrary user-defined merge | 需要 verifier 判断是否可 lowering；否则 fallback |
```

### 7.4 需要修改的文件

主要修改：

```text
docs/wse_ir_and_hardware_mapping.md
```

也可以在附录 `reduction_state` 部分加一句交叉说明，但不要重复长篇。

### 7.5 验收标准

文档应明确：

- 硬化 NoC reduce 不等于任意 user-defined merge；
- `sum` 退化态和 `online_softmax` 满配态的 lowering 能力不同；
- fallback 路径是合法设计的一部分，不是失败。

---

## 8. 修改项六：微调 FFN split-n / allgather 表述

### 8.1 当前风险

示例文档中 FFN split-n 相关表达可能写得过于简略，例如：

```text
split-n 不产生 partial；如果下游需要完整 h，由 placement propagation 推导 cc.allgather。
```

这句话方向没错，但容易混淆：

- `h` 是中间激活；
- `out` 是输出；
- `split-n` 本身不产生 sum partial；
- 但可能将通信压力前移到输入激活的 allgather；
- 或要求下游 consumer 改写为 shard-aware。

### 8.2 建议改法

将相关表述改为：

```md
split-n 本身不产生 sum partial，但可能把通信压力前移为对输入激活的 `cc.allgather`，或者要求 down projection 改写为 shard-aware consumer。
```

如果需要更完整，可写：

```md
对于 `w2` 的 split-n，输出 hidden 轴是 `shard<hidden>`，本身不产生 sum partial；但如果 `w2` 的输入 `h` 来自上游 inter shard，而当前 down projection 需要完整 inter 参与本地收缩，则编译器需要在 `h` 上推导 `cc.allgather`，或选择改写成 shard-aware 的 down projection。
```

### 8.3 需要修改的文件

主要修改：

```text
docs/wse_operator_examples.md
```

如果主文档中的 FFN 摘要也有类似含混表达，请同步微调。

### 8.4 验收标准

修改后，读者应能清楚理解：

- split-k 产生 partial，需要 reduce；
- split-n 不产生 sum partial；
- split-n 可能引入 allgather；
- allgather 是由 placement / consumer demand 推导，不是用户手写。

---

## 9. 修改项七：附录定位小修

### 9.1 当前建议

在 `docs/wse_appendix_and_open_issues.md` 的 `reduction_state` 形式化部分开头加一句：

```md
本节是形式化补充；主文档只使用其结论，不要求读者先读本节。
```

### 9.2 目的

这能强化附录定位，避免读者误以为必须先读形式化附录才能理解主文档。

### 9.3 验收标准

附录保持支撑材料定位，不抢主文档职责。

---

## 10. 不建议修改的内容

本轮不要修改以下内容，除非为修正链接或术语统一所需：

1. 不要删除 CUDA / Ascend C 对照；
2. 不要弱化 `allgather` 二层/三层一等性；
3. 不要弱化 NoC 硬化 collective；
4. 不要重写主文档目录；
5. 不要拆分或合并当前四个核心文档；
6. 不要大幅删减示例文档；
7. 不要把附录重新拆成多个文件；
8. 不要新增新的芯片规格或未经讨论的硬件假设。

---

## 11. 推荐执行顺序

Codex 请按以下顺序执行。

### Step 1：修正内部链接

先做全局链接替换，确保所有文档在 GitHub 中可点击。

### Step 2：删除“来源 / 状态”过程性章节

清理各文档末尾的过程性内容。

### Step 3：修正 `partial` / `allgather` 技术边界

修改 `wse_ir_and_hardware_mapping.md` 中 placement closure / verifier 规则。

### Step 4：统一 reduction 语义档位

统一主文档、IR 文档和附录中的语义档位命名。

### Step 5：补充 `hw.noc.reduce` 边界

在 IR/硬件映射文档中补充硬化 reduce 与 user-defined merge 的边界。

### Step 6：微调 FFN 示例

修正 split-n / allgather 的表述。

### Step 7：附录定位小修

给附录中的 reduction_state 形式化部分加定位说明。

### Step 8：全局检查

执行 grep 检查和人工检查。

---

## 12. 建议的 grep 检查

执行以下检查：

```bash
# 不应再有本地绝对路径
grep -R "/mnt/" docs/ || true
grep -R "codex_workspace" docs/ || true
grep -R "software-analysis/docs" docs/ || true

# 不应再有过程性章节
grep -R "## 来源" docs/ || true
grep -R "## 状态" docs/ || true

# 检查旧语义档位命名
grep -R "fixed order" docs/ || true
grep -R "associative + commutative" docs/ || true

# 检查 allgather 与 partial 是否仍有含混表达
grep -R "partial.*allgather" docs/ || true
grep -R "allgather.*partial" docs/ || true
```

注意：最后两项 grep 如果仍有结果，需要人工判断是否是合法说明，例如“allgather 可以收集 partial 供后续 reduce，但不能最终解析 partial”。

---

## 13. Codex 输出要求

修改完成后，请 Codex 输出：

```text
1. 修改了哪些文件；
2. 每个文件的主要修改点；
3. 是否删除了所有本地绝对路径；
4. 是否删除了“来源 / 状态”章节；
5. 如何修正 partial / allgather 技术边界；
6. reduction 语义档位是否已全局统一；
7. 是否补充了 hw.noc.reduce 与 user-defined merge 的边界；
8. FFN split-n / allgather 表述如何修改；
9. 是否还有不确定的技术判断点。
```

并提供 diff。

---

## 14. 最终验收标准

本轮修改完成后，应满足：

1. 当前“四文档 + README”结构保持不变；
2. 所有内部链接为相对路径；
3. 文档中没有本地绝对路径；
4. 文档中没有重构过程性的“来源 / 状态”章节；
5. `partial` 和 `shard` 的解析路径被严格区分；
6. `partial` 不再被描述为可通过 `allgather` 直接解析为 dense value；
7. reduction 语义档位全局统一为：
   - `strict_ordered`
   - `pairwise_tree`
   - `associative_reorderable`
   - `commutative_unordered`
8. `hw.noc.reduce` 与 `online_softmax.merge` / user-defined merge 的 lowering 边界被明确；
9. FFN split-n / allgather 表述不再混淆；
10. 主文档仍然清楚表达：
    - WSE 新语言诉求；
    - 核间通信双重一等性；
    - 四个真实挑战；
    - CUDA / Ascend C 对照；
    - event-driven pipeline 与 elastic prefetch。

---

## 15. 给 Codex 的简短启动指令

如果需要简短版，可以直接对 Codex 说：

```text
请根据 `wse_docs_release_cleanup_plan.md` 对当前 `software-analysis/docs` 做一轮发布级清理和少量技术修正。不要重构整体结构，不要新增大段内容。重点完成：

1. 内部链接改相对路径；
2. 删除各文档末尾“来源 / 状态”过程性章节；
3. 修正 partial / allgather 技术边界；
4. 统一 reduction 语义档位为 strict_ordered / pairwise_tree / associative_reorderable / commutative_unordered；
5. 补充 hw.noc.reduce 与 user-defined merge 的边界；
6. 微调 FFN split-n / allgather 表述；
7. 给附录 reduction_state 形式化加一句定位说明。

完成后输出修改说明和 diff。
```
