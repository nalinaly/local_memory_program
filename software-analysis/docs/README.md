# WSE 文档导航

当前重构采用 1 个主文档 + 3 个支撑文档 + 本导航：

1. [wse_operator_language_requirements.md](./wse_operator_language_requirements.md)
   主文档，回答 WSE 架构对算子语言的新诉求。先读这里。

2. [wse_ir_and_hardware_mapping.md](./wse_ir_and_hardware_mapping.md)
   第二层 ddf IR 与第三层 hardware / tile IR 的语义、verifier 和 lowering 规范。

3. [wse_operator_examples.md](./wse_operator_examples.md)
   FFN / FlashAttention / Ring / DeepSeek decode 示例，用统一模板验证主文档抽象。

4. [wse_appendix_and_open_issues.md](./wse_appendix_and_open_issues.md)
   reduction_state 形式化、架构对照、roadmap 与开放问题。

阅读顺序建议：先读主文档；IR 规范、示例和附录是按需查阅的支撑材料，不承担主线入口职责。

本目录文档由原始 WSE 分析材料重构而来，主文档负责设计主线，其他文档提供 IR、示例和附录支撑。
