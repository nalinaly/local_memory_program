# WSE 文档导航

本目录采用 1 个主文档 + 3 个支撑文档 + 本导航：

这组文档的主线是：WSE local memory 架构取消了跨核 shared global memory 的隐式兜底，因此算子语言必须显式表达 owner / placement、movement、partial/state merge 和 event pipeline；同时，硬化 NoC collective 又要求 DDF 层提供可验证的地址、payload、core group 和 topology 描述，以支撑 HW 层判断可映射性并选择 fallback。

1. [wse_operator_language_requirements.md](./wse_operator_language_requirements.md)
   主文档，说明 local memory 如何推出 owner / placement / movement / reduction_state / lowerability 这些语言要求。先读这里。

2. [wse_ir_and_hardware_mapping.md](./wse_ir_and_hardware_mapping.md)
   IR 与硬件映射规范，说明 Alg 语义定义、DDF 数据流描述、HW 可映射性约束之间的边界。

3. [wse_operator_examples.md](./wse_operator_examples.md)
   示例手册，将 IR 规则实例化到 matmul、shape/layout transform、FlashAttention、KV shard 等 case。

4. [wse_appendix_and_open_issues.md](./wse_appendix_and_open_issues.md)
   附录与开放问题，提供形式化补充、架构对照和未来待定项。

阅读顺序建议：先读主文档；IR 规范、示例和附录是按需查阅的支撑材料，不承担主线入口职责。

后续设计与画图建议从三张图展开：

1. 编程栈分层图：Spec -> Alg -> DDF -> HW，说明数学规格、算法语义、分布式数据流和硬件映射的边界。
2. 数据路径与通信图：local DRAM -> L1、L1 -> remote L1 / NoC collective、event / notify 三条关键路径。
3. DDF 到 HW 的可映射性图：CollectiveDescriptor / MovementPlan -> verifier -> cost model -> HW collective / pack-unpack / write_notify fallback。
