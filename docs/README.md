# 研究文档索引

按研究阶段阅读：

当前研究重点见 [功能过程与结构定位](research/functional_process_structure_protocol_20261119.md)：从真实 SFT 训练的逐 token 梯度出发，用自监督方式提出可变长度 span，再研究跨材料的方向与参数位置。该文件前 14 节记录当前方案、数据和结果，后面的旧方案单独保留为历史；[数据目录](../data/README.md)汇总待审核候选和隔离数据。

1. [研究路线](research/three_stage_plan.md)：课题三步、四类功能、Judge 的定义、研究假设及当前进度。
2. [数据方案](protocols/data_schema_v0_1.md)：样本结构、证据、来源许可、数据划分和候选任务示例。
3. [实验方案](../experiments/02_adapter_baselines/protocol.md)：Prompt、Skill、SFT、DPO、NLFT、强化训练及功能分组的比较。
4. [改进 SFT 与 SCM 方案](research/improved_sft_experimental_plan_v0_1.md)：梯度诊断、A1 损失、多种子对照及局部因果干预的设计和历史观察；第 14 节为 A1，第 15 节为 SCM。
5. [实验索引](../experiments/README.md)：对应代码、配置、历史报告及当前状态入口。
6. [相关研究与资源](../related_work/README.md)：功能划分的文献依据、数据目录、底座与 NLFT 调研。

最近一轮自动评分校准已覆盖 64 题、320 条回答；它仍是待核的模型意见，并发现完全相同回答间的判分不一致。详见 [DeepSeek 五条件开发校准完成报告](research/20261126_DeepSeek五条件开发校准完成报告.md)。

DeepSeek 评分从题目合同、六维初评、程序硬校验到同模型复核的完整步骤、公式和字段含义见 [评价流程细节与字段解释](research/20261126_DeepSeek评价流程细节与字段解释.md)。

试点记录、扩大实验和方案中的不同时间点均保留原始上下文；计划、运行中的队列和已经得到验证的结论应分开阅读。实时状态以服务器输出为准，本机产物可能不同步。历史文档备份见 `outputs/document_archive/`。
