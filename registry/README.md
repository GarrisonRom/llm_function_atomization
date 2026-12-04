# Function Registry

本目录预留功能注册表，记录可装配操作及其边界；当前没有预置功能定义或强制的数据格式。

| 子目录 | 内容 |
| --- | --- |
| functions | 具体功能条目，如证据核对或局部修复 |
| contracts | 输入、输出、前置条件、约束和弃答条件 |
| verifiers | 对输出进行程序、人工或混合验证的定义 |

建议每个功能条目至少描述：操作类型、内容域、输入合同、输出合同、依赖的知识源、验证方法、常见失败模式、风险级别和版本。验证合同独立于 Produce、Judge、Choose、Change 分类；Read/Ground 作为共享依赖记录。

数据记录的候选格式为 [data_record_v0_1.schema.json](contracts/data_record_v0_1.schema.json)，示例见 [data_record_v0_1.jsonl](contracts/examples/data_record_v0_1.jsonl) 和 [结构说明](../docs/protocols/data_schema_v0_1.md)。另有 [跨领域及多方法关系的手写示例](contracts/examples/multimethod_views_demo.json)，不符合现有 Schema。这些均是讨论用草案，不是已经构建的数据集。
