# 源代码

| 子目录 | 职责 |
| --- | --- |
| data | 数据读取、构造、转换与划分 |
| grounding | 共享的读取、检索与证据接地 |
| comparator | Judge 和 Choose 可能共享的比较能力 |
| operations/produce | 内容生成操作 |
| operations/judge | 证据、规则或对象关系的核对 |
| operations/choose | 候选集选择、排序和弃答 |
| operations/change | 内容修改、状态更新或补丁生成 |
| training | 底座及 Adapter 训练相关代码 |
| evaluation | 指标、验证器和评测流程 |
| assembly | 操作路由、组合和场景装配 |

当前已有[简易 Skill 注册表](assembly/skill_registry_v0_2.py)及 Judge→Choose 组合试点，见[试点报告](../experiments/02_adapter_baselines/pilot_ai_feedback_report_v0_1.md)。其余区域仍主要是代码规划，接口和维护机制需要后续完善。
