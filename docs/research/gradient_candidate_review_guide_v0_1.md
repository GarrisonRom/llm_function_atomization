# 功能梯度候选标签：人工复核指南 v0.1

当前共有 64 条自动选出的待复核样本：32 条英文选择题和 32 条 Python 修改边界样本。它们都标记为 `unreviewed`；创建表单、自动计算字符位置和模型检查均不等于人工审核。

复核表：[review_worksheet_v0_1.jsonl](../../outputs/experiments/research_reset_v0_1/gradient_signal_sources_v0_1/review_worksheet_v0_1.jsonl)。每行含原始任务、参考答案、来源、候选字符 span、token 字符位置和空的 `human_review` 字段。不要直接覆盖该原始表，可复制后填写并保留来源。

## 逐项检查

1. **参考是否成立。** 根据题目和可用材料判断目标答案或代码修改是否符合任务；证据不足填“无法判断”，不要因为数据集给了目标就直接认定正确。代码的修改正确性需要结合题目、可用测试和边界条件判断，几行代码本身通常不够。
2. **字符片段是否对齐。** 对 Python 修改题，核对 `candidate_spans` 中的 `modified_candidate` 是否对应目标中实际新增或改变的字符，检查 `preserved_candidate` 和 `candidate_issues`。对多个同样合理的 diff、纯删除或语义等价变换，记录不确定性。
3. **token 边界是否对齐。** 用每个 token 的 `start`、`end`、`text` 查看它是否同时包含修改和保留字符。`heuristic_modified_fraction` 只是字符覆盖比例，不是模型梯度的真实归因。选择题整条答案是一个字母，也不代表已观察到推理过程。
4. **记录依据。** 在 `human_review.evidence_or_reason` 写清题目依据或代码约束；在 `notes` 中标出不明确的材料、语言、领域或标注规则，并记录复核人和状态。当前表格的空值不是错误判定。

后续应按功能、数据源、语言和边界类型分层复核；如果需要统计标注质量，应预先定义抽样框与度量，并安排独立复核和分歧处理。当前这 64 条是为诊断选取的便利样本，不能直接推断全部数据的标注准确率。
