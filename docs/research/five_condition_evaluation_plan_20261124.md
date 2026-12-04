# 五条件生成与功能合同评分实验计划

## 目的

本轮只回答一个问题：在同一批 800 个配对开发样本上，`ordinary`、`joint`、`structure_only`、`matched_random`、`other_function` 五种条件生成的回答，在四类功能合同上表现如何。它是开发集比较，不是独立测试集，也不把 AI 评分当作人工金标准。

## 输入与配对约束

对每个样本 (i)，保存相同的 `sample_id`、`material_group_id` 和 `operation`，五个条件只改变模型/方向条件。设回答为 (a_{i,c})，条件 (cin C)，则每个条件应有同一组 (I)，本轮总回答数为

\[
|C|\,|I|=5\times800=4000.
\]

脚本先检查 `result.json`、选择文件哈希、每个 JSONL 的哈希、样本 ID 集合、功能字段和材料组字段；任意不一致就停止，不进入评分。

## 阶段 A：非语义健康检查

对每个回答记录：

\[
q_{i,c}=\mathbf 1[\text{answer}_{i,c}=\varnothing],\quad
t_{i,c}=\mathbf 1[\text{generation reached output limit}],
\]

以及参考文本的 teacher-forced PPL：

\[
\mathrm{PPL}_c=\exp\left(\frac{\sum_i \mathrm{NLL}_{i,c}}{\sum_i T_{i,c}}\right).
\]

字符四元组重复率只作输出健康启发式，不代表任务错误。所有统计以回答或材料组为单位；重叠 span 不被当作独立样本。

伪代码：

```text
读取 result.json 和 selection.json
检查五个条件、每条件 800 行、ID 集合和哈希
对每个 sample_id、每个条件：
    检查 operation 与 material_group_id 和锚定条件一致
    统计空回答、长度上限、重复启发式、reference NLL 和 token 数
按 condition × operation 汇总；另输出排除已知重叠候选组的敏感性视图
写 health/summary.json 和 health/status.json
```

## 阶段 B：AI 功能合同评分

对每个匿名回答和任务，评分六个合同维度：`completion`、`format`、`conclusion`、`evidence`、`reasoning`、`preservation`。每一维输出

\[
s_{i,c,k}\in\{\mathrm{pass},\mathrm{fail},\mathrm{uncertain},\mathrm{not\_applicable}\},
\]

并要求通过/失败时同时给出任务原文片段、回答原文片段和理由；引用不存在或解析失败时降为 `uncertain`。对每个条件和功能计算：

\[
\widehat p_{c,k}=\frac{\#\mathrm{pass}}{\#\mathrm{pass}+\#\mathrm{fail}+\#\mathrm{uncertain}},
\quad
u_{c,k}=\frac{\#\mathrm{uncertain}}{\#\mathrm{pass}+\#\mathrm{fail}+\#\mathrm{uncertain}}.
\]

条件比较使用同一 `sample_id` 配对，并以 `material_group_id` 聚合后做 bootstrap；不把五个条件的回答当作独立材料。结果同时保留每条原始评分、解析错误、引用校验和不确定性。

伪代码：

```text
读取五条件生成结果和任务材料
按 sample_id 建立配对；生成盲化 ID，隐藏 condition 名称
对每个盲化样本调用固定 Qwen3-8B 评阅器
解析 JSON；逐项验证 task_quote 和 answer_quote 是否为原文子串
通过/失败但引用或理由不合格 -> uncertain
按 operation × condition × criterion 计算 pass/fail/uncertain
按 material_group_id 聚合同一材料的配对差异，重复 2000 次 bootstrap
写 reviews.jsonl、summary.json、result.json、status.json
```

## 解释边界

这轮可以告诉我们五种条件在开发样本上的合同通过率和评分不确定性；不能单凭它证明因果收益、证明某个方向有效，也不能替代独立测试集或人工复核。正式论文结论还需要冻结测试集后复跑同一评分合同，并报告来源、语言和材料组留出结果。
