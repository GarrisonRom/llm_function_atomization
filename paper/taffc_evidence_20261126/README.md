# TAFFC 结果盘点与绘图数据（2026-11-26）

## 先看结论

当前 TAFFC 稿件是“人机共写中的认知角色 × 情感适配”2×2 用户研究方案。稿件明确记录：**该用户研究尚无实验结果**。因此，现有项目中没有能直接支撑 TAFFC 用户体验、情感适切性、信任、满意度或交互效应的实测数据。

我没有因为思路、数据或方法可能有问题而删掉结果。文件索引覆盖本地实验和图形目录中的全部工件；数值字段导出覆盖结果型 JSON 中可解析的数值标量；Markdown 表格另行拆行保留。实验方向、方法状态和 TAFFC 适用性分开记录，失败、部分完成或有争议的结果仍留在数据包中。

本包只盘点当前本地可读取的 `outputs/`、`docs/research/` 和 `paper/outline/` 文件，不推断未同步的云端内容。凡来源标为 `reported_markdown` 的值来自保留报告；`summary_json` 和 `metrics_json` 来源可在本地文件复核。窗口级聚类数值仍保留，但其统计独立单位应按回答/材料组理解。

## 数据提取定义

1. 对文件名含 `summary`、`metrics`、`result`、`audit`、`comparison` 或 `diagnostic` 的结果型 JSON 递归遍历对象和数组。每个数值叶子写为一行：`(实验根目录, 源文件, JSON 路径, 数值)`。数组下标从 0 开始；不重新计算比例、不按结果方向筛选。
2. 对每个 `metrics.json`，把每个 subgroup 的每个数值字段写成一行，同时保留 operation、condition、split、subgroup、n 和状态。不推断指标分母。若要计算率，需先依照源合同确定正确分母。
3. 对研究 Markdown 中的 pipe 表格，保留源文件、原表头、单元格和原始行；不改写表格内容。
4. TAFFC 适用性字段不参与保留筛选。方法、数据或结果质量存在争议，只影响解释，不触发删除。

## 文件

- `experiment_inventory.csv`：当前主要实验、状态、头条结果和 TAFFC 适用位置。
- `experiment_root_inventory.csv`：本地 18 个实验根目录的工件数量清单。
- `result_artifact_index.csv`：实验、图形和研究报告的逐文件索引，包含数据、日志、数组及报告。
- `structured_json_numeric_fields.csv`：结果型 JSON 中的全部数值字段长表，含 JSON 路径及原始来源。
- `all_metrics_long.csv`：每个本地 `metrics.json` 中每个 subgroup 数值字段一行，含功能、条件、split、样本数和状态。
- `final_test_conditions_wide.csv`：四功能大规模 final-test 各方法、各子组的原始通过数/格式数及对应分母、成本和限制。
- `final_test_metrics_long.csv`：同一 final-test 的绘图长格式；计数型 proxy/格式字段另附 numerator、denominator 和透明计算的比例。
- `final_test_contrasts.csv`：final-test 中预先保存的配对差值、bootstrap 区间和 McNemar 检验原始字段，不重算配对结果。
- `markdown_result_tables.csv`：研究 Markdown 的结果表格原始行及表头。
- `plot_data_long.csv`：清理后的绘图长表，包含手工摘录报告指标及所有 `metrics.json` 指标。按 `study`、`experiment`、`operation`、`condition`、`subgroup`、`metric` 筛选。
- `taffc_plot_data.json`：同一证据的结构化 JSON 包，附限制和数据来源。
- `cluster_k_selection.csv`、`cluster_stability.csv`：匿名结构的 K 选择及五个初始化之间的稳定性。
- `classifier_comparison.csv`、`classifier_per_class.csv`、`classifier_confusion_matrix_long.csv`：弱标签回答分类器指标。
- `source_holdout.csv`、`source_exposure_matched.csv`：留源与来源暴露对照。
- `deepseek_review_status_counts.csv`：六项评阅状态频数；这些不是准确率。
- `taffc_table_schemas.csv`：TAFFC 用户研究表和可选技术结果表的表头；所有数据状态均标明。
- `taffc_user_study_long_template.csv`：长格式空表头，**没有填入虚构用户数据**。
- `scripts/build_taffc_results_package.py`：本包生成脚本。

## 推荐图

1. `cluster_k_selection.csv`：K 对 median ARI 的点图；轮廓系数可放第二面板。注释 ARI 门槛事后由 0.7 调到 0.6，初始 K 搜索的结果没有任何 K 达到 0.7。
2. `classifier_comparison.csv`：Accuracy 与 Macro-F1 分组柱图；ECE、Brier 单独画且注明越低越好。样本是回答级弱标签，不能命名为任务能力得分。
3. `source_holdout.csv` 和 `source_exposure_matched.csv`：按来源连接 source-seen 与 source-held-out/暴露条件的点图。单一来源子集只有一种功能，且监督留源是 transductive；应作为来源/任务混杂诊断。
4. `deepseek_review_status_counts.csv`：按评分项画 pass/fail/uncertain/not-applicable 堆叠条形图，标题应写“评阅流程状态”，不能写“模型质量”。
5. TAFFC 用户研究数据产生后，按 `taffc_user_study_long_template.csv` 整理；当前没有可画的用户结果。
6. `final_test_metrics_long.csv` 与 `final_test_contrasts.csv` 适合对比绘图；`plot_data_long.csv` 与 `all_metrics_long.csv` 可用于跨试验筛选；`structured_json_numeric_fields.csv` 是更宽的完整数值归档，包含配置、诊断和数组字段，需按 `json_path` 挑选指标后再画。
7. 如 TAFFC 需要说明角色/功能系统具备基本技术能力，可把四功能 final-test 作为独立的系统验证表或补充材料，并显著标注 proxy 与数据限制。不能把它作为认知角色×情感适配的用户研究结果，也不要与用户量表分数合并。

## 数值解释边界

- `accuracy`、`F1` 衡量的是回答级弱标签功能分类；14/14 个 task family 只对应单一功能标签。
- ARI 和 silhouette 衡量匿名结构候选的一致性/几何分离，不是功能正确率。
- `reference_token_mean_NLL`/PPL 是对一个参考文本的拟合，不等同自由回答质量或像人程度。
- AI 评阅的状态计数混合模型判断、合同分歧、引用校验和复核结果；不可当作 gold labels。
- `TAFFC` 表格模板中的数据栏是待采集设计，不是已完成实验。
