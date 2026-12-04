# 数据与外置知识

| 子目录 | 内容 |
| --- | --- |
| raw | 尚未处理的来源数据 |
| synthetic | 程序扰动或生成得到的数据及其来源记录 |
| processed | 已清洗、转换或标注的数据 |
| splits | 数据划分清单、划分规则与版本记录 |
| knowledge | 外置知识文档、索引或知识图谱相关材料 |

实际内容默认不纳入 Git。建议记录来源、许可证、生成方式、版本和隐私处理情况；相关样本应按来源或其他合适的独立单位划分，避免同源改写和扰动样本跨划分泄漏。扰动的标签应结合上下文核查，不能假定所有自动变换都保持预期语义。

已检索的数据集和许可分级见 [related_work/datasets_catalog.md](../related_work/datasets_catalog.md)。完整下载的相关来源目录以 SOURCE.json 记录固定版本和文件摘要；失败或未完成的下载需查对应状态文件，不能按完整来源使用。

数据记录结构、四类任务合同及当前版本见 [数据结构方案](../docs/protocols/data_schema_v0_1.md)。[跨领域与多方法数据示例](../registry/contracts/examples/multimethod_views_demo.json) 仅用于说明，不能用作训练数据。

## 功能过程补充候选：2026-11-19

本轮按照“跨内容的真实判断和取舍”补充数据，完整文件在服务器项目的 `data/processed/gradient_process_candidates/`；本机同步清单和少量审阅样本。**所有新记录均为待审核候选，不可直接当作训练就绪数据。**

最新一轮另有 `v0.8_manual_screened_pilot/`（16 条，只做训练采集试运行）、`v0.9_ultrafeedback_process_review/`（6,037 条候选，含 513 条已知受保护输入匹配隔离）和 `v0.10_focused_process_review/`（1,438 条更聚焦的待审候选）。关键词路由包含误命中；自动敏感模式对 200 条给出复核线索，多语种覆盖仍不足。以上都不是正式训练集。来源和审计边界、样例与本轮实验见[本轮数据及梯度记录](../docs/research/natural_sft_gradient_pilot_20261119.md)。

`v0.11_aya_multilingual_review_index/` 是已有 Aya 候选训练材料的多语种检索编号索引：605 条线索、533 个来源请求组。该索引不包含原文或训练标签；语义、隐私、许可和跨来源划分仍待复核，详见[多语种索引清单](processed/gradient_process_candidates/v0.11_aya_multilingual_review_index/manifest.json)及[输入与模式检查](../outputs/data_audits/functional_atoms_v0_10_2/aya_process_review_index_audit_v0_1/summary.json)。

| 目录 | 内容 | 候选训练 / 候选验证记录 | 审阅入口 |
| --- | --- | --- | --- |
| `v0.2_human_feedback_review/` | 人工点评一份回答、比较两份回答、根据反馈修改 | Judge 69,612 / 7,078；Choose 34,513 / 3,518；Change 12,277 / 1,262 | [来源、抽样与限制](../docs/research/functional_process_structure_protocol_20261119.md#14-补充真实判断与取舍材料2026-11-19)；[5 条示例](../outputs/data_audits/functional_atoms_v0_10_2/function_process_candidate_audit_v0_2/review_examples.jsonl) |
| `v0.3_dialogue_judgment_review/` | 对话情境的安全判断和各标注者理由 | Judge 107,956 / 12,258 | [清单](processed/gradient_process_candidates/v0.3_dialogue_judgment_review/manifest.json)；[3 条示例](../outputs/data_audits/functional_atoms_v0_10_2/prosocial_dialog_candidate_audit_v0_1/review_examples.jsonl) |
| `v0.1_math_scope_quarantine/`、`v0.1_review_pool_before_filter_archive/` | 与当前方向不符的算术配对候选及构建前审核副本 | 隔离归档 | 不作为本研究重点子集；保留用于追溯 |

上述数字是记录数，部分记录来自同一个对话；不能当作独立材料数。对话情境来源中的语句按来源说明由 GPT-3 生成，判断及理由由标注者提供。两份候选通过来源对应和分组的结构检查，但理由可能错误或有分歧；Choose 主要是两份回答的比较，仍需补充多个真实方案的排除与取舍。粗筛索引不等于质量验收，详见[审阅分流统计](../outputs/data_audits/functional_atoms_v0_10_2/function_process_triage_v0_2/summary.json)。

新候选没有并入以下既有四功能数据视图；其候选验证也不是新的最终独立测试集。相关来源和下载状态见[数据集目录](../related_work/datasets_catalog.md)。

## 历史探索：四功能同源配对候选 v1.1

服务器 `data/processed/function_gradient_matched/v1.1/` 含 290,232 个来源记录组、1,160,928 条训练与开发候选，用于控制材料并比较四类操作和字符片段梯度；`data/processed/function_gradient_matched/v1.1_final_test_candidate/` 为从旧项目测试构建的 4,458 组、17,832 条保留测试候选。本机仅存清单和训练/开发抽样，完整 Parquet 在服务器。每篇来源文章可能有多条记录；参考及来源许可未经独立人工复核。[构建、统计、适用边界和导出方式](../docs/protocols/function_gradient_matched_v1_1.md)。

## 既有四功能候选与项目测试视图：v0.10.2

完整数据在服务器。训练和验证分别读取 `functional_atoms/v0.9.1/master/` 与 `functional_atoms/v0.10.1/master/` 中同名文件；最终测试只读取 `functional_atoms/v0.10.2/final_test/`。这是明确指定的两个组件，不要再拼接旧版完整数据或其他辅助池。[v0.10.2 清单](processed/functional_atoms/v0.10.2/manifest.json)记录完整组件路径及 SHA-256。

上述组合共 **1,202,852 条训练候选、139,203 条验证候选、22,094 条测试记录**。新增任务与同源任务共享来源组，测试还包含语言译本及合成派生记录，不是相互独立原题的数量。助手分层抽查 28 条来源测试参考，21 条问题记录和相关派生题已隔离；这不是独立人类验收，另有 116 条[独立人工复核队列](../outputs/data_audits/functional_atoms_v0_10_2/human_review_queue.jsonl)待审。当前限制、语言分布与合成比例见[数据方案](../docs/protocols/data_schema_v0_1.md)。

## 先前候选与项目测试集：v0.9.1

完整数据位于服务器 `/root/autodl-tmp/llm_function_atomization/data/processed/functional_atoms/v0.9.1/`；本机只同步版本清单、统计与 87 条待审核样本。共 1,148,059 条训练候选、134,920 条验证候选和 18,862 条项目测试记录。测试请求与参考分别位于 `final_test/requests.jsonl` 和 `final_test/references.jsonl`。自动审核结果在 [v0.9.1 审核](../outputs/data_audits/functional_atoms_v0_9_1/audit.json)，功能与来源分布见[数据方案](../docs/protocols/data_schema_v0_1.md)。

测试记录包含翻译、自动扰动和同一候选对派生的记录，不能将 18,862 条都视作相互独立的原题。这里的隔离指项目 v0.9.1 内按已知来源组分开，公开基准可能进入过底座预训练；参考答案尚未经过独立语义复核。旧版训练、验证候选中有部分来源组现已隔离，**不能与 v0.9.1 混用**；未分类 Aya 池、HaluEval 的未纳入部分及新下载的德语来源也未完成与本版本的跨来源检查。

## 先前的大规模候选：v0.6

服务器 `data/processed/functional_atoms_scale/v0.6/` 保存 647,140 条四类功能候选，其中 598,971 条为训练候选、48,169 条为验证候选；另有 188,888 条 Aya 多语种指令候选，未分配功能，不计入上述数量。本机此版本只同步 `manifest.json` 和 `review/` 下的统计及审阅样本；完整主文件、方法视图与 Aya 辅助文件均在服务器。来源、任务、语言和方法边界见 [数据方案](../docs/protocols/data_schema_v0_1.md) 与版本清单。

这些记录全部尚未经过本项目人工审核，不是已发布或训练就绪的数据。默认不纳入 Git；其来源包含非商业和相同方式共享条件，合并发布与各来源权利均需核查。

## 早期审阅候选：v0.3

`processed/functional_atoms_review/v0.3/` 包含 2,606 条尚未人工审核的候选任务及其来源、许可声明和参考输出，保存在本机及研究服务器，默认不纳入 Git。优先打开 `review/review_samples.md` 查看 65 条审阅样本；`review/counts.json` 和 `manifest.json` 分别记录数量与来源、构建方式、校验值及限制。完整任务在 `master/tasks.jsonl`；`views/` 中分别存放不含答案的请求、待核查的参考输出及少量规则偏好候选。

这些是候选，尚不是经审核的正式训练集；v0.3 没有建立最终测试集，也未进行模型训练。SciFact 的一条声明可能对应多篇论文，旧版 v0.2 存在样本编号重复，v0.3 已重新编号；旧版仅供追溯。当前候选请按 v0.10.2 清单指定的组件读取，样本和许可的具体限制见数据方案和版本清单。
