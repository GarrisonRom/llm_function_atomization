# 可二次开发数据集目录

更新时间：2026-11-14。Hugging Face 来源按固定 revision 下载；直接发布方来源使用固定 Git 修订或记录可变发布地址的 SHA-256。原始数据和 SOURCE.json 存在服务器的 data/raw 中，实际文件不进 Git。许可证栏来自数据卡或发布方页面；它是复用前的起点，不替代对第三方来源的逐条核查。

## 2026-11-19：功能判断与取舍的新来源

下表仅说明来源下载及候选整理状态，不代表质量或许可已经完成独立审核。固定版本和文件摘要记录在服务器对应来源的 SOURCE.json。

| 来源 | 用途及标注来源 | 数据卡所述许可 | 当前状态 |
| --- | --- | --- | --- |
| [HelpSteer3](https://huggingface.co/datasets/nvidia/HelpSteer3) | 两回答的人工偏好及理由、单回答人工点评、参考反馈的人工修改 | CC BY 4.0 | 训练文件已下载；部分构造成 v0.2 待审核候选。多方案排除任务仍不足；偏好和理由可能有分歧或错误。 |
| [ProsocialDialog](https://huggingface.co/datasets/allenai/prosocial-dialog) | 对话情境安全判断，标注者提供标签和理由；来源说明部分对话由 GPT-3 生成 | CC BY 4.0 | 训练文件已下载；v0.3 仅覆盖情境安全判断，理由仍须复核。 |
| [RAGTruth processed](https://huggingface.co/datasets/wandb/RAGTruth-processed) | 回答幻觉类型及片段标注，通常缺少自然语言判断理由 | MIT（数据卡） | 训练文件已下载；未并入 v0.2/v0.3，需进一步检查来源权利及材料重合。 |
| [UltraFeedback 详细版](https://huggingface.co/datasets/openbmb/UltraFeedback) | 多模型回答与 GPT-4 点评，属于模型反馈 | MIT（数据卡） | 四个来源文件已下载；未并入 v0.2/v0.3，点评需复核，且上游来源混合。 |
| [Feedback Collection](https://huggingface.co/datasets/prometheus-eval/Feedback-Collection) | 模型生成的评价标准及反馈 | CC BY 4.0 | 仅下载数据卡，主数据文件因 HTTP 429 失败；不能列为完整下载。 |

对应数据状态和样本入口见[数据目录](../data/README.md)及[本轮记录](../docs/research/functional_process_structure_protocol_20261119.md#14-补充真实判断与取舍材料2026-11-19)。

v0.10.1 的增补基于既有 ANLI、SciFact、SQuAD 和 TyDiQA 记录及项目生成的合成任务，没有新增未经核查的第三方来源；其构造、验证与许可边界见[数据方案](../docs/protocols/data_schema_v0_1.md)。合成数据的项目发布许可尚未指定，源数据引用、非商业限制和第三方文本权利仍须分别核查。

服务器此前完成 **28 个来源或指定子集**：22 个固定 Hugging Face 修订和 6 个发布方来源；另核验 CNN/DailyMail 的一个文件子集，并下载四类证据核对候选（VitaminC 分别保存训练及评测文件）。大文件位于远端，本地仓库主要保存配置和说明。

## 1. 已选数据与用途

| ID | 操作方向 | 语言/内容 | 数据卡许可或条件 | 复用注意 |
| --- | --- | --- | --- | --- |
| dolly_15k | Produce、分类、摘要 | 英文指令 | CC BY-SA 3.0 | 需要署名和相同方式共享 |
| cnn_dailymail_1_0_subset_v0_7 | Produce | 英文新闻与摘要 | 数据卡明确对 1.0.0 声明 Apache-2.0 | 仅完成 3 个训练分片中的第 1 个及验证/测试文件；卡片称 1.0.0 已匿名化，但样本中有人名，实际数据不可视为可靠匿名。新闻原文权利、再分发和摘要正确性需另查 |
| oasst1 | Produce、Choose | 多语对话和偏好 | Apache-2.0 | 保留数据卡及原始分割 |
| alpaca | Produce | 英文指令 | CC BY-NC 4.0 | 允许科研改编，禁止商业使用 |
| ultrachat_200k | Produce | 英文多轮对话 | MIT（数据卡） | 模型生成数据，仍需检查来源和模型使用条件 |
| snli | Judge | 英文自然语言推断 | CC BY-SA 4.0 | 支持蕴含、矛盾和中立关系 |
| anli | Judge | 英文对抗自然语言推断 | CC BY-NC 4.0 | 非商业使用 |
| fever | Judge、Ground | 英文事实声明和证据引用 | Wikipedia 条款；CC BY-SA 3.0 作为数据卡所述回退 | 证据语料库不随声明文件提供；不同评测 split 不得混用 |
| scifact | Judge、Ground | 科学声明、摘要和证据 | CC BY-NC 2.0 | 非商业；来源论文和摘要需保留出处 |
| wikitext | Judge、Produce、Ground | 英文 Wikipedia 文本 | 卡片同时列 CC BY-SA/GFDL，版本需复核 | 适合程序扰动；保留文章级出处和 ShareAlike 条件 |
| ai2_arc | Choose | 英文科学选择题 | 卡片元数据标为 CC BY-SA 4.0，许可段落不完整 | 下载前后都应检查原始题目来源 |
| mmlu_all | Choose | 英文多学科考试 | MIT（数据卡和链接仓库） | 只把 all 配置用于实验；题目来源许可需单独复核 |
| mmlu_pro | Choose | 英文多学科难题 | MIT（数据卡） | 验证集和测试集只用于评测 |
| ceval | Choose | 中文多学科考试 | CC BY-NC-SA 4.0 | 非商业、相同方式共享；测试标签可能不公开 |
| belebele_zh_en | Choose、Judge | 中文简繁与英文阅读理解 | CC BY-SA 4.0（基准卡） | 当前只下载 zho_Hans、zho_Hant、eng_Latn 三个语言文件 |
| hh_rlhf | Choose | 英文 helpful/harmless 偏好 | MIT（数据卡） | 偏好标签受收集流程影响，保留原始子集名称 |
| ultrafeedback | Choose、Produce | 英文模型输出偏好 | MIT（数据卡） | 模型生成混合数据，核对来源和派生条件 |
| gsm8k | Produce、Judge、Choose | 英文数学解答 | MIT | 训练与测试 split 严格分开 |
| numinamath_cot | Produce、Judge | 数学解题过程 | Apache-2.0（数据卡） | 竞赛来源混合，检查逐来源版权和污染 |
| aya_dataset | Produce、Judge | 65 语言指令数据 | Apache-2.0 | 只下载主 train/test，不下载 demographics 文件 |
| squad | Ground、Judge | 英文问题和证据段落 | CC BY-SA 4.0 | 保留原始 split 和出处 |
| tydiqa_primary | Ground、Judge、Choose | 多语问答和证据 | 卡片标 Apache-2.0，但许可段落不完整 | Wikipedia 来源条件需要复核 |
| commitpackft_python | Change | Python 提交和代码变更 | 按记录的仓库许可，混合且含 unknown | 原始文件不可视为统一 MIT；先按记录许可证筛选 |
| coedit | Change | 英文指令驱动的文本局部编辑 | Apache-2.0（公开发布卡） | 公开版本已移除部分受限来源；仍需核查各组成数据集条款 |
| wikipedia_zh_20231101 | Ground、Produce | 中文 Wikipedia | CC BY-SA 3.0/GFDL（快照卡） | 1 个历史快照；保留文章级出处和适用许可证 |
| humaneval_official | Produce、Change 的代码评测 | 164 个 Python 函数任务 | MIT（数据卡及上游仓库） | 仅评测集；不要用于训练或针对测试用例调参 |
| mbpp_sanitized_official | Produce、Change 的代码构造 | 427 个 Python 编程任务与示例 | CC BY 4.0（数据卡） | 为上游 sanitized JSON；保留题目 ID，训练和评测前恢复官方划分 |
| ifeval_official | Produce 的约束遵循评测 | 541 条英文可检查指令 | Apache-2.0（数据卡） | 下载的是评测输入；评测器代码需另行获取和核查 |
| mgsm_official | Produce、Judge、跨语言评测 | 11 种语言的数学题，含中文 | 上游 LICENSE 为 CC BY 4.0；HF 镜像元数据标为 CC BY-SA 4.0 | 不同发布版本标注不一致，复用前核查；250 道原题的多语言译本应按原题分组，作为评测保留 |
| vitaminc_train_subset / vitaminc_eval_subset | Judge | 英文声明、Wikipedia 证据及支持/反驳/证据不足标签 | CC BY-SA 3.0（数据卡） | 有真实及合成修订；原始划分共享少量文章、声明和证据，已在 v0.8 中按来源组隔离并延续到 v0.9.1；无独立证据定位标注 |
| halueval_mirror | Judge、Choose 候选 | 英文问答、对话、摘要的好/错误候选，3 万个原始候选对 | Apache-2.0（镜像元数据） | 候选由模型生成；只有部分经字面筛选的问答进入 v0.9.1，标签未独立核查；对话和摘要未纳入，见下文 |
| ragtruth_de_translated | Judge 候选 | 德语材料、回答及错误位置标注，15,090 条训练和 2,700 条测试原始记录 | MIT（译本元数据） | 卡片称由 Gemma 3 翻译；已检查区间边界，翻译与标签是否语义对齐、上游权利及与其他译本重合均待核查，未并入 v0.9.1 |
| absinth_german_faithfulness | Judge 候选 | 德语摘要句的人工一致性标注 | Apache-2.0（数据卡及仓库许可） | 不包含原始新闻文章；卡片说明部分测试文章与训练/验证共享。不能直接做有材料核对，未并入 v0.9.1 |

直接发布方来源包括 FEVER 的五个 JSONL split、SciFact 的 data.tar.gz，以及 HumanEval、MBPP sanitized、IFEval 和 MGSM 的上游文件。它们不依赖 Hugging Face 镜像，文件来源和摘要记录在各自的 SOURCE.json。

## 2. 下载与版本

- Hugging Face 数据集的仓库、固定 revision、文件选择和许可备注在 [configs/data/sources.json](../configs/data/sources.json)。
- CNN/DailyMail 1.0.0 的固定修订和许可备注在 [configs/data/additional_sources_v0_7.json](../configs/data/additional_sources_v0_7.json)；实际完成的文件范围见服务器子集的 SOURCE.json，完整下载中断后可重试。
- 新下载的 VitaminC、HaluEval 镜像及两个德语来源的版本与许可备注见 [configs/data/weak_function_sources_v0_8.json](../configs/data/weak_function_sources_v0_8.json)。
- 直接发布方数据在 [configs/data/direct_sources.json](../configs/data/direct_sources.json)。
- 可重复下载入口为 [download_datasets.py](../scripts/download_datasets.py) 和 [download_official_datasets.py](../scripts/download_official_datasets.py)。镜像只用于传输，清单仍指向原始仓库或发布方地址。
- 每个已完成数据目录的 SOURCE.json 记录来源、revision、选择的文件、总字节数和 SHA-256。失败或中断的下载不会被写成完成状态。

### 新来源交叉检查

[新来源自动审核](../outputs/data_audits/weak_sources_v0_8/audit.json)记录了行数、标签、分组和文件摘要。HaluEval 的 10,000 条摘要候选中，有 204 条文章与 CNN/DailyMail 原始测试文章规范化后完全相同；另有 9,784 条至少命中从文章开头、中间或结尾抽取的 13 词片段。后者是文本重合线索，不能单凭命中断言全文相同；这批摘要没有纳入 v0.9.1。

HaluEval 对话中抽查到来源标为正确的回复引入材料未提供的信息，因此 v0.9.1 排除全部对话对。问答对要求来源标为正确的答案完整出现在材料中、另一个完整回复未逐字出现，并额外排除一组材料不足以比较的问答；字面出现仍不保证答案确实回答了问题，字面不出现也不证明错误。只有通过条件并完成来源分组隔离的问答候选进入 v0.9.1。

Absinth 的测试与训练共享 21 个文章 ID，与验证共享 1 个；它本身没有附带原始文章。德语 RAGTruth 译本的标注区间边界检查未发现越界，但不能据此断言翻译后的语义与标注匹配。这些来源保持在 `data/raw/`，等待原文、分组、标注和权利核查。VitaminC 已按来源分组隔离后进入当前版本，具体数量见[数据方案](../docs/protocols/data_schema_v0_1.md)。

## 3. 许可分级

### A：数据卡许可清楚且允许改编

Dolly、OpenAssistant、SNLI、SQuAD、GSM8K、Aya 等可作为首批训练或构造数据的候选，但仍需按其署名、ShareAlike 或 Apache/MIT 条款保存说明。

### B：允许研究改编，但有限制或来源混合

Alpaca、ANLI、SciFact、C-Eval 等含非商业或 ShareAlike 条件；NuminaMath、UltraChat、UltraFeedback、MMLU、TyDiQA 等还需核对派生来源。它们可用于课题研究，但不应在没有逐来源审查时宣称可以任意商业发布。

### C：逐记录或历史来源核查

CommitPackFT 的每条记录包含来源仓库的许可证字段，可能出现未知、弱互惠或其他条件；Wikitext、Wikipedia、FEVER 和 Belebele 也有来源级条款。未经筛选时只作为原始研究材料，不直接打包发布。

CommitPackFT Python 已依据记录中的指定许可字段，筛出 **50,237 条**记录，保存在服务器 `data/processed/commitpackft_python_permissive/`。筛选入口为 [filter_commitpack_licenses.py](../scripts/filter_commitpack_licenses.py)，输出目录的 SOURCE.json 记录来源和输出 SHA-256、保留的许可字段以及逐类数量。名单包含 MIT、Apache-2.0、BSD、Artistic-2.0 等，各有自己的条款。这只是基于声明字段的初筛，不保证仓库和文件层面的许可证真实、完整或覆盖所有引入的代码；发布或其他使用前仍需核查来源。

MGSM 上游文件随附的 LICENSE 为 CC BY 4.0，而另一个 Hugging Face 数据卡的元数据写 CC BY-SA 4.0；当前下载的是上游文件，两个发布版本之间的标注差异尚需进一步核查。

## 待补充的候选

- [HotpotQA distractor](https://huggingface.co/datasets/hotpotqa/hotpot_qa)：适合多跳证据和干扰鲁棒性；数据卡标 CC BY-SA 4.0，尚未完成下载。需保留 Wikipedia 来源和验证集边界。
- SQuAD 2.0 的发布方文件也已加入配置，但当前服务器到发布地址的吞吐不足，未将不完整文件计入已下载清单；可稍后按配置重试。

## 4. 数据处理建议

1. 训练、验证和测试按数据源、文档或题目族分组，避免同一声明的扰动、同一篇文章的段落或同一代码提交跨 split。
2. Judge 的程序扰动保存原样本 ID、变换类型、目标关系和生成器版本；抽样人工检查语义是否真的改变或保持。
3. Choose 数据保存候选顺序的原始版本，并单独生成顺序扰动评测；不要只保留已排序的展示结果。
4. Change 数据同时保存原文件、补丁、预期终态和验证信息；代码记录需按源仓库许可证筛选。
5. 每个派生数据集保存上游 ID、revision、变换脚本版本、许可证链和删除规则，不能只留下一个新的 JSONL。

