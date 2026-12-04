# 扩大版四功能训练与评估

> 本文按批次保留历史合同、实验观察和当时的时间戳，不是实时进度页面。最新队列请在服务器运行 `python scripts/experiment_status.py`；该命令覆盖目前的 A1/SCM 队列，较早的扩大实验可使用本文原有的状态入口。不同批次的评测集、训练预算和监督条件需分别核对。

## 本轮合同

- 目标：以同一小底座，在四类功能上比较 Prompt、Skill、SFT、DPO、NLFT 移植和可验证奖励强化训练。
- 输入：v0.10.2 清单指向的 v0.9.1、v0.10.1 训练及验证候选；规则或来源标签为参考，不视为人工复核结果。
- 输出：冻结的数据视图、每个条件的 Adapter、日志、逐样本预测、来源及语言分组指标。已存在的输出目录不得覆盖。
- 划分：训练仅使用 candidate_train；方法实现和诊断使用 candidate_validation；最终测试方案固定后才读取项目 final_test。
- 主要比较：完整多任务 SFT 与 Prompt / Skill；同一候选对上的 SFT / DPO；相同 NLFT 候选记录上的 SFT / NLFT；同一起点和输入上的继续 SFT / 规则奖励 REINFORCE。
- 保护条件：来源哈希不符、已知分组跨划分、缺少必要文件或非有限损失时停止；验证和测试参考不得作为推理提示或训练数据。
- 核查例：数学题输入只能输出数字，错数在程序参考下不得作为胜者；代码修复需要通过公开及隐藏 I/O；表格核对需同时给标签、字段、值及说明，说明语义另行人工评估。
- 边界例：文本过长、来源格式不完整或无法提供唯一编辑位置时排除并记录；某语言未达到配额时如实报告，不能把其余样本当作该语言。

## 数据和方法

数据按来源、功能、语言和难度形式分层，项目生成的表格、代码和跨语言替换均有可编程合同；SQuAD、TyDi QA、GSM8K、ANLI、SciFact、ARC、MMLU、C-Eval 和 HaluEval 以其记录的来源答案或标签为暂定参考。各来源的许可和质量仍需独立核查。Judge 的 ANLI 逐项理由来自原标注，来源标签与理由本身可能冲突；自动指标只检查标签和说明是否存在，不能判断解释是否正确。

自动偏好对的差例来自规则扰动或其他选项，DPO 不代表人类偏好；NLFT 的反馈由模型候选与程序核查生成，并非人工或 LLM 批评。规则奖励强化训练是 REINFORCE 流程，不是 RLHF。NLFT 是针对 Qwen3 的探索性移植，尚未与官方 LLaMA 代码做逐 token 数值等价核验。

不同任务的评估合同与难度不同，不能直接把各任务总分当成同一尺度。最终测试分数仍受自动参考质量、数据模板和模型预训练污染影响；已知组隔离不能证明完全独立。

## 运行进度与暂时观察（2026-11-15 15:13，北京时间）

服务器正在串行执行扩大实验。四个功能的完整 SFT Adapter 已训练，四类的十个预声明验证条件、Judge→Choose 组合、本地 AI 判断和奖励诊断已完成；截至 2026-11-15 15:35（北京时间），第一版冻结测试的 Produce 各条件以及 Judge 的原模型、原模型加 Skill、SFT 条件已完成，其余 Judge 条件正在运行。共享 Adapter 对照及更大规模 v0.2 训练尚未开始，均处于等待队列。断开连接后重新启动时保留了中断的日志，并复用已完成的产物。

可在服务器项目根目录运行以下命令查看最新队列、完成的测试条件、权重下载和 GPU 占用；状态文件与日志保存在各实验的 `run_control_v0_1` 或 `run_control_v0_2` 目录中。

```bash
/root/miniconda3/bin/python experiments/03_scale_up/read_all_experiment_status_v0_1.py
```

固定训练视图共 27,071 条：Produce 6,900、Judge 7,055、Choose 7,800、Change 5,316。四类完整 SFT 各训练两轮；其余方法的规模不同，NLFT 对照每类使用 512 条模型回答，DPO 对照每类使用 1,200 对自动构造候选，规则奖励强化每类使用 512 个训练输入、每题采样 4 次。它们不属于同等数据或计算预算。

### Produce 的开发集初步结果

下表分别展示同一 400 条验证样本中的 100 道英文数学题和 300 道从材料抽取答案的题；数据来源及逐语言指标见 [Produce 指标目录](../../outputs/experiments/scale_four_operations_v0_1/evaluation/produce/)。

| 方法 | 数学题 | 材料答案抽取 |
| --- | ---: | ---: |
| 原模型 + Prompt | 0/100 | 126/300 |
| 原模型 + Skill | 76/100 | 104/300 |
| 完整数据 SFT | 21/100 | 212/300 |
| 完整数据 SFT + Skill | 21/100 | 206/300 |
| 同候选记录 SFT / NLFT 移植 | 16/100 / 3/100 | 161/300 / 109/300 |
| 同偏好对胜者 SFT / DPO | 19/100 / 0/100 | 156/300 / 76/300 |
| 同一起点继续 SFT / 规则奖励强化 | 21/100 / 22/100 | 211/300 / 212/300 |

原模型 + Skill 在 100 道数学题上每题调用两次模型：先生成推理，再在格式检查失败后要求只返回答案；完整 SFT 的数学题通常一次调用。原模型直接 Prompt 的 0/100 是严格要求仅返回数字的结果，并不表示回答完全没有推理。NLFT 和 DPO 的训练样本仅覆盖本轮 Produce 的数学子任务，而表格还展示了材料答案抽取，后者用于观察迁移与潜在遗忘。原模型、Skill 和微调的数据、推理 token、训练和设计成本不同。以上均是一次种子、未经独立人类复核的开发集观察，不能推断正式测试结果。

### Produce 的部分冻结测试结果

第一版 Produce 测试的全部 11 个条件已完成，其他功能仍在执行。下表把 2,076 个样本分为 599 个数字答案题和 1,477 个材料抽取题，数字为严格输出格式与自动参考共同判定的通过数。各条件的训练样本量和计算量不同：

| 条件 | 数字答案 | 材料抽取 | 模型调用 |
| --- | ---: | ---: | ---: |
| 原模型 + Prompt | 0/599 | 607/1,477 | 2,076 |
| 原模型 + Skill | 386/599 | 543/1,477 | 3,024 |
| 完整数据 SFT | 97/599 | 928/1,477 | 2,076 |
| 完整数据 SFT + Skill | 110/599 | 914/1,477 | 2,106 |

原模型数字答案的严格零分与未按要求只返回数字有关，不能直接解释为所有数学推理错误；原模型 Skill 包含检查及最多一次重试，训练和推理成本不可忽略。上述结果体现两个具体子任务的不同表现，不能据此认定某种方法在全部 Produce 任务上最好。每个条件的总体、子任务、语言、调用量与原始指标哈希见[部分测试汇总](../../outputs/experiments/scale_four_operations_v0_1/partial_produce_final_aggregates_v0_1.json)，包括其余 DPO、NLFT 和奖励训练条件。项目测试参考曾被助手抽样查看，不能称为从未接触的盲测；自动参考和自然语言质量仍需要独立复核。

### 可执行程序与 Judge 格式诊断

确定性程序直接从输入计算结果，在验证集中分别完成了合成表格核对 160/160、表格约束选择 160/160、多语种精确替换 207/207，模型调用次数为零；其他题不在这一程序对照的适用范围。见 [程序对照指标](../../outputs/experiments/scale_four_operations_v0_1/program_only/candidate_validation/metrics.json)。这些结果不代表开放式推理或一般文本修改可以由同一程序完成。

Judge 原模型在严格输出合同下 0/279 整题通过；检查发现部分回答使用带表头及空格的 Markdown 表格。另行宽松解析后，889 个待核查项目中有 546 行可解析、111 个标签与暂定参考一致；该诊断不改变严格分数，不能判断解释是否正确。完整 SFT 的严格结果为 201/279，但评分只检查标签、引用及解释是否存在，不能证明解释语义正确。见 [宽松诊断](../../outputs/experiments/scale_four_operations_v0_1/judge_relaxed_diagnostic/candidate_validation/base/metrics.json)。

另按固定哈希抽样，Codex 在不看标准答案的情况下检查了 12 条数学训练回答和 12 条合成表格 Judge 训练回答，并留下逐项依据；这两组各与程序判定一致 12/12。它们是小样本助手核查，不是人类复核，也不代表自然语言证据判断总体质量。记录见 [训练回答盲查](../../outputs/experiments/scale_four_operations_v0_1/codex_blind_audit/)。

此外，按固定哈希选取 8 条 ANLI 验证题，对完整 SFT 的 17 个逐项判断先盲看回复和材料，再对照来源标签。11 项模型标签与来源一致，其中 9 项的解释被 Codex 认为不充分、有歧义或有错误；例如一项关于新生儿姓名的判断标签与来源一致，但理由把姐姐误说成婴儿。另有来源标签与 Codex 根据材料的判断存在分歧，需要人工裁决。这是小样本、单模型、开发集上的助手审阅，不是人类审核，也不能据此估计总体错误率。[逐项依据](../../outputs/experiments/scale_four_operations_v0_1/codex_blind_audit/judge_anli_dev_sft_v0_1/codex_findings.json)和[事后对照](../../outputs/experiments/scale_four_operations_v0_1/codex_blind_audit/judge_anli_dev_sft_v0_1/reference_comparison.json)分开保存。

### Judge 与 Choose 的补充开发集结果

下表为严格输出合同下的整题自动通过数，列内任务和参考相同；其中 Judge 表格是合成数据，ANLI 和 SciFact 的解释质量并未通过人工语义复核。方法之间样本量、训练来源和计算成本并不完全相同，具体的匹配关系见上文“数据和方法”。

| 方法 | Judge 合成表格 | Judge ANLI | Judge SciFact | Choose 合成表格 | Choose 其余选择题 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原模型 + Prompt | 0/160 | 0/100 | 0/19 | 0/160 | 100/400 |
| 原模型 + Skill | 0/160 | 0/100 | 0/19 | 0/160 | 185/400 |
| 完整数据 SFT | 159/160 | 37/100 | 5/19 | 156/160 | 296/400 |
| 同候选记录 SFT / NLFT 移植 | 126/160 / 159/160 | 18/100 / 28/100 | 2/19 / 6/19 | 127/160 / 143/160 | 270/400 / 275/400 |
| 同偏好对胜者 SFT / DPO | 157/160 / 0/160 | 23/100 / 0/100 | 5/19 / 0/19 | 116/160 / 0/160 | 279/400 / 225/400 |
| 同一起点继续 SFT / 规则奖励强化 | 159/160 / 159/160 | 36/100 / 35/100 | 4/19 / 4/19 | 157/160 / 156/160 | 294/400 / 294/400 |

Judge 冻结测试的部分条件已完成：1,216 条中有 1,200 条合成表格、6 条 ANLI 和 10 条 SciFact。SFT 在三组上的严格自动通过数分别为 1,188/1,200、1/6 和 1/10；整体 1,190/1,216 被合成表格主导，自然文本两组太小，不能由此判断开放文本核对的可靠性。当前严格评分对表格和 ANLI 的自然语言解释只检查其非空，不能证明解释依据正确。原模型与原模型加 Skill 的整题严格通过数均为零；宽松逐项解析分别能读出 1,659 和 4,141 项，其中标签与暂定参考一致分别为 59 和 1,142 项，后者的引用与暂定参考一致 6 项。逐项宽松结果与整题严格通过数不是同一指标，也不代表人类审查。各组计数、来源指标哈希和局限见[部分 Judge 测试汇总](../../outputs/experiments/scale_four_operations_v0_1/partial_judge_final_aggregates_v0_1.json)。

原模型 Judge 的严格零分受输出格式影响，不能解释为所有判断均错误；宽松解析结果见前节。Choose 中的其余选择题包含 ARC、MMLU、HaluEval 和 C-Eval，各 100 条，可能同时测到知识记忆，不能直接等同于通用选择能力。HaluEval 在本项目转换时筛选了参考回答逐字出现在材料中、另一回答未逐字出现的样本；验证集的 100 条均可用“选择唯一完整出现在材料中的候选”这一纯字符串规则答对，固定选第一项则为 58/100。完整 SFT 的 HaluEval 100/100 因此不能单独证明语义选择能力，也不能仅凭此断言模型实际使用了该规则。见[文字匹配诊断](../../outputs/experiments/scale_four_operations_v0_1/halueval_overlap_audit_v0_1.json)和[位置分布](../../outputs/experiments/scale_four_operations_v0_1/choice_position_audit_v0_1.json)。分组指标及逐条预测保存在 [Judge](../../outputs/experiments/scale_four_operations_v0_1/evaluation/judge/) 和 [Choose](../../outputs/experiments/scale_four_operations_v0_1/evaluation/choose/) 目录。

对 160 道合成表格 Judge 题的 640 个逐项解释做了事后模板核对：完整 SFT 的 639 项解释符合可识别模板且其中的字段和数值与表格及声明一致，1 项不一致；NLFT 移植版为 640 项一致。匹配 SFT 为 560 项一致、79 项不一致、1 项使用其他表达而无法按模板判断。这里的“一致”只指解释中的字段和值，不保证判断标签正确。该检查只认识两种固定英文解释，且数据是合成表格；无法据此推断开放文本解释可靠，也不改变原定分数。每项原始声明、证据与解释见[逐项诊断](../../outputs/experiments/scale_four_operations_v0_1/table_rationale_diagnostic_v0_1/item_diagnostics.jsonl)。

规则奖励强化每题采样四个回答；Produce、Judge、Choose、Change 分别只有 145/512、9/512、11/512、0/512 个输入组出现不同奖励。Change 的训练没有奖励差异，训练后的 112 个 Adapter 张量与起始 SFT 完全相同；不能将该结果当作有梯度更新后的强化训练效果。其他类别的稀疏信号也不能据此推断强化方法普遍无效。见[权重与配对诊断](../../outputs/experiments/scale_four_operations_v0_1/no_signal_composition_diagnostic_v0_1.json)。以上均是单种子开发集观察。

在 160 条合成表格选择题上，直接 Choose + Skill 有 156 条通过输入规则核查，模型调用 166 次；先 Judge 再 Choose + Skill 有 107 条通过，调用 373 次。逐题配对中，50 条从通过变为待核查，1 条从待核查变为通过。该组合把经程序核查的 Judge 文本加入选择提示，选择检查也由输入表格规则计算；这是一种固定流程及狭窄任务的结果，不能概括所有装配方式。详细结果见[组合指标](../../outputs/experiments/scale_four_operations_v0_1/skill_composition/metrics.json)。

**2026-11-18 状态更新：**[扩大版 Judge→Choose 对照](expanded_skill_composition_protocol_v0_1.json)已完成。原始 1,200 条合成表格候选中，排除 299 条已知来源组重合后，在 901 条开发题上比较直接 Choose Skill 与 Judge→Choose 组合：严格自动代理通过分别为 **887/901** 和 **884/901**；模型生成次数分别为 **915** 和 **1,819**，输入 token 分别为 **190,090** 和 **539,250**，输出 token 分别为 **4,562** 和 **125,618**。配对差值为组合减直接约 **−0.33 个百分点**，不能证明两种流程等效。该组是事后扩展的单种子开发验证，输入派生的程序检查器会计算表格决策，解释语义未独立人工核查，程序通过不等于普遍正确。服务器结果位于 `outputs/experiments/expanded_skill_composition_v0_1/paired_candidate_validation_v0_1.json` 和 `skill_composition/metrics.json`；[数据审计](../../outputs/experiments/expanded_skill_composition_v0_1/data/independent_audit_v0_1.json)记录来源组和构造规则检查。这是双专家流程，与正在进行的 Adapter＋Skill 六条件实验不同。

对现有 Skill 的首次回答和检查后重试进行了逐题配对。以原模型加 Skill 为例，Produce 的 400 题首次通过 101 题、重试后通过 180 题；其中 100 道数学题的首次答案因严格数字格式均未通过，重试后 76 道通过。Judge 的 279 题均触发重试，严格合同下首次和重试后均为 0 题通过。Choose 从 121/560 增至 185/560，Change 从 114/367 增至 127/367。两次回答均使用 Skill 指导语，分数使用同一个自动参考；这不是与无 Skill 提示的直接对比。完整分组、重试次数和逐题变化见 [Skill 重试诊断](../../outputs/experiments/scale_four_operations_v0_1/skill_retry_diagnostic_v0_1/metrics.json)。

Change 的同候选对胜者 SFT 与 DPO 在 367 条验证任务上的严格合同通过数分别为 331 和 2。事后诊断发现，DPO 的 160 道代码题虽然严格得分为 0，但其中 123 条回答包含唯一代码块，提取后有 95 段通过现有公开及隐藏 I/O 检查；其余 207 条精确替换题严格通过 2 条。额外提取是对输出形式的诊断，不改变预先规定的分数；这些有限测试也不能证明代码普遍正确。该结果只对应一组 DPO 配置和种子，不能泛化为所有 DPO 训练。见 [Change DPO 诊断](../../outputs/experiments/scale_four_operations_v0_1/change_dpo_output_diagnostic_v0_1.json)。

Change 的 512 条 NLFT 候选中，程序判定 507 条通过，只有 5 条未通过，且这 5 条均为精确替换子任务。该分布意味着本次 Change 的错误反馈很少，尤其不能据此充分检验代码修改上的错误反馈作用。

为研究这一问题，另建[事后补充对照](balanced_synthetic_nlft_protocol_v0_1.json)：每类从训练候选中确定性选择 1,024 个不同输入，每个输入生成一条来源参考回答和一条程序判错的合成回答，总计每类 2,048 条回答记录。匹配 SFT 会对每题的参考重复训练两次；NLFT 移植会使用正确和错误记录及程序模板反馈。每类的记录、哈希和子任务数量见[补充数据清单](../../outputs/experiments/balanced_synthetic_nlft_v0_1/manifest.json)，复核结果见[程序核查](../../outputs/experiments/balanced_synthetic_nlft_v0_1/independent_audit_v0_2.json)。该组训练已排在现有 GPU 队列之后，尚未运行。

这些负例是合成的，不代表自然模型错误或人工反馈；这是一项在开发集发现反馈稀疏后提出的补充实验，仅在既有验证集上作探索，不使用本项目原有最终测试集。训练信息和计算量并不相同，数据构建耗时未记录；后续需要新保留测试集验证方法选择。

另已排队 [SFT 后继续 DPO 的补充对照](continued_dpo_protocol_v0_1.json)：每类以较大版完整 SFT Adapter 为相同起点，分别用同一批 4,000 对自动候选继续做 SFT 和 DPO；DPO 使用独立、冻结的 SFT 参考模型。小型 CPU 模型的检查覆盖了初始概率一致、策略梯度更新和参考模型不更新；完整模型训练尚未运行。该补充方案在已有开发结果后提出，只使用开发集评估，不能用现有项目测试集作为其独立验证。

### NLFT 实现核对

基于固定的作者代码和本项目 Qwen 移植版，在 CPU 上用四组人工构造的 logits、标签及隐藏状态比较损失，记录见 [NLFT 损失核对](../../outputs/experiments/scale_four_operations_v0_1/nlft_objective_tensor_audit_v0_1.json)。核对定位了两处具体差异：

1. 作者代码对错误回答的负对数似然使用 `base` 标签与 `wrap` 概率；移植版使用与 `wrap` 概率对应的 `wrap` 标签。两种提示长度不同时，标签所在位置不同。人工张量例子中两种写法产生不同损失，这并不能估计实际 Qwen 训练中的差异大小。
2. 对正确回答，作者代码从 `wrap` 分支取概率计算额外损失；移植版使用 `base` 分支。移植版的两路提示内容相同，但训练时的 LoRA dropout 可能使概率不同。

错误回答的另一项 token 损失在本次人工张量例子中一致。日志中的梯度差异是将两路 logits 当作独立张量比较，并非模型参数梯度的等价性结论。该核对没有运行真实 Qwen 前向，也没有证明任何写法更好；现有训练结果仍应称为 **Qwen 移植版 NLFT**，不能标为作者原始实现的直接复现。

为评估差异的影响，已准备[按作者代码计算损失的 Qwen 补充对照](nlft_upstream_objective_protocol_v0_1.json)，与现有移植目标及同一组合成反馈数据比较。运行配置单独保存在[`nlft_author_style_qwen_v0_1.json`](../../configs/training/nlft_author_style_qwen_v0_1.json)：它锁定主训练配置哈希，并指定 Qwen 的 AutoModel 加载、LoRA 层、训练轮数及作者阈值，不改动主实验配置或其数据哈希。Qwen 适配封装复用固定版本作者代码中的损失函数；原训练器依赖 LLaMA 专用类，所以这属于作者目标函数移植到 Qwen，不是原训练器原封不动运行。封装在四组 CPU 人工张量上的损失及 logits 梯度与抽取的原代码一致，见[封装核对](../../outputs/experiments/nlft_upstream_objective_qwen_v0_1/tensor_wrapper_audit_v0_1.json)；这不是模型参数级端到端等价验证。四类训练仍排在 AI 反馈补充实验之后；若作者代码计算出现非有限损失或梯度，任务会停止并保留中断产物。

**结果元数据更正（2026-11-16）：** 均衡实验训练期间的一版共享训练脚本把部分 `result.json` 的 `notes` 误写成使用作者损失函数。这一文字未参与训练：`balanced_synthetic_nlft_v0_1` 中的 `nlft_auto` 实际调用早期 Qwen 移植版，`nlft_matched_sft` 实际使用 SFT；作者损失仅由 `nlft_upstream_objective_qwen_v0_1` 的入口注入。已修正后续运行的说明，保留原结果文件及哈希以维护溯源。

### 本地 AI 反馈的诊断

四类各抽取 512 条训练回答，本地 Qwen 在看到来源参考后判断对错，并保存了原始判断和理由。下表的“规则判错”是程序或来源参考下的结果，尚未全面经过人工复核。

| 功能 | 规则判错 | AI 找到的规则错误 | AI 把规则错误判为正确 | 可用偏好对 |
| --- | ---: | ---: | ---: | ---: |
| Produce | 394 | 262 | 132 | 262 |
| Judge | 7 | 0 | 7 | 0 |
| Choose | 8 | 4 | 4 | 4 |
| Change | 5 | 0 | 5 | 0 |

Produce 的奖励头通过原有门槛并完成 AI 奖励训练；其 100 道数学验证题与同起点继续 SFT 均为 21/100。Judge、Choose 和 Change 的偏好对不足，未训练 AI 奖励策略。原有奖励门槛主要检查已被 AI 标错的候选，不能发现全部漏判；因此 Produce 通过该门槛也不能证明判断可靠。原始结果见 [AI 判断目录](../../outputs/experiments/scale_four_operations_v0_1/)中的 `local_ai_judge_*` 和 `local_ai_reward_*`。

另一个[合成候选 AI 反馈补充协议](balanced_synthetic_ai_feedback_protocol_v0_1.json)已排在合成 NLFT 对照之后，每类拟判断 1,024 个来源答案和 1,024 个规则判错的合成答案。奖励训练前先检查格式解析率、与规则的一致率、错误召回率及错误精确率；未通过即记录并跳过。通过也不证明理由正确或等同人类偏好。该补充实验尚未运行，且只使用既有开发集作探索，不使用项目原有最终测试集。

还已排队一个 [Qwen3-8B 判断器对照](strong_ai_feedback_protocol_v0_1.json)：先判断上述每类 512 条实际模型回答，与 1.7B 判断器按相同回答逐条比较；再判断每类 2,048 条合成候选，门槛通过后才尝试用其判断训练 1.7B 策略。8B 权重已按固定版本完成下载和哈希核对，配置、分词器及权重索引的 CPU 结构检查通过，见[下载清单](../../models/base/qwen3_8b_download_control_v0_1/manifest.json)和[结构检查](../../models/base/qwen3_8b_download_control_v0_1/checkpoint_structure_audit_v0_1.json)；尚未进行模型前向或 GPU 推理，须等待前序 GPU 作业完成。两个判断器同属 Qwen 模型族，不能预设 8B 一定更好，也不能当作独立人工判断；自然回答中的错误很少，相关召回率会有较大不确定性。

人工复核抽样已准备 200 条，每类 50 条；这是分层样本，不是总体错误率估计。[盲审任务](../../outputs/experiments/scale_four_operations_v0_1/human_review_sample_v0_1/blind_queue.jsonl)和含程序及 AI 结果的对照文件分开保存，人工复核数目前为零。

### 更大训练视图与队列

独立的 v0.2 训练视图包含 73,428 条：Produce 23,469、Judge 14,255、Choose 25,500、Change 10,204；它包含上一版 27,071 条训练记录，四类验证文件与上一版逐字节一致。配额未满足的来源和语言见 [数据清单](../../outputs/experiments/scale_four_operations_v0_2/data/manifest.json)。四类各已准备 4,000 对自动候选，非人工偏好，见 [候选对清单](../../outputs/experiments/scale_four_operations_v0_2/pair_data/manifest.json)。

对 16,000 对候选执行了 CPU 分词预检：使用实际训练器分别编码胜选与落选回答，并核对编号、来源记录及哈希，四类均无异常；正常、达到上限、超限、重复及文件哈希变化的检查分支已在隔离样例中核验。结果见[分词预检记录](../../outputs/experiments/scale_four_operations_v0_2/pair_data/tokenization_preflight_v0_1.json)。该检查不验证偏好语义正确性，也不证明 GPU 训练一定完成。

进一步用实际 SFT 训练器的分词函数检查了 73,428 条训练记录和 1,606 条验证记录：输入与目标长度、训练标签掩码、结束符、记录编号、数据源字段及清单哈希均符合已实现的检查，训练与验证的已知来源组和样本编号无交集，见 [SFT 输入预检](../../outputs/experiments/scale_four_operations_v0_2/data/sft_tokenization_preflight_v0_1.json) 和 [检查脚本](audit_larger_sft_tokenization_v0_1.py)。这不是对样本语义、许可或显存使用的全面审核，也不能说明模型训练已经完成；项目测试数据不在该检查范围内。

训练语言并不均衡：Judge 和 Choose 的 v0.2 训练记录全部为英文；Produce 包含英文及 10 种其他语言，Change 的非英文部分目前只是精确替换。中文 C-Eval 只出现在 Choose 验证集，不能把该训练视图描述成四类功能均有中文或多语训练。候选池中另有 9,524 条中文年份修改和 348 条中文回复偏好记录，但未经本轮合同转换或纳入 v0.2，数量也不等于独立题目数，见[多语训练候选清点](../../outputs/experiments/scale_four_operations_v0_2/multilingual_candidate_inventory_v0_1.json)。Judge 的 14,255 条中 10,000 条为合成表格、55 条为 SciFact；结果需分子任务报告。

检查了 22,094 条项目测试参考的分组标识，与较大训练和验证视图的已知分组重叠为零。脚本逐行解析完整参考记录，但只取用样本和分组标识，没有输出或分析答案内容；该检查不能排除未知语义重复、翻译重复或预训练污染，见 [分组核查](../../outputs/experiments/scale_four_operations_v0_2/data/test_group_audit_v0_2.json)。

较大实验尚未开始：当前安排为第一版主实验完成后立即运行 v0.2，然后运行共享 Adapter、跨功能 SFT 和无重试的同指导语 Prompt 对照。v0.2 计划每类使用 4,000 对候选、2,048 条模型回答以及 1,024 个规则奖励训练输入；这些方法使用的任务子集和额外计算仍有差别。AI 反馈使用本地 Qwen，对照来源参考，只有奖励诊断达到预设门槛才会继续训练；其结果不能称作人工反馈。计划及各项限制见 [v0.2 实验协议](larger_scale_protocol_v0_3.json)。

为了减少彼此独立的对照因前序实验异常而一起中断，合成 AI 反馈即使失败，满足数据和已完成的平衡 NLFT 对照等前提时，作者式 NLFT 仍会尝试执行；作者式 NLFT 即使失败，满足较大版模型和判断器等前提时，8B 判断器对照仍会尝试执行。失败状态和旧日志保留，缺少真实输入或通过门槛的奖励不会被绕过。替换的仅是这两项尚在等待的调度进程，训练代码、数据与评测协议未改变；独立成功和失败分支已用临时 CPU 场景检查。对应实现及替换记录见 [调度脚本](failure_isolation_v0_1/) 和各实验的 `run_control_v0_1`。

### 已预先规定的后续运行

- 完成已排队的合成候选 AI 判断，并根据错误识别和奖励诊断门槛决定是否运行 AI 反馈强化。它不是人类反馈 RLHF。
- 测试协议固定后评估各条件；测试参考此前已被助手抽样查看，因此不能称为从未接触的盲测。已知组隔离也不能排除预训练污染。
- 另用四类训练样本的并集训练一个共享 Adapter，与四个独立 Adapter 比较相同样本和轮次下的表现、总训练开销及存储；缺少随机分组和领域分组对照，不能单凭此比较证明四分法最优。
- 补充严格与宽松 Judge 诊断、逐样本配对比较，以及确定性程序和模型在相同适用样本上的对照。
