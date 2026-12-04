# 底座模型与功能化微调方法

更新日期：2026-11-14。本文是可执行的候选方案，质量和成本结论仍须通过本项目实验获得。

## 1. 当前服务器

| 项目 | 已读取的信息 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5090，32,607 MiB 显存，计算能力 12.0 |
| Python | /root/miniconda3/bin/python，3.12.3 |
| 已安装 | PyTorch 2.8.0+cu128、Transformers 4.57.6、PEFT 0.21.2、bitsandbytes 0.50.2、huggingface_hub 0.36.2 |
| GPU 支持 | PyTorch 报告 CUDA 可用，编译架构包含 sm_120 |
| 读数据所需 | 当前基础环境未检测到 datasets、pyarrow、pandas；Parquet 数据需要后续安装相应读取依赖 |

以上是环境信息，不代表模型加载、量化或训练已经验证成功。显存使用还受上下文长度、批大小、量化方式和实现影响，不能只根据模型参数量保证训练可行。

## 2. 优先考虑的底座

建议先围绕同一家族控制变量，后续再引入其他架构测试结论的泛化。下列许可和版本据发布方模型卡及仓库记录整理，使用时以固定版本的许可证为准。

| 候选 | 发布方标注 | 阶段与作用 | 建议 |
| --- | --- | --- | --- |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Apache-2.0；约 0.6B | 预训练和后训练后的模型，小尺寸参照 | 考察底座缩小时各操作和接地能力的变化 |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Apache-2.0；约 1.7B | 已后训练的指令模型 | 首轮共享起点，便于与提示基线比较 |
| [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) | Apache-2.0；约 1.7B | 预训练底座 | 同规模对照，观察现有后训练对功能适配的影响 |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | Apache-2.0；约 4B | 同家族较大对照 | 在预算允许时补充，未列入首批下载 |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | Apache-2.0；约 2B | 较新、带视觉编码器的模型 | 可做后续架构对照；依赖版本和训练工具兼容性需单独核对 |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Apache-2.0；约 3B | 不同家族的后训练模型 | 后续用来检查结果是否仅对 Qwen 系列成立 |

首批权重配置在 [base_models.json](../configs/models/base_models.json)，目标存储在服务器的 models/base。各目录的 SOURCE.json 记录固定修订和校验值，下载状态以该文件为准。模型权重不进入 Git。

Qwen3 非 Base 版本已接受后训练，并非只含读取和接地能力的“纯薄底座”；以它作为工程起点不等于证明了底座的最小必要能力。Qwen3 支持思考和非思考模式，模型卡说明默认启用思考模式；应固定聊天模板、思考开关和生成预算，以免把模式差异误当作 Adapter 增益。

同系列不同规模也不是严格同一模型：预训练数据和细节可能不同。跨规模结果需要连同模型卡与条件一起报告。

## 3. 可直接借鉴的微调和装配算法

| 方法 | 作用 | 在本课题中的位置与限制 |
| --- | --- | --- |
| 提示与结构化输出 | 不更新参数，只调整输入、标签和输出格式 | 各任务必须有的低成本起点，不等同于训练出的功能模块 |
| Skill 工作流 | 按需提供可复用的任务说明，可能包含脚本和工具 | 功能实现基线；记录说明、调用步骤和全部工具成本，也可与 Adapter 组合 |
| LoRA [M1] | 冻结主要底座权重，训练低秩更新 | 一种待评估的 Adapter 训练方法；先与原模型提示、通用 Adapter 和可行的全量微调比较，再研究功能拆分与装配 |
| QLoRA [M2] | 量化冻结底座并训练 LoRA 参数 | 显存不足或更大模型时使用；训练速度、量化损失和硬件支持要实测 |
| 任务监督微调 | 使用输入、目标输出及合同训练模型 | Produce 生成文本；Judge 预测关系和依据；Choose 输出选择或排序；Change 生成受约束变更 |
| NLFT [M11] | 利用回答正确性、参考答案和自然语言判断调整 token 级训练信号 | 可与 LoRA 组合，作为 SFT 的并列候选；论文主要验证英文数学推理，本项目不同功能、输出合同和跨领域任务的效果与实现兼容性尚待验证 |
| 成对排序与偏好学习 [M3、M4] | 从候选对和偏好信号学习排序或偏好 | 用于 Choose 或比较器；偏好标签不能自动等同于事实真值 |
| 强化微调与 GRPO [M10] | 使用奖励反馈更新模型；GRPO 利用同题多次采样的组内相对奖励 | 可探索有标签的 Judge/Choose 或可验证的修改；奖励规则可能不完整，需与提示、Skill、监督微调和等预算继续训练对照 |
| DoRA [M5] | 将权重幅度与方向分解后作参数高效适配 | 可作为 LoRA 的后续对照；需报告额外参数和计算量 |
| AdapterFusion、LoraHub [M6、M7] | 组合多个已经训练的任务模块 | 可研究装配，模块融合或路由仍需测量干扰、额外延迟和正确性 |
| BADIT [M9] | 论文提出以 LoRA 专家分解能力并减轻多任务干扰 | 值得作为相近工作或条件允许时的对照；2026 年预印本，尚未在本项目复现 |
| 程序验证与约束解码 | 使用格式、规则、diff 或执行结果检查输出 | 可作为 Change 和其他任务的外部验证器；验证覆盖不全时不能保证正确 |

这些方法解决的是参数适配、目标训练或系统装配中的不同部分，没有一种现成算法自动发现并证明四个功能原子。

## 4. 对应四类操作的候选训练目标

1. **Produce：** 以指令和参考资料为输入，对目标文本做监督微调；保留通用提示与通用 Adapter 作为基线。
2. **Judge：** 将声明、证据、关系标签和可核对的证据位置组织成训练合同。FactCC 已使用规则变换构造弱监督数据；新扰动须抽样核对，避免把变换模板当成真值。输出“不足以判断”并测量校准与证据定位。
3. **Choose：** 以候选集、约束和正确选择/排序为合同。比较直接选择、成对排序，以及 Judge 或共享 comparator 打分后由外部规则选择；偏好学习适用于有可解释偏好标签的情形。
4. **Change：** 输入原始对象、指令和保护约束，输出变更或补丁；训练后同时检查要求是否满足和未授权区域是否被改动。工具调用应区分只读和会改变状态的操作。

这些是研究方案，不代表已有训练代码或结果。尤其要避免把同源改写或扰动样本分散到训练和测试中。

## 5. 先检验适配，再检验拆分与装配

Adapter 及 LoRA 是研究对象，不能假定训练后一定优于原模型或其他方法。候选比较分为三层，先对任务和单模块做比较，再决定是否值得进入多模块装配：

| 层次 | 候选对照 | 回答的问题 |
| --- | --- | --- |
| 单任务实现 | 同一底座加提示、Skill、LoRA + SFT、LoRA + NLFT、LoRA + DPO、可验证奖励下的强化微调、LoRA 加 Skill，以及资源允许时的全量微调 | 是否需要训练？训练目标、Skill 或其组合在质量和完整成本上有何差异？ |
| 分组方式 | 一个混合任务 LoRA、四类独立 LoRA、Judge/Choose 合并组、按领域或随机分组 | 提升是否来自功能划分，而不是仅来自更多训练数据或任意分组？ |
| 系统装配 | 提示和 Skill 流程、通用 Adapter 流程、功能 Adapter 路由或装配 | 在实际路由、检索、验证和切换开销下，整个任务是否得到改善？ |

其中 1.7B 后训练模型可作为共同起点；0.6B 和 1.7B Base 可以进一步研究尺度与既有后训练的影响。资源不足时，全量微调应标为未开展的对照，不能因此推断 LoRA 优于全量微调。

比较应报告任务质量、提示和 Skill 设计投入、推理 token 与工具调用、训练 token、训练时间、峰值显存、Adapter 总存储、切换开销和结果波动；不同方案难以同时匹配所有资源，需说明各自预算与取舍。如果 Adapter 比提示或 Skill 基线更差、效果相近，或只在部分操作上有收益，这些均是有价值的可能结果。未观察到显著差异并不自动证明两者等效；等效主张需要预先设定实际可接受差距，并检查差异的置信区间。

具体的比较、预算和负面结果解释见 [Adapter 研究方案](../experiments/02_adapter_baselines/protocol.md)。当前尚无本项目的实验结果。

## 6. 功能训练方法的文献比较

检索与核对日期：2026-11-14。这是面向项目问题的定向检索，并非系统综述。以下区分原论文实验和项目推论。这里的功能是跨内容的生成、核对、选择和修改；核对 LLM 回答只是 Judge 的一个可能任务。不同论文的任务、底座、数据和算力不同，不能直接比较跨论文分数。

| 功能及文献 | 论文实际比较及结果 | 对本项目的边界 |
| --- | --- | --- |
| **Produce：DPO 论文** [M4] | 摘要等任务比较 Prompt、SFT、对偏好胜者做 SFT、DPO 和奖励模型 + PPO；论文报告其设置下 DPO 在摘要和对话质量上与 PPO 相当或更好。摘要、对话主要以 GPT-4 判定胜率，另有人类一致性研究。 | 偏好质量与事实正确性并不相同；论文不是针对本项目小模型和四功能的实验。 |
| **Produce 与代码生成：DPO/PPO 比较** [M13] | APPS 代码生成表 7 比较 SFT、迭代 DPO 和 PPO；Code Llama 7B 的入门题 pass@5 分别为 30.0%、20.9%、29.4%，而 34B 对应 38.6%、34.2%、44.4%。表 3 显示未经关键调节的 PPO 也可能退步。 | 该任务是从题目生成代码，不能充当局部代码修复的直接证据。结论依赖规模、训练配置和评测预算；PPO 的奖励来自代码测试，不应称为人工反馈。 |
| **数学推理及选择题：ReFT** [M12] | 用 SFT 预热后进行在线 PPO，比较 SFT 与在线/离线自训练，训练题目相同但采样和训练计算不同。附录 D 还报告 DPO/IPO 的初步尝试；不是所有方法均完成同等深度调参。MathQA 选择题中发现答案选项正确但推理错误仍可获得奖励。 | 数学选择题可为 Choose 提供局部参考；它也是推理生成任务，不能代表所有候选筛选。标准答案奖励不足以验证解释或依据。 |
| **Change 的相近任务：SCoRe** [M14] | 数学与代码回答的自我纠错中，对比多种离线 SFT 和多轮在线 RL；论文在所用模型及设置中报告后者改善纠错，并分析 SFT 的分布错配和不修改等问题。 | 纠正自己生成的回答与按要求局部修改外部对象相近，但不等于通用文本编辑、受约束补丁或状态更新。未直接比较本项目的 Skill。 |
| **Judge 的任务先例：FactCC** [M15] | 用程序变换构造弱监督数据，训练基于 BERT 的摘要与来源一致性判断，并学习证据片段定位。 | 这是“对象与材料关系”的核对任务，并非只能评价 LLM 回答；该工作没有比较 SFT、DPO 和 RL，也不是生成式 Adapter 实验。程序标签仍需核查。 |
| **Choose 的任务先例：多语言重排** [M16] | 论文摘要描述对排序任务先做 SFT，再利用任务相关推理偏好进行 DPO，并报告模型与检索基线的比较。 | 目前只核对了会议页面题录和摘要，尚未核对正文中 SFT 与 DPO 的单独消融；不能据此宣称 DPO 超过 SFT。 |
| **NLFT 与 SFT** [M11] | 原论文主要研究 Llama 3 8B 上的 GSM8K；作者后续说明 SFT 基线问题并报告补充比较：50 条、10 轮时 SFT 56.10%、NLFT 62.55%；800 条、3 轮时分别为 65.80%、67.80%。 | 属于作者补充报告，非本项目实验；未证明跨功能优势，也不能仅凭一次报告认定统计显著。NLFT 对额外回答和自然语言反馈的成本需计入。 |
| **SFT 的输出多样性** [M17] | 论文研究标准交叉熵 SFT 的输出多样性问题，提出 GEM，并在论文的聊天与代码生成等设置中与标准交叉熵对照，报告可保持相近下游表现并提高生成多样性及多次采样表现。 | 支持研究 SFT 是否使有用多样性下降；多样不一定正确，也不说明 SFT 只能产生训练集中唯一的一种输出，更不证明 GEM 对全部功能或当前底座最优。 |

因此，**目前没有证据能预先确定 SFT、DPO、NLFT 或 RL 是四类功能的统一最优方法**。SFT 是需要认真优化的对照，且可有多个正确参考；DPO 适合研究有可靠相对偏好的候选对；可验证奖励的 RL 适合探索奖励覆盖较充分的任务，但要检查奖励漏洞。DPO 原论文的偏好可来自人工；规则或模型生成的偏好也可以使用，但需记录和核查来源。若 SFT 胜出，或 Prompt/Skill 更有效，都应如实报告。

这些论文中的任何一项都没有直接证明“四类操作 + 四个 Adapter”优于其他架构。需要以相同底座、任务合同、领域划分和验证机会做本项目实验，分别报告匹配数据来源与匹配完整预算两种视角。详见 [比较方案](../experiments/02_adapter_baselines/protocol.md)。

## 7. 主要参考

- **[M1]** Hu et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- **[M2]** Dettmers et al. (2023). [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
- **[M3]** Burges et al. (2005). [Learning to Rank Using Gradient Descent](https://doi.org/10.1145/1102351.1102363).
- **[M4]** Rafailov et al. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290).
- **[M5]** Liu et al. (2024). [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353).
- **[M6]** Pfeiffer et al. (2021). [AdapterFusion: Non-Destructive Task Composition for Transfer Learning](https://aclanthology.org/2021.eacl-main.39/).
- **[M7]** Huang et al. (2023). [LoraHub: Efficient Cross-Task Generalization via Dynamic LoRA Composition](https://arxiv.org/abs/2307.13269).
- **[M8]** Zhang et al. (2024). [Small Language Models Need Strong Verifiers to Self-Correct Reasoning](https://aclanthology.org/2024.findings-acl.924/).
- **[M9]** Wang et al. (2026). [Decomposing the Basic Abilities of Large Language Models](https://arxiv.org/abs/2605.05676). arXiv 预印本。
- **[M10]** Shao et al. (2024). [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). 提出 GRPO；论文的数学推理结果不直接证明本项目的跨领域功能收益。
- **[M11]** Liu et al. (2024). [Natural Language Fine-Tuning](https://arxiv.org/abs/2412.20382). 方法、原论文范围和作者后续对 SFT 基线的说明见 [NLFT 调研](nlft_assessment.md)。
- **[M12]** Luong et al. (2024). [ReFT: Reasoning with Reinforced Fine-Tuning](https://aclanthology.org/2024.acl-long.410/). ACL 2024；比较见第 4 节，DPO/IPO 的初步尝试见[论文附录 D](https://arxiv.org/html/2401.08967)。
- **[M13]** Xu et al. (2024). [Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study](https://arxiv.org/abs/2404.10719). 代码任务的不同规模结果和 PPO 消融分别见论文表 7、表 3；预印本。
- **[M14]** Kumar et al. (2024). [Training Language Models to Self-Correct via Reinforcement Learning](https://arxiv.org/abs/2409.12917). 自我纠错与离线 SFT 的比较见第 4—6 节；预印本。
- **[M15]** Kryściński et al. (2020). [Evaluating the Factual Consistency of Abstractive Text Summarization](https://aclanthology.org/2020.emnlp-main.750/). EMNLP 2020；FactCC 是核对任务先例，不是 SFT/DPO/RL 比较。
- **[M16]** Yu and Adelani (2025). [Training of LLM-Based List-Wise Multilingual Reranker](https://aclanthology.org/2025.mrl-main.42/). MRL 2025；当前只据摘要确认 SFT 后使用 DPO，单项消融待核原文。
- **[M17]** Li et al. (2024/2025). [Preserving Diversity in Supervised Fine-Tuning of Large Language Models](https://arxiv.org/abs/2408.16673). 对交叉熵和 GEM 的实验集中在 3B—70B 模型、论文指定任务及采样设置；预印本。

Qwen 和 SmolLM 的能力描述属于发布方模型卡中的信息，需要在本项目的中文、操作合同和资源设置下重新评估。

## 8. 输出评分与证据核对的相关研究（2026-11-17）

这是针对本项目“输出含有判断与理由，但格式不匹配导致整题判零”的定向检索，不是系统综述。下面将原论文或官方评分器的做法与本项目的建议分开；这些方法也不能直接证明新解析器可靠。

| 原始来源 | 论文或官方代码中的做法 | 对本项目的启发及边界 |
| --- | --- | --- |
| Zhou et al., [IFEval](https://arxiv.org/html/2311.07911)，第 2.2、3 节；[官方评分代码](https://github.com/google-research/google-research/blob/master/instruction_following_eval/evaluation_lib.py) | 对可验证指令分别报告 prompt-level、instruction-level 的 strict 和 loose accuracy。loose 使用原文及去除 Markdown 字体标记、首行、末行的组合；论文明确指出这样可能减少假阴性，也可能引入假阳性。 | 可同时报告严格合同、保守归一化和逐项指标。但 IFEval 对首尾行的处理不能直接照搬到本项目，否则可能删除真实判断或矛盾内容。 |
| Rajpurkar et al., [SQuAD 2.0](https://arxiv.org/abs/1806.03822)；[官方评分代码](https://github.com/rajpurkar/SQuAD-explorer/blob/master/evaluate-v2.0.py) | 英文问答的答案评分有明确的标准化：大小写、标点、英文冠词及空白；同时计算 exact match 与 token F1。 | 同一原始输出可以按公开的规则计算多个互补指标。英文 QA 的删标点或删冠词规则不适合直接用于代码、数字符号、多语文本和严格输出合同。 |
| Thorne et al., [FEVER](https://aclanthology.org/N18-1074/)；[评分器](https://github.com/sheffieldnlp/fever-scorer/blob/master/src/fever/scorer.py) | 分别考虑声明标签和证据。严格计分对支持或反驳要求标签正确，且预测中包含至少一组完整金标准证据；证据不足类的严格分不要求检索证据。还报告证据精度和召回。 | Judge 应分开看结论、引用和联合结果；多个可接受证据集及“证据不足”的规则需按数据集定义。FEVER 的证据组包含关系与本项目 SciFact 当前精确集合匹配并不完全相同，不能混称同一指标。 |
| Min et al., [FActScore](https://aclanthology.org/2023.emnlp-main.741/)；[实现](https://github.com/shmsw25/FActScore) | 将长回答拆为原子事实，核查它们是否得到知识来源支持，以细粒度事实支持情况评估事实精度，并考虑过短回答问题。 | 较长 Judge 回答可拆成逐项结论与事实依据再核查；“引用存在”或“理由不为空”不等于理由支持结论。原子拆分、证据库和自动判断自身也可能出错。 |
| Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685)，第 3 节 | 分析 LLM 裁判的位置、篇幅和自我偏好等偏差，并与人类评价比较；对于两回答比较，论文提出交换顺序，只有两次一致才宣布胜出的一种保守方案。 | 有语义依据的自然语言解释可引入 LLM 辅助复核，但需盲态人工抽样、交换候选顺序、报告不一致及费用；强模型判断不等于人工真值，也不自动可靠。 |

### 8.1 本项目当前评分器的具体限制

现行 [`lines()`](../experiments/03_scale_up/eval_scale_v0_1.py) 在任一行不能完整匹配、或者项目 ID 重复时返回空解析；例如多一个 `ITEM|LABEL|RATIONALE` 表头就可能导致所有项目都没有被解析。`anli_judge` 的整题代理通过需要格式合格且所有标签正确；理由通过非空格式限制，但没有验证解释是否真正得到材料支持。`table_judge` 核对标签及引用字段／数值，非空解释仍不保证语义正确；`scifact_judge` 使用当前标注证据集合的精确匹配。各子任务的合同与可检查范围不同，不能把所有 Judge 分数解释成统一的推理准确率。

### 8.2 分层评价合同：开发集探索版已实施

下列条目是完整评价的目标。2026-11-17 已完成其中保守解析、逐项开发集重评分和匿名复核队列；自然语言理由的独立人工审核、评分误差估计和新留出来源确认尚未完成。实际实现和结果见[研究重置方案](../docs/research/evaluation_method_reset_v0_1.md)与[开发集复核结果](../docs/research/development_reassessment_results_v0_1.md)。

1. **保留原始输出和原严格分。** 记录生成是否截断、原始格式是否完全满足部署合同；每个评分器要有版本和输入摘要。若应用要求机器可直接读取，格式成功率本身仍然重要。
2. **对同一输出另做保守解析。** 只处理预先列出的等价外观变化，例如已知固定表头、行末空格或分隔符两侧空格；保留原文、每次转换与无法解析原因。不得任意删除内容、猜测缺失标签、覆盖重复 ID、合并互相矛盾的结论或使用参考答案补全。解析协议先冻结后再统一处理所有方法。
3. **报告逐项和整题两种粒度。** 对参考中的每一项，记录成功解析、标签、引用及理由；缺项和无法解析在全样本指标中必须计入，并另报仅可解析项目的条件指标和分母。分别报告标签的类别混淆与 macro-F1、每项正确率、整题全对率、超出参考的额外项目及其处理。不要把只能解析的简单样本当成全部样本。
4. **分开检查依据。** 对结构化表格可自动核查字段和数值；对文献证据分别记录存在性、允许证据组的匹配、精度/召回和结论是否受支持；自然语言理由可增加语义评估，但不得将非空或关键词命中视为证据正确。报告证据不足类的单独规则。
5. **盲态抽样人工复核评分器。** 按方法、功能子任务、语言、格式成功/失败和模型分歧等预先分层，并记录抽样概率；评分者看同一输入和原始回答但不看方法身份，必要时双人独立标注并处理分歧。统计严格／归一化解析相对于人工的假通过、假拒绝和不确定案例；样本量按期望精度与预算预先规划。抽样复核不能替代隔离的新测试集。
6. **控制开发与最终评价。** 保存旧分数；在开发集制定和冻结新评分协议，再统一重算已保存的各方法回答并披露变更，不能只挑有利方法。基于开发集做的修订仍是探索；最终测试在方法及评分合同冻结后使用新的隔离来源。绝不把测试答案、证据或人工评价泄漏到训练和 Skill 重试。

如需 LLM 辅助判断，可让其分别检查“标签是否得到材料支持”“引用是否有效”“理由是否真正支撑标签”；保存版本、提示、引用和理由，允许无法判断，并用人类复核估计错误率。模型裁判的变动也要与训练方法变化分开报告。
