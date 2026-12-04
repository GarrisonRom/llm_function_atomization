# AI 反馈、NLFT 移植与 Skill 组合试点

日期：2026-11-15。这里是选择任务上的小规模方法可行性试点：数据为英文合成表格，48 题验证集已被多次查看和用于探索，最终独立测试集未用于本轮。结论不能推广到四类功能或其他任务。

## 1. AI 反馈与人工复核

从上一轮选择任务的训练回答中，按固定规则选出 27 道题、每题两个回答。Codex 助手在不展示标准答案及规则奖励的条件下逐题检查，并写下表格字段、数值和约束依据。其判断结果为：19 题两回答中恰有一个正确，7 题两者均错，1 题两者均对；仅 19 题形成严格偏好。程序按输入表和任务规则复核后，与 AI 的 54 个对错判断一致，但二者可能共同误读任务要求，因此这不是独立人工审核。

人工复核时先查看[盲审队列](../../outputs/experiments/pilot_ai_feedback_v0_1/human_review_queue_v0_1.jsonl)，填写每个回答的对错、偏好和具体证据；完成后再与 [AI 判断键](../../outputs/experiments/pilot_ai_feedback_v0_1/human_review_ai_key_v0_1.jsonl) 对照。当前人工字段仍待填写。相关依据见 [AI 判断](../../outputs/experiments/pilot_ai_feedback_v0_1/judgments_codex_v0_1.jsonl)及 [AI 判断补充](../../outputs/experiments/pilot_ai_feedback_v0_1/judgments_missing_codex_v0_1.jsonl)。

## 2. 官方 NLFT 与 Qwen3 移植

官方 [Julia-LiuJ/NLFT](https://github.com/Julia-LiuJ/NLFT) 的固定提交为 ef88576ac685c2ecd12f7471985340bc08180832；来源、源码和 Apache-2.0 许可证保存在[官方代码目录](../../related_work/sources/nlft_official_ef88576a/SOURCE.json)。官方实现面向 LLaMA，本项目的[训练脚本](pilot_nlft_train_v0_2.py)是 Qwen3/PEFT 的探索性移植，不是直接运行未经改动的官方训练脚本。移植改变了模型接口、对话模板、LoRA 配置、聚类粒度、训练日程等；原代码在相关前向计算中使用 base 标签，本实现为对应的 wrap logits 使用 wrap 标签。尚未做逐 token 数值等价核对。

**对首版结果的更正：** 首版复用了整题判断依据，有 2 条错误回答的反馈包含标准答案完整字符串，反馈提示也没有准确贴合官方的错误回答条件。首版 NLFT 的 11/48 只保留为流程诊断，不能作为有效的方法比较。

第二版由 Codex 为 33 个错误回答逐条撰写针对回答的批评，另有 21 个正确回答，共 54 条记录、27 道训练题。更新的提示更贴近官方“根据判断生成包含所述缺陷的错误回答”的条件；标准答案作为单独的条件输入。检查发现，33 条新批评中没有出现完整标准答案字符串，但这不能排除通过表格证据间接泄露答案；反馈仍需人工复核。[反馈审计](../../outputs/experiments/pilot_ai_feedback_v0_1/nlft_feedback_audit_v0_2.json)保留了来源和哈希。

### 同训练记录及更新步数的 SFT 对照

Qwen3-1.7B 上，SFT 和 NLFT 移植版使用相同的 54 条记录顺序、底座、LoRA 配置、种子、两轮训练及 28 次优化器更新。SFT 针对每条记录学习标准答案，因此同一题的标准答案会出现两次；NLFT 另外使用模型回答与 AI 批评。二者输入的信息和计算量仍不相同。

这里的 Qwen3 移植采用 LoRA，也就是用 NLFT 式损失更新 Adapter；比较结果不能将“NLFT 训练目标”和“Adapter 承载方式”视为相互排斥的方法。

在相同 48 题选择验证集、每次生成最多 384 token 的条件下：

| 方法 | 严格完成 | 模型生成次数 | 输入 / 输出 token |
| --- | ---: | ---: | ---: |
| 匹配记录的 SFT | 9/48 | 48 | 9,097 / 280 |
| 匹配记录的 SFT + Skill | 13/48 | 83 | 19,413 / 515 |
| NLFT 移植版 v2 | 13/48 | 48 | 9,097 / 262 |
| NLFT 移植版 v2 + Skill | 11/48 | 85 | 19,811 / 426 |

评分要求选择和原因同时符合规则。SFT 和 NLFT 分别对 48 题中的 44 题、35 题输出弃答，实际应弃答为 20 题。单次种子、仅 27 道训练题和被反复查看的验证集，无法证明 NLFT 优于 SFT，也不能据此确定 Skill 的普遍收益。训练循环时间分别约 11.51 秒与 13.65 秒，不含候选生成、AI 反馈、加载与保存；两种方法的训练计算及全部数据准备成本未匹配。

为对照用户关心的免训练方案，同一底座、验证集和 384 token 上限的先前试点中：普通 Prompt 为 3/48，包含三个训练集示例的 few-shot Prompt 为 6/48，基础模型 + 简易 Skill 为 3/48，分别生成 48、48 和 95 次。Skill 包含额外步骤提示、按输入表计算正确决定的程序检查及最多一次重试，开销和可用工具与普通 Prompt 不同；以上结果仅反映当前提示、任务合同与设置。

## 3. 用 AI 反馈做的强化训练

19 对 AI 严格偏好中，15 对用于拟合冻结 Qwen3 特征上的线性奖励头，4 对留出；训练对准确 15/15，留出对准确 2/4。留出样本极少，当前没有足够证据证明奖励模型可靠。

从上一轮 256 题训练的 Choose SFT Adapter 出发，使用 AI 奖励头对在线采样回答打分，再通过 REINFORCE 更新：64 个训练输入、256 条采样回答、16 次优化器更新。首版奖励裁剪造成饱和；第二版使用组内归一化，64 组中 38 组的奖励有变化。该实验没有人工偏好，也没有 KL 约束。

| 共同起点及后续方法 | 严格完成 / 48 | 模型生成次数 |
| --- | ---: | ---: |
| 256 题 SFT 起点 | 29 | 48 |
| 其上继续 SFT，使用匹配的 64 个训练输入 | 31 | 48 |
| 其上继续 AI 奖励 REINFORCE v2 | 30 | 48 |
| REINFORCE v2 + Skill | 34 | 63 |

继续 SFT 和 AI 奖励 REINFORCE 使用同一起点、相同顺序的 64 个训练输入及 16 次更新。继续 SFT 使用参考答案，REINFORCE 额外采样并由奖励模型评分；两者训练信息和计算量不同。SFT 训练循环约 2.29 秒，REINFORCE 约 11.25 秒，不含模型加载及保存；REINFORCE 还需计算候选生成、AI 判断及奖励模型拟合等成本。

这是一项 **AI 反馈强化学习 RLAIF** 流程试点，尚不是人类反馈 RLHF。上述条件从 256 题 SFT Adapter 出发，不能与第 2 节只用 27 题的微调结果直接比较。31/48、30/48 与 29/48 的差异来自很小且反复使用的验证集；奖励模型样本太少、可能被策略利用，不能据此判断强化训练的稳定收益。RLHF 需要后续取得真实人工偏好、核查质量并重新训练或评估。

## 4. 注册表驱动的 Skill 组合

现有[简易注册表](../../src/assembly/skill_registry_v0_2.py)登记 Skill 指导语、输入输出合同、验证器名称和依赖关系。v0.3 [组合脚本](pilot_skill_composition_v0_3.py)读取注册表中的两个 Skill，按以下固定流程执行：

1. Judge Adapter + 核对 Skill 检查从表格派生的四条陈述及其字段证据。
2. Judge 前置检查通过后，把判断传给 Choose Adapter + 选择 Skill；前置检查失败则返回 needs_review，不再执行选择。
3. 选择结果接受程序规则检查，失败最多重试一次；最终未通过时返回 needs_review，不对外标记为已验证结果。

在同一批 24 道验证题上：

| 流程 | 通过验证且严格完成 | 待人工核查 | 模型生成次数 | 输入 / 输出 token |
| --- | ---: | ---: | ---: | ---: |
| Choose Adapter + 选择 Skill | 9/24 | 15 | 39 | 8,899 / 226 |
| Judge Skill → Choose Skill | 7/24 | 17 | 59 | 15,653 / 1,471 |

组合中 21/24 通过 Judge 前置检查，3 题提前转人工；其余还会经过选择检查。两个流程都使用选择程序验证器，该验证器可直接从输入表计算正确结果；前置 Judge 的验证依据也来自自动构造的表格事实，且当前四条派生陈述均为支持关系。故本试点只验证注册、切换、串联、重试及失败状态流程，尚未证明真实任务中的组合收益或安全性，也不是完整的动态路由和生产维护系统。

## 5. 文件、结果检查与下一步

- [NLFT 第二版训练记录](../../outputs/experiments/pilot_ai_feedback_v0_1/adapters/nlft_ai_critiques_v2/result.json)；[匹配 SFT 训练记录](../../outputs/experiments/pilot_ai_feedback_v0_1/adapters/sft_matched_nlft_v1/result.json)。
- [统一长度的 384 token 评估清单](../../outputs/experiments/pilot_ai_feedback_v0_1/evaluation_extended/choose/matched_run_manifest_v0_1.json)与对应目录保存逐样本预测；其评估脚本中的通用条件名 sft 和 sft_skill 表示普通提示或 Skill 工作流，具体 Adapter 由目录名区分。
- [Skill 组合指标](../../outputs/experiments/skill_composition_v0_3/metrics.json)及同目录逐样本记录保留 verified 和 needs_review 状态。模型权重和奖励头在服务器对应输出目录，本地保存脚本、数据、指标和日志。
- 已核对上述 384 token 条件使用相同 48 个验证样本 ID，指标与逐样本结果一致；训练记录的源数据哈希、更新步数一致。核对不能替代对任务规则和人工依据的独立审查。

下一步应在更丰富的 Produce、Judge、Choose、Change 任务和多语种长输出上扩充数据，独立人工复核 AI 判断和偏好，并比较同起点、相同调参机会及完整成本下的 Prompt、Skill、SFT、NLFT、DPO 和奖励训练。NLFT 移植需要进一步核对官方实现；只有方案确定后才应使用最终独立测试集。可插拔 Adapter 的动态路由、版本兼容、回退、安全隔离和维护仍待实现及评估。
