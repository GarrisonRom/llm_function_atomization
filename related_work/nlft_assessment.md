# NLFT 文献调研与本项目适用性

文献调研时间：2026-11-14。本文件区分论文和作者报告与本项目尚未检验的假设；项目后续已完成狭窄任务的 SFT 和 NLFT Qwen3 移植试点，见[后续试点报告](../experiments/02_adapter_baselines/pilot_ai_feedback_report_v0_1.md)。

## 1. 论文与具体机制

- 论文：Liu et al. (2024), [Natural Language Fine-Tuning](https://arxiv.org/abs/2412.20382)，方法见第 3 节；[论文 HTML](https://arxiv.org/html/2412.20382)。
- 代码及作者补充说明：[Julia-LiuJ/NLFT](https://github.com/Julia-LiuJ/NLFT)。

这里的 NLFT 指论文提出的具体算法，并非所有使用自然语言反馈的微调方法。它使用问题、标准答案、一个回答及其正确性；对于错误回答，还使用自然语言判断。论文的 self-study 设置由待训练模型生成回答，对错误回答调用 GPT-4o 取得自然语言判断。

对同一个回答的每个 token，论文在不同条件下计算其概率：问题本身、问题加标准答案；错误回答还使用问题加自然语言判断。它按启发式规则和阈值定位显著 token，以不同的权重构造损失，对正确和错误回答分别处理。概率变化能否准确对应真正错误是需要验证的假设；反馈本身也可能有误。

这是一种借助语言反馈进行 token 级训练的方法，不等同于“生成多个答案，强模型选一个后做 SFT”，也不是根据标量奖励做策略优化的 GRPO。原论文称可以直接进行 NLFT，无需预先进行 SFT 热启动。它仍依赖参考答案与反馈，不能视作不需要标注；任务更换后如何定义正确性和参考答案也必须另行设计。

## 2. 证据和限制

原论文的主要实验是英文数学推理 GSM8K、Llama 3 8B 底座，训练使用两张 A800；这些条件不等同于本项目候选的中文、跨领域四类功能任务与 Qwen3-1.7B。论文 Figure 8 报告其设置下 NLFT 每 epoch 平均耗时约为 SFT 的 3 倍，因此需要将条件概率计算、回答与反馈生成的开销纳入比较，不能仅根据论文声称的数据效率断言总成本更低。

作者在[官方仓库的补充说明](https://github.com/Julia-LiuJ/NLFT#supplementary-statement)回应原论文 SFT 基线异常低的问题，并报告采用 CoT 输出的补充对照：50 条数据、10 个 epoch 时，SFT 为 56.10%，NLFT 为 62.55%；800 条、3 个 epoch 时分别为 65.80% 和 67.80%。作者提示数据超过 800 条时可能无法与 SFT 拉开显著差距。这是作者报告的特定实验结果，不直接说明差异具有统计显著性，也不证明其他模型、任务或领域存在相同收益。

原论文将 NLFT 应用于较长推理回答。本项目的 Judge 包含多个候选子任务；[数据方案](../docs/protocols/data_schema_v0_1.md)中的回复证据核对是较丰富输出的示例，但这种输出不因此证明 NLFT 优于 SFT。讨论是否受材料支持必须单独核查；不同任务的输出和评测应分别定义。整体范围见 [研究路线](../docs/research/three_stage_plan.md)。

## 3. 代码与服务器边界

官方仓库提供 LoRA 训练脚本与专用于 LLaMA 的模型实现，示例使用 Llama 3 8B 和两张 GPU，依赖文件和脚本中指定了较早的 PyTorch / Transformers 版本。项目服务器此前记录为 RTX 5090、PyTorch 2.8.0+cu128、Transformers 4.57.6。现已固定[官方代码版本](sources/nlft_official_ef88576a/SOURCE.json)，并在 Qwen3 上完成一个探索性移植训练。损失核查发现早期移植版在错误回答的标签位置及正确回答的概率分支上与作者代码不同，见[实验记录](../experiments/03_scale_up/README.md#nlft-实现核对)。另有作者损失函数适配配置[`nlft_author_style_qwen_v0_1.json`](../configs/training/nlft_author_style_qwen_v0_1.json)：它从固定作者代码提取损失方法，通过 Qwen AutoModel 运行，并沿用作者参数阈值；四组人工张量对照已通过，但不代表真实 Qwen 前向和模型参数更新与官方 LLaMA 实现端到端等价。

截至 2026-11-16 09:04（北京时间），服务器的作者损失函数 Qwen 适配补充队列已完成，并生成四功能开发集汇总 `outputs/experiments/nlft_upstream_objective_qwen_v0_1/summary_candidate_validation_v0_1.json`；本机不一定同步了该汇总。这一批使用合成负例、单个训练种子和复用开发集，自动指标也不能验证自然语言理由的语义。它属于 Qwen 适配，不能称为官方 LLaMA 训练器的原样复现。较早移植的结果及数据见[试点报告](../experiments/02_adapter_baselines/pilot_ai_feedback_report_v0_1.md)。

## 4. 本项目的候选比较

1. 同底座的 Prompt 和 Skill 工作流；记录工作流中的提示、工具、调用和资源。
2. LoRA + SFT 与 LoRA + NLFT：尽可能匹配底座、LoRA 配置、任务划分、输出合同与调参机会。再做一组可使用同一候选生成及反馈来源的 SFT，训练目标只使用经核查的正确回答或修订答案，减少把额外反馈资源误归因于 NLFT 算法的风险。
3. 当奖励可靠时探索强化微调；若从 SFT 出发，比较同起点的继续 SFT，并报告额外采样和评分成本。NLFT 不必从 SFT 出发。
4. 按标签、领域、数据量、来源和多个训练种子报告质量及波动，也记录反馈质量、生成与审核成本、计算、显存、训练时间及推理成本。评价依据质量和其他能力退化；无法完全匹配的预算应写明。

初步数据关系见 [数据结构方案](../docs/protocols/data_schema_v0_1.md) 的 NLFT 小节：规范样本保留任务、参考、许可和分组；模型回答、判定及反馈使用独立关联记录。先分组划分，再准备训练回答与反馈，避免同源泄漏或将标准答案、反馈带入最终评测请求。

如果 NLFT 低于 SFT、Prompt 或 Skill，或者与它们的差异不稳定，也应完整报告。在不同任务和预算下选择方法，不把任何结果预设为结论。
