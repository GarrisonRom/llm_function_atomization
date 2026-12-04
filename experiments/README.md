# 实验索引

目录编号反映创建顺序，并非统一的执行顺序。现有实验代码保留其路径和版本，以便追溯配置与输出；运行中的队列锁定了部分代码和配置的哈希。

## 已有实验

| 子目录 | 内容与入口 |
| --- | --- |
| [02_adapter_baselines](02_adapter_baselines/protocol.md) | 四功能的 Prompt、Skill 和微调比较；[首轮试点](02_adapter_baselines/pilot_report_v0_1.md)、[NLFT/AI 反馈/组合试点](02_adapter_baselines/pilot_ai_feedback_report_v0_1.md) |
| [03_scale_up](03_scale_up/README.md) | 扩大训练和评测的历史记录，包含数据合同、不同方法的结果和限制；代码按 `build_`、`train_`、`eval_`、`audit_`、`run_`、`summarize_` 等前缀区分 |
| [04_a1_functional_loss](04_a1_functional_loss/) | A1/F0/F1 等损失、多种子训练和 SCM 局部干预；方案及证据边界见[改进 SFT 与 SCM 方案](../docs/research/improved_sft_experimental_plan_v0_1.md)第 14、15 节 |
| [05_research_reset](05_research_reset/) | 评价、LoRA 位置和梯度机制的受控研究；最近一轮见[受控功能梯度报告](../docs/research/controlled_function_gradient_results_v0_1.md)，包含数据构造、梯度矩阵、单步生成和 token 边界复核 |
| [06_functional_skill_composition](06_functional_skill_composition/protocol_v0_1.md) | 功能 Adapter、指导提示与带公开检查的 Skill 的六条件组合实验；运行状态以服务器队列为准 |
| [07_neuron_channel_gradient](07_neuron_channel_gradient/) | 参数与通道相关的历史探索 |
| [08_span_parameter_direction](08_span_parameter_direction/) | 参数方向相关的历史探索 |
| [09_functional_process](09_functional_process/) | 过程与激活干预的历史探索；其信号不同于真实 SFT 在线参数梯度 |
| [10_online_sft_token_gradients](10_online_sft_token_gradients/) | 真实 SFT 在线逐 token 梯度采集及无监督 span 分析；状态和限制见[当前方案](../docs/research/functional_process_structure_protocol_20261119.md)第 11–14 节 |
| [11_paper_pipeline](11_paper_pipeline/) | 论文流程与评分校准；DeepSeek 的[完整评价流程与字段解释](../docs/research/20261126_DeepSeek评价流程细节与字段解释.md)、[完成及一致性报告](../docs/research/20261126_DeepSeek五条件开发校准完成报告.md)、[统一评价政策](../docs/research/20261126_DeepSeek统一评价政策.md) |

最新补充：16 条真实自然任务的 SFT 梯度采集和边界惩罚敏感性检查已经完成，数据来源、示例和证据边界见[本轮记录](../docs/research/natural_sft_gradient_pilot_20261119.md)。

按用户要求，还用已保存梯度完成了每个 span 5～15 个模型 token 的重新切分；配置、实例和惩罚敏感性见[长度约束记录](../docs/research/natural_sft_gradient_pilot_20261119.md#按要求将-span-限制为-515-token)。

同源材料配对梯度观察属于历史探索，见[配对梯度实验方案](05_research_reset/matched_gradient_observation_v1_1/README.md)；当前研究不要求每份材料强制生成四种功能任务。

### A1 / SCM 常用代码

| 目的 | 代码与配置 |
| --- | --- |
| 配对数据及审核 | `04_a1_functional_loss/build_scaled_pairs_v0_1.py`、`audit_scaled_pairs_v0_1.py`；`configs/training/a1_scaled_pairs_v0_1.json` |
| 多种子训练与评测 | `04_a1_functional_loss/train_scaled_v0_1.py`、`evaluate_scaled_v0_1.py`、`summarize_scaled_v0_1.py`；`configs/training/a1_scaled_experiment_v0_1.json` |
| 局部干预 | `04_a1_functional_loss/run_scm_local_v0_2.py`、`run_scm_expansion_v0_1.py`、`aggregate_scm_expansion_v0_1.py`；对应 `configs/training/a1_scm_*` |
| 运行状态 | 服务器项目根目录执行 `python scripts/experiment_status.py`；此脚本只读取状态和干预记录，不启动或修改实验 |

代码路径相对于本目录；`configs/` 和 `scripts/` 相对于项目根目录。不要重启运行中的队列或改写已有输出；具体输入及先决条件以对应配置和代码为准。

## 预留方向

| 子目录 | 实验方向 |
| --- | --- |
| 01_judge_self_supervision | 对结构、数值、否定、因果、指代和证据等进行扰动，研究数据构造及 Judge 训练 |
| 03_cross_transfer | 研究操作间迁移、共享 comparator、遗忘和相互干扰 |
| 04_grounding_ablation | 研究外置知识、证据对齐、缺失或冲突证据及弃答 |
| 05_robustness_efficiency | 研究顺序与证据扰动、验证结果、可靠性、计算和存储成本 |

实验应记录问题、假设、变量、基线、数据版本、评测合同和结果摘要；原始日志及检查点存放在服务器 `outputs/experiments/`。比较时应明确资源预算、任务配置、采样次数和统计口径。对于 pass^k，需事先写明具体定义，避免与 pass@k 混用。
