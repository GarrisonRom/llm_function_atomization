# 同源数据上的普通 SFT 与训练动态 v1.1

## 当前运行

服务器按顺序运行四个单功能 Q+V LoRA 普通 SFT；用户允许与其他项目共享 GPU，单次训练 PyTorch 显存占用上限 45%。普通训练完成后，依次进行三个检查点的梯度复测、功能片段与随机片段加权训练、Base／Prompt／Skill／SFT 及组合的开发回答比较、参考答案 PPL 和同材料的指令改写对照；前一阶段失败时停止。最终测试集不参与这一轮选择。

- 训练队列状态：`outputs/experiments/research_reset_v0_1/matched_training_v1_1/ordinary/queue/status.json`
- 后续任务总状态：`outputs/experiments/research_reset_v0_1/matched_training_v1_1/downstream_waiter_v2_status.json`
- 检查点观察状态：`outputs/experiments/research_reset_v0_1/matched_training_v1_1/dynamic_probes/queue/status.json`
- 片段干预状态：`outputs/experiments/research_reset_v0_1/matched_training_v1_1/span_interventions_v1_1/queue/status.json`
- 开发回答比较状态：`outputs/experiments/research_reset_v0_1/matched_training_v1_1/evaluation_queue/status.json`
- PPL 等待及计算状态：`outputs/experiments/research_reset_v0_1/matched_training_v1_1/reference_ppl_waiter_status.json`、`reference_ppl_queue/status.json`
- 指令改写对照状态：`outputs/experiments/research_reset_v0_1/matched_training_v1_1/reworded_waiter_v1_1_status.json`、`reworded_evaluation_queue_v1_1/status.json`
- 训练日志汇总与盲审队列状态：`outputs/experiments/research_reset_v0_1/matched_training_v1_1/telemetry_waiter_v1_1_status.json`、`blind_review_waiter_v1_1_status.json`

状态文件、运行产物、Adapter 和完整训练数据在服务器；本地保留代码、配置、数据清单和说明。不要把计划中的结果当作已完成结果。

## 脚本入口

| 文件 | 作用 |
| --- | --- |
| [prepare.py](prepare.py) | 固定训练和开发视图，按来源层平衡已知 Judge／Choose 标签联动。 |
| [train_ordinary.py](train_ordinary.py) | 训练一个功能的普通 SFT，记录真实训练梯度、裁剪和 AdamW 更新。 |
| [audit_training_telemetry.py](audit_training_telemetry.py) | 对完成的训练核查日志、锚点和 CountSketch 误差。 |
| [analyze_training_telemetry.py](analyze_training_telemetry.py) | 汇总各功能真实梯度、裁剪和实际更新的描述性统计。 |
| [queue_ordinary.py](queue_ordinary.py) | 顺序训练四个功能并在每次完成后核查。 |
| [observe_checkpoints.py](observe_checkpoints.py) | 同一批分层材料在三个 Adapter 快照上重算完整回答及片段梯度。 |
| [analyze_checkpoints.py](analyze_checkpoints.py) | 校准投影并汇总训练阶段、功能和片段梯度。 |
| [queue_dynamic_probes.py](queue_dynamic_probes.py) | 顺序执行检查点观察及分析。 |
| [prepare_span_masks.py](prepare_span_masks.py) | 对训练数据预先固定功能片段和同 token 数的随机对照片段。 |
| [train_span_weighted.py](train_span_weighted.py) | 训练单个功能片段或随机片段加权对照。 |
| [queue_span_interventions.py](queue_span_interventions.py) | 顺序训练并核对两类片段干预。 |
| [generate_candidates.py](generate_candidates.py) | 生成 Base、Prompt、Skill 和 SFT 及其组合的开发回答，记录成本。 |
| [queue_evaluation.py](queue_evaluation.py) | 调用分项评分和同题配对比较。 |
| [evaluate_reference_ppl.py](evaluate_reference_ppl.py) | 对同一开发参考在各条件下计算逐题 NLL 与分层 PPL。 |
| [queue_reference_ppl.py](queue_reference_ppl.py) | 在回答比较完成后等待足够显存并计算参考 PPL。 |
| [queue_reworded_evaluation.py](queue_reworded_evaluation.py) | 在同一道开发题上替换动作措辞，比较不同条件及原、改写视图。 |
| [build_blind_review.py](build_blind_review.py) | 回答生成后准备不显示方法名的分层人工审核队列。 |

训练合同、日志口径及局限见[普通 SFT 协议](../../../docs/protocols/matched_ordinary_training_v1_1.md)，另有[参考 PPL 协议](../../../docs/protocols/matched_reference_ppl_v1_1.md)、[指令改写协议](../../../docs/protocols/matched_development_rewording_v1_1.md)与[盲审协议](../../../docs/protocols/matched_answer_blind_review_v1_1.md)。PPL 是参考文本的可预测性，不能代表正确或像人；分项评价不能自动确认自然语言理由的语义正确。改写只检验熟悉任务合同下的措辞敏感性，数据模板和人工审核问题仍在。片段条件目前只覆盖 Judge、Choose、Change，Produce 沿用普通 SFT Adapter。
