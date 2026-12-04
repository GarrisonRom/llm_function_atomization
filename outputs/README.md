# 运行产物与文档备份

| 子目录 | 内容 |
| --- | --- |
| runs | 运行日志及环境记录 |
| checkpoints | 训练检查点 |
| metrics | 原始评测结果及指标 |
| figures | 试验阶段图表 |
| experiments | 各批实验的控制状态、日志、预测、指标及检查点；按实验和版本分目录 |
| data_audits | 数据审核结果、抽样和复核队列 |
| document_archive | 整理前的文档备份，供追溯 |

实际运行产物默认不纳入 Git。**服务器** `/root/autodl-tmp/llm_function_atomization/outputs/` 是当前运行的主要位置；本机可能只有部分清单或历史快照，缺少文件不能视为实验失败或未运行。不要用本机旧文件覆盖服务器新结果。

截至整理时，当前队列状态分别位于 `experiments/a1_scm_local_intervention_v0_2/run_control/state.json`、`experiments/a1_scm_expansion_v0_1/run_control/state.json` 和 `experiments/a1_scaled_experiment_v0_1/run_control_v0_1/state.json`。在服务器项目根目录执行 `python scripts/experiment_status.py` 可读取这三个状态并汇总已记录的局部干预配对；具体口径见[脚本入口](../scripts/README.md)。

需要长期保存和分享的实验结论、配置或定稿图表，可在核对来源、结果和授权后整理至 experiments、docs 或 paper。整理前的本地文档备份在 `document_archive/reorganization_2026-11-16_before/`；远端备份见对应整理目录及清单。
