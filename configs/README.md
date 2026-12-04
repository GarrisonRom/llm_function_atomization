# 配置

| 子目录 | 内容 |
| --- | --- |
| data | 数据来源、采样与划分配置 |
| models | 底座、Adapter 和推理相关配置 |
| training | 训练及参数高效微调配置 |
| evaluation | 数据集、指标、验证器和扰动评测配置 |
| scenarios | 场景装配、操作顺序与资源配置 |

以后引入配置时，请同时记录版本、随机种子和必要的运行环境信息。访问令牌及其他私密信息通过环境或安全的本地配置管理，不放入版本库。

## 已有配置

- `data/sources.json` 记录 Hugging Face 数据集 revision、文件、用途和许可备注；`data/direct_sources.json` 记录 FEVER 与 SciFact 发布方文件。混合来源、逐记录许可及不完整的数据卡仍需继续核查。
- `models/base_models.json` 记录首批 Qwen3 0.6B、1.7B 后训练模型和 1.7B Base 的 revision、许可及用途；权重在 `models/base`，校验信息见各自的 `SOURCE.json`。
- `training/a1_pilot_v0_1.json` 和 `a1_pilot_addendum_v0_1.json` 记录 A1 早期试点；`a1_scaled_pairs_v0_1.json`、`a1_scaled_experiment_v0_1.json`、`a1_scaled_gradients_v0_1.json` 记录扩大配对、多种子训练和梯度诊断。
- `training/a1_scm_local_intervention_v0_1.json`、`a1_scm_local_intervention_v0_2.json` 和 `a1_scm_expansion_v0_1.json` 记录局部干预及扩充；原版和扩充队列有依赖哈希锁。不要在现有运行期间修改这些配置，后续方案另建版本。
- 一部分历史实验合同保留在 `experiments/03_scale_up/*protocol*.json`；其名称和相关入口见[实验索引](../experiments/README.md)。数据版本、配置、脚本和输出的哈希需一起核对，不能只凭文件名推断运行条件。

具体训练和评测代码见[脚本入口](../scripts/README.md)及[实验索引](../experiments/README.md)。大文件、检查点和当前输出主要保存在服务器，使用本机快照前应先核对是否同步。
