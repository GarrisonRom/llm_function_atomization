# Related Work 与研究资源

本目录按主题整理文献依据、数据来源与实验选型，侧重记录“论文实际证明了什么”和“本项目还需要验证什么”。

| 文档 | 内容 |
| --- | --- |
| [operation_partition_rationale.md](operation_partition_rationale.md) | 四元操作划分的依据、边界、竞争方案与验证设计 |
| [functional_specialists_and_neurons_20261118.md](functional_specialists_and_neurons_20261118.md) | 功能专家、神经元与梯度相关工作，以及 Prompt／Skill 对照和创新边界 |
| [datasets_catalog.md](datasets_catalog.md) | 数据集用途、下载位置、版本、许可及限制 |
| [base_models_and_adapters.md](base_models_and_adapters.md) | 候选底座、功能训练方法及 SFT、DPO、RL 等论文比较和局限 |
| [nlft_assessment.md](nlft_assessment.md) | NLFT 机制、论文与代码边界，以及本项目的数据和实验设计 |

## 使用原则

- 将原论文结果、对本项目的启发与尚未检验的假设区分记录。
- 记录原始论文或数据集的链接、版本和许可；镜像只作为下载通道。
- 数据集可下载并不代表所有用途均被允许。混合数据集还需要检查各来源的具体条件。
- 下载的数据通常存入项目的 `data/raw/`。本目录还保留 [NLFT 上游源码固定版本](sources/nlft_official_ef88576a/)供核对，来源、修订与许可证以该副本及 [NLFT 调研](nlft_assessment.md)为准；上游内容与本项目实现应区分。
