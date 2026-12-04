# 面向平民化模型族的大语言模型功能原子化与 Adapter 装配研究

**副标题：基于“生成—核对—选择—修改”四元操作框架**

Functional Atomization and Adapter Assembly for Democratized LLM Families: A Produce–Judge–Choose–Change Framework

本项目研究如何在资源受限的条件下组织和验证小语言模型的操作能力，并结合外置知识构建应用。**共享底座 + 功能 Adapter + 外置知识库**是待检验的候选架构；功能拆分、微调与装配是否有益，需要和 Prompt、Skill 及其他训练方法比较，不能预设 Adapter 或某种损失最好。

## 课题与当前论文的关系

本仓库包含一个三步课题和其中的第一篇论文。三步课题研究数据构建、功能微调方法以及可插拔 Adapter 系统；当前第一篇论文先回答“不同功能的 SFT 训练信号如何组织”，后续论文再研究如何利用已经验证的信号设计训练方向和 Adapter。不要把后续的 A1、SCM、新损失或 Adapter 收益写成第一篇论文已经证明的结论。

## 三步研究路线

1. **训练数据集：** 整理来源和许可，按功能合同构造数据，建立独立的数据划分与质量评估。
2. **功能微调方法：** 比较提示词、Skill 工作流、功能 Adapter 及其组合，检验是否需要微调，以及功能拆分能否带来收益。
3. **可插拔系统架构与安全维护：** 研究功能模块的注册、路由、切换和回退，并评估完整系统的效果、开销与安全维护能力。

各阶段可以反馈修订；第三步的架构选择以第二步的实测结果为依据。详细方案见 [三步研究路线](docs/research/three_stage_plan.md)。

## 当前第一篇论文主线：2026-12-04

当前第一篇论文的工作标题是《功能学习中的梯度结构：共享、分化及其序列与参数分布》。它以普通 SFT 训练中的逐 token 梯度为研究对象，枚举 5—15 token 的全部重叠 span 并求梯度和；先在功能标签不可见时发现匿名结构，再在结构冻结后分析回答级功能关联，最后定位到序列位置、层、模块和已记录参数坐标。材料 × 功能交叉分析用于区分功能相关、材料相关和交互变化。完整故事线、公式、伪代码、数据和评价方案见 [ACL 论文草稿](paper/outline/acl_functional_gradient_structure_draft_v0_1.md) 和 [论文主线与三阶段实验设计详案](docs/research/20261123_论文主线与三阶段实验设计详案.md)。

第一篇论文不预先声称四种功能形成四个互斥簇，也不把匿名结构直接命名为思维过程或功能神经元。独立 span 选择、梯度方向干预、A1/SCM 和 Adapter/Prompt/Skill 的效果比较属于后续方法论文或课题实验，不能替代第一篇论文的结构证据。

当前候选数据仍需语义、许可和近重复审核；此前三阶段原型样本小且有功能与来源混杂。旧 A1 SCM 扩充任务及遗留进程已结束，结果保留；实时状态以服务器记录为准。

## 历史工作：2026-11-19

- **研究信号：** 使用真实 SFT 训练中的逐 token 梯度，尝试以自监督方式发现可变长度的连续 span；再研究这些信号在不同内容和功能下的参数位置与方向。功能专家可以与 Prompt、Skill 组合，效果和成本需要后续检验。
- **已有探索：** 已采集一条混合功能 SFT 轨迹的 400 条样本及其部分 LoRA 参数梯度，并完成第一轮片段切分与对照；目前尚未确认跨材料稳定的功能过程结构，也未完成基于此结果的参数方向干预。[过程与结果](docs/research/functional_process_structure_protocol_20261119.md)。
- **正在整理的数据：** 新增回答点评、回答比较、反馈修改和情境判断的待审核候选。Judge/Choose 优先关注有依据的判断与取舍，但多方案排除与比较仍需补充；来源、数量、审核状态和本机/云端位置见[数据目录](data/README.md)。
- **当时状态：** 新候选尚未完成语义或许可审核，不能直接当作训练就绪数据；当时的数据整理没有启动新训练。此节保留历史记录，后续进度以上面的当前主线和新报告为准。

## 文档入口

准备课题汇报可直接阅读[项目汇报总览（扩展版）](PROJECT_OVERVIEW.md)，其中汇集了研究路线、模型结构、数据、损失函数、阶段结果和当前边界。

| 想了解的内容 | 文档 |
| --- | --- |
| 当前第一篇论文故事线、梯度结构和 RQ | [ACL 论文草稿](paper/outline/acl_functional_gradient_structure_draft_v0_1.md) |
| 三步课题总路线 | [研究路线](docs/research/three_stage_plan.md) |
| 当前论文的公式、伪代码和证据安排 | [论文主线与三阶段实验设计详案](docs/research/20261123_论文主线与三阶段实验设计详案.md) |
| 当前方向、真实 SFT 梯度与新数据 | [功能过程与结构定位](docs/research/functional_process_structure_protocol_20261119.md)、[数据目录](data/README.md) |
| 评价、微调位置与旧方法研究 | [研究重置方案](docs/research/evaluation_method_reset_v0_1.md)、[实验索引](experiments/README.md)；梯度加权等旧路线作为历史对照保留 |
| 困惑度、自然度与数据理由质量 | [PPL 评价协议](docs/research/ppl_evaluation_protocol_v0_1.md)，[PPL 结果](docs/research/ppl_development_results_v0_1.md)，[自然度和人机相似评价](related_work/human_likeness_evaluation.md)，[ANLI 理由问题](docs/research/anli_reference_conflict_20261117.md) |
| 课题思路、三步路线和四类功能 | [研究路线](docs/research/three_stage_plan.md) |
| 数据合同、来源、许可、划分和各版本 | [四功能同源配对数据 v1.1](docs/protocols/function_gradient_matched_v1_1.md)，[数据方案](docs/protocols/data_schema_v0_1.md)，[数据目录](data/README.md) |
| Prompt、Skill 与 SFT、DPO、NLFT、强化训练如何比较 | [基线实验协议](experiments/02_adapter_baselines/protocol.md)，[试点报告](experiments/02_adapter_baselines/pilot_report_v0_1.md)，[后续试点](experiments/02_adapter_baselines/pilot_ai_feedback_report_v0_1.md) |
| A1 损失、梯度和 SCM 局部干预 | [改进 SFT 与 SCM 方案](docs/research/improved_sft_experimental_plan_v0_1.md)，[实验代码索引](experiments/README.md) |
| 功能划分依据、文献、数据集和底座 | [相关研究与资源](related_work/README.md) |
| 各实验的配置、代码、产物及状态 | [实验索引](experiments/README.md)，[脚本入口](scripts/README.md)，[运行产物](outputs/README.md) |

每个目录中的 README 说明用途；研究方案、当前论文草稿、历史实验记录和文献分别保留。`PROJECT_OVERVIEW.md` 主要是 11 月旧汇报快照，阅读当前论文时以本节和 `paper/outline/` 为准。整理前的文档备份位于本地及服务器的 `outputs/document_archive/`，该目录默认不纳入 Git。

## 早期实验与结果索引

以下是各阶段已经记录的历史材料，不表示这些队列现在仍在运行，也不覆盖上面的当前研究方向。

- **数据：** v0.10.2 组合使用 v0.9.1 原始候选、v0.10.1 增补候选和隔离后的项目测试视图。参考输出和来源许可仍需独立核查，完整数据以服务器为准。
- **同源配对数据：** v1.1 将 290,232 条训练与开发来源记录转成 1,160,928 条四功能任务；另从已有保留测试构造 4,458 组、17,832 条配对测试候选。一篇原文可能对应多个来源记录，任务多为短输出和受限合同，尚需语义与人工复核。[构建与限制](docs/protocols/function_gradient_matched_v1_1.md)。
- **同源配对梯度观察：** 已完成 3,000 组、12,000 条任务的固定检查点梯度及 1,800 组 Judge／Choose 反向配对补测；完整回答与角色片段的有限锚点校准通过。详见[实验方案](experiments/05_research_reset/matched_gradient_observation_v1_1/README.md)和[反向配对结果](docs/research/matched_counterbalanced_gradient_results_v1_1.md)。该阶段不更新模型，也不证明功能可分。
- **普通 SFT 与动态梯度历史探索：** 四功能各使用 2,500 条训练任务，独立普通 SFT Adapter 均已完成 626 次更新；固定候选样本在第 0、313、626 步的完整与角色梯度复测也已完成。检查点探针及其局限见[动态梯度图与结果](docs/research/matched_dynamic_gradient_results_v1_1.md)，实际训练批梯度与更新见[训练过程记录](docs/research/matched_ordinary_training_telemetry_v1_1.md)。旧的片段加权及其对照为历史研究，不是当前默认方法；队列状态以服务器记录为准。
- **方法：** 已完成四功能狭窄子任务及 NLFT、AI 反馈、Skill 组合等探索性试点；[扩大实验记录](experiments/03_scale_up/README.md)保留了各批次观察及其限制。不同批次的训练数据和预算未必相同。
- **位置试验与理由纠正：** 发现 ANLI 的来源 `reason` 是对模型误判的解释，不能直接作为标签理由；首版位置对照已终止并保留。修订版对 ANLI 使用标签专用合同，四种位置的单种子对照及 PPL 补算已完成，不能据此评价 ANLI 的理由质量。真人自然度评价尚未实施。
- **A1 与 SCM：** 已开展 A1 多种子训练和单检查点局部干预；旧 A1 扩充进程已于 2026-11-22 按用户要求结束，结果保留。局部干预不能等同于独立完整训练。新的 SCM 围绕损失归约和梯度裁剪完成了 2×2、三个种子的完整训练及开发集评价；[结果](docs/research/scm_factorial_development_results_v0_1.md)集中反映少量窄任务，尚未证明梯度中介机制或通过全面独立人审。B 方法待后续干预与用户共同讨论。
- **功能片段梯度：** 单种子三组完整训练已结束；当前自动代理结果没有显示四类功能一致改善，文本精确替换有局部差异，代码有限测试三组均通过；方向组训练时间约为普通组 3.7 倍。本轮是按片段梯度对完整回答做样本加权，尚非直接抑制其他梯度方向。评价与限制见[结果报告](docs/research/function_gradient_weighting_results_v0_2.md)。
- **梯度方向复核：** 同一批次的单步 AdamW 更新匹配、标签和 token 边界检查，以及候选开发回答生成均已完成；当前没有可靠证据支持四功能一致改善，详情见[结果报告](docs/research/gradient_matched_controls_results_v0_1.md)。
- **受控梯度与真实回答：** 已构造 64 组材料的配对样本，比较操作、无关记录、标识和 JSON 顺序，并完成单步生成对照；结果提示梯度也受输出顺序和 token 边界影响，尚未证明同功能投影带来稳定收益。格式不合与内容错误需分开，详见[受控实验报告](docs/research/controlled_function_gradient_results_v0_1.md)及[回答逐项模型复核](docs/research/controlled_gradient_model_review_v0_1.md)。
- **实时进度：** 在服务器项目根目录运行 `python scripts/function_gradient_weighting_status_v0_2.py` 查看功能梯度加权队列，运行 `python scripts/scm_factorial_status.py` 查看已有 SCM 队列，或运行 `python scripts/experiment_status.py` 查看其他实验；状态文件与逐条输出在服务器 `outputs/experiments/`。本机 `outputs/` 可能只是部分历史快照，文件缺失不代表远端未运行。

## 四类操作

| 操作 | 主要职责 | 典型输出 |
| --- | --- | --- |
| Produce / 生成 | 根据输入生成内容 | 摘要、翻译、文案或代码草稿 |
| Judge / 核对 | 对指定对象与证据或规则之间的关系作判断 | 一致性、支持/反驳、合规判断及依据 |
| Choose / 选择 | 在候选集合和决策约束下作取舍 | 选择、排序或弃答 |
| Change / 修改 | 在约束下改变给定对象或状态 | 局部编辑、状态更新、计划、工具调用或补丁 |

Read/Ground 是共享的读取与证据接地能力；内容领域、输出合同和验证方式作为独立维度记录。Judge 与 Choose 可以研究共享 comparator，但各自的输入、输出和验证合同需要分别定义。

## 主要目录

| 目录 | 用途 |
| --- | --- |
| [docs](docs/README.md) | 研究问题、架构、实验协议与文献笔记 |
| [related_work](related_work/README.md) | 按主题整理相关研究、数据集与底座及微调方法 |
| [registry](registry/README.md) | 功能条目、输入输出合同、验证器定义 |
| [data](data/README.md) | 原始、合成、处理后数据、数据划分与外置知识 |
| [configs](configs/README.md) | 数据、模型、训练、评测与场景配置 |
| [src](src/README.md) | 共享能力、四类操作、训练、评测和装配代码 |
| [experiments](experiments/README.md) | 基线、扩大训练、A1/SCM 及预留的迁移、接地与稳健性实验 |
| [scenarios](scenarios/README.md) | 考试核对、合同审查、客服状态机、代码维护 |
| [models](models/README.md) | 底座和各类 Adapter 的本地权重位置 |
| [outputs](outputs/README.md) | 运行记录、检查点、指标和临时图表 |
| [scripts](scripts/README.md) | 可复现的数据、训练、评测等入口脚本 |
| [paper](paper/README.md) | 论文大纲、定稿图表与写作材料 |

各目录内的 README 解释边界；空子目录中的 .gitkeep 仅用于保留目录结构。具体运行依赖和历史结果以对应实验协议及记录为准。

## 初始研究问题

1. 共享底座需要保留哪些读取、证据对齐、状态维护和不确定性处理能力？哪些操作适合模块化？
2. 程序扰动能否支持 Judge 的数据构造？Judge 与 Choose 的 comparator 可以共享到什么程度？
3. 外置知识后，最小的证据使用能力是什么？其对证据缺失、冲突和干扰有多敏感？
4. 单个功能 Adapter 能否超过同一底座的提示、Skill 工作流和其他微调方式？按四类操作拆分及装配后，与通用小模型或其他分组方式相比，在任务质量、计算和存储成本、抗遗忘及维护性上有何差异？

这些都是待检验的研究问题或假设，不代表已经得到验证的结论。

## 数据与版本管理

默认忽略 data、models、outputs 下的实际内容及 `tmp/` 临时材料，保留数据、模型和产物目录的说明文件及占位文件。真实数据、模型权重和运行产物的共享须分别核对授权与存储需求；不要把访问凭据写入仓库。

项目尚未指定许可证；使用或发布第三方数据与模型时，应分别核对其许可证和使用约束。
