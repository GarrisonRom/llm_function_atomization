# 脚本入口

## 从哪里运行

| 任务 | 入口 | 说明 |
| --- | --- | --- |
| 数据下载和构建 | 本目录下 `download_*.py`、`build_*.py`、`audit_*.py` | 下文保留各数据版本及限制；大文件主要在服务器 |
| 功能方法基线 | `experiments/02_adapter_baselines/`、`experiments/03_scale_up/` | 各批次训练、评测和监督脚本均在实验目录；见[实验索引](../experiments/README.md) |
| A1 与 SCM | `experiments/04_a1_functional_loss/` | 训练、评测、局部干预与汇总按版本保留；见[实验索引](../experiments/README.md) |
| 查看 A1/SCM 队列 | `python scripts/experiment_status.py` | 在服务器项目根目录只读查看三条队列及干预配对记录；`--root` 可指定项目目录 |
| 新的 SCM 方法干预 | `experiments/05_research_reset/` | 损失归约、梯度裁剪的 2×2 对照，协议见[运行说明](../docs/research/scm_factorial_run_protocol_v0_1.md) |
| 查看新的 SCM 队列 | `python scripts/scm_factorial_status.py` | 在服务器只读查看当前阶段、进程与完成数量 |
| 汇总新的 SCM 干预 | `python scripts/summarize_scm_interventions.py` | 在服务器只读汇总已完成训练与评价；同一种子的四组评价齐备且来源检查一致后，列出配对差异，`--root` 可指定项目目录 |

状态脚本读取的数量是已记录的不同配对键，排除 micro 试运行和 combined 副本；这不是质量验收或因果结论。若来源文件尚未同步或读取中断，输出会标记缺失或不完整。状态时间戳表示阶段切换时间，不一定是心跳；PID 检查只针对当前 Linux 主机。旧的 `experiments/03_scale_up/read_all_experiment_status_v0_1.py` 用于早期扩大实验。

`tmp/` 存放本机一次性传输、诊断及连接材料，默认不进 Git；旧文件归档后如需复用，先按归档清单恢复到原路径。不要在文件或文档中填写凭据。

## 2026-11-19 功能过程数据入口

以下脚本只处理数据或检查既有产物，不启动模型训练；完整原始文件与候选文件在服务器。各构建／审核脚本会拒绝覆盖已有输出，不要为了重新运行而删除现有结果。

| 目的 | 入口 | 输出或限制 |
| --- | --- | --- |
| 下载人工点评和情境判断来源 | `download_helpsteer3_process_sources_v0_1.py`、`download_prosocial_dialog_sources_v0_1.py` | 固定版本、文件摘要与来源卡；后者复用前者的下载实现 |
| 整理点评、比较、修改候选 | `build_function_process_candidates_v0_2.py` | `data/processed/gradient_process_candidates/v0.2_human_feedback_review/`，保留原始标注，未审核 |
| 检查候选结构与来源对应 | `audit_function_process_candidates_v0_2.py` | 逐条检查来源、分组、文件摘要；不证明理由正确 |
| 标记优先审阅线索 | `triage_function_process_candidates_v0_2.py` | 仅供审阅排序；关键词漏检或误检均可能发生 |
| 整理情境判断候选 | `build_prosocial_process_candidates_v0_1.py`、`audit_prosocial_process_candidates_v0_1.py` | `v0.3_dialogue_judgment_review/`；保留前序对话与标注分歧 |
| 导出少量审阅样本 | `export_function_process_review_examples_v0_2.py`、`export_prosocial_review_examples_v0_1.py` | 示例中的助手观察不是独立人工验收 |
| 其他来源下载 | `download_function_process_sources_v0_1.py` | RAGTruth 与 UltraFeedback 已下载；Feedback Collection 主文件曾因 HTTP 429 失败，未并入候选 |
| 整理自然任务梯度采集试点 | `build_natural_gradient_pilot_v0_1.py` | 依照配置从现有来源选出 16 条，助手有限阅读，不能作为正式数据集 |
| 建立和收窄方案／判断候选池 | `build_ultrafeedback_process_review_pool_v0_1.py`、`prepare_focused_process_review_v0_1.py` | 关键词只用于分流；保留原始候选回答，不自动选参考 |
| 检查敏感模式与文字系统 | `audit_focused_process_candidates_v0_1.py` | 输出命中类别与编号，不输出命中原文；误报和漏报都可能发生，不能作为隐私或语言认定 |
| 索引和检查多语种候选 | `index_aya_multilingual_process_review_v0_1.py`、`audit_aya_process_review_index_v0_1.py` | 仅输出检索线索编号及检查记录，按指定项目输入做有限精确比较；不构成训练数据或隐私批准 |

数据来源、完整路径及当前质量边界见[数据目录](../data/README.md)和[功能过程说明](../docs/research/functional_process_structure_protocol_20261119.md)。

## 数据脚本与历史构建

数据下载入口：download_datasets.py、download_official_datasets.py。模型下载入口：download_models.py。它们使用固定 revision、来源清单和 SOURCE.json，默认把大文件放在 data/raw 或 models/base，不写入 Git。

`build_function_gradient_matched_v1_1.py` 以冻结来源全量构建四功能同源 Parquet；`audit_function_gradient_matched_v1_1.py` 检查文件、分组、片段和操作验证合同，并生成分层审阅样本；`audit_function_gradient_final_groups_v1_1.py` 只提取旧测试参考文件中的组标识和 ID，比较已有分组；`summarize_function_gradient_materials_v1_1.py` 汇总不同材料数量；`build_function_gradient_matched_final_v1_1.py` 和 `audit_function_gradient_matched_final_v1_1.py` 构造、验收单独的配对测试候选；`export_function_gradient_matched_v1_1.py` 导出训练 SFT 或不含答案的请求视图。构建和审核都拒绝覆盖已有输出，参考与自动片段标签仍待人工复核。数量及已知局限见[配对数据说明](../docs/protocols/function_gradient_matched_v1_1.md)。

`download_official_datasets.py --only ID ...` 可选择直接发布方来源，已完成的文件会按 SHA-256 核验后复用。上游固定 Git 修订或可变发布地址记录在配置中。

`filter_commitpack_licenses.py` 根据 CommitPackFT Python 每条记录所声明的许可，按指定字段名单初筛，并在 `data/processed/commitpackft_python_permissive/` 写出数据和带 SHA-256 的来源清单。该脚本要求对应原始 JSONL 已下载，且输出目录不存在；这只是字段初筛，仍须核查上游仓库和文件的实际条款。当前服务器结果为 50,237 条。

`python scripts/build_functional_atoms_review.py` 使用 `configs/data/functional_atoms_review_v0_3.json` 和七个已下载来源，构建 `data/processed/functional_atoms_review/v0.3/`。程序需要 Python 的 `pyarrow`；研究服务器使用项目内 `.deps/pyarrow`，在其他环境应自行安装兼容版本。脚本核对输入 SHA-256，不覆盖已存在的输出目录；复现时可用 `--output` 指定尚不存在的目录路径，并按清单比较结果。导出的是未审核的研究候选，参考、许可和输出适用性均需另行检查。`build_functional_atoms_review_v0_1.py` 和 `build_functional_atoms_review_v0_2.py` 保留构建历史；旧版 v0.2 的 SciFact 样本编号存在重复。

`python scripts/build_functional_atoms_scale_v0_6.py` 使用 `configs/data/functional_atoms_scale_v0_6.json` 和已下载来源构建大规模候选；它还依赖 `build_functional_atoms_review_v0_3.py` 及服务器的许可字段初筛 CommitPack 文件。构建时核对输入摘要、已知分组和编号；输出目录必须不存在。此脚本会在内存保留大量记录并写出数 GB 文件，适合在研究服务器运行。输出的参考及偏好视图均待审核，不是已经适配各训练框架的正式训练集。v0.4、v0.5 和 v0.6 保留作历史记录。

`download_additional_datasets.py` 使用固定修订下载 CNN/DailyMail 1.0.0。若完整下载中断，`materialize_cnn_dailymail_subset_v0_7.py` 可单独校验已下载的第一个训练分片、验证与测试文件及数据卡，以明确的子集清单记录；不会把其余两个分片标成已完成。

`build_functional_atoms_v0_7.py` 基于只读 v0.6 构建带项目测试集的 v0.7；`curate_functional_atoms_v0_7_1.py` 按 [后续隔离记录](../configs/data/postbuild_quarantine_v0_7_1.json) 从训练候选移除四条问题样本，产生 v0.7.1 并保留相同的测试集。`audit_functional_atoms_v0_7_1.py` 检查校验值、已知分组、选项与引用位置，不能代替独立语义或许可审核。各脚本会拒绝覆盖已有版本；构建依赖完整的远端数据及 `pyarrow`。此前的说明中 v0.6 仅供追溯，不可与 v0.7.1 混合训练或验证。

`correct_functional_atoms_v0_7_2.py` 修正 CNN/DailyMail 匿名化说明：数据卡和实际样本不一致，不能把下载文本视为可靠匿名。`download_weak_function_sources.py` 根据固定修订下载证据核对和回答比较的候选来源，`audit_weak_function_sources_v0_8.py` 记录标注结构及与已有测试来源的文本重合；`build_functional_atoms_v0_8.py` 将 VitaminC 证据关系加入 v0.7.2，并在本版本内重新隔离部分已知重合组。`audit_functional_atoms_v0_8.py` 做独立结构审核。其他新下载来源未直接混入 v0.8；该版本不可与旧版训练、验证文件混用。

`build_functional_atoms_v0_9.py` 根据材料和请求分组，构造 HaluEval 回答核对和选择候选；抽查发现对话正例可能缺乏给定材料的支持后，`curate_functional_atoms_v0_9_1.py` 隔离了对话部分及未通过字面筛选的问答，另按 [审核决定](../configs/data/response_source_curation_v0_9_1.json) 排除一组证据不足的问答。`audit_functional_atoms_v0_9_1.py` 核查标记、字面筛选、分组和校验值。字面筛选不能证明回答正确，最终版本仍待语义与许可审核；不要混用旧版。

`build_functional_atoms_v0_10_1.py` 构建 v0.9.1 的增补数据，`audit_functional_atoms_v0_10_1.py` 独立复算规则、检查来源与划分，并抽取测试参考供审阅。训练、验证与测试继承父样本的划分；已知问题、自动审核和助手抽样结论见[数据方案](../docs/protocols/data_schema_v0_1.md)。早期的 v0.10 只接受段落字符位置，没有处理原文档字节位置，因而没有提取到多语编辑样本；它只保留供追溯，不要加入训练或测试。

`export_training_examples_v0_10_1.py` 使用固定种子从增补训练文件导出 12 条[候选预览](../outputs/data_audits/functional_atoms_v0_10_1/training_examples.jsonl)；参考仍需审核。它与包含测试参考的人工复核队列分开。

`safe_code_verifier_v0_10.py` 使用受限 AST 解释器核对合成代码任务的输入输出，不直接执行提交代码。它仅支持少量表达式、整数和字符串操作；超出子集的正确 Python 解法也可能被拒绝，不能当作通用 Python 沙箱或完整正确性证明。它接受标准输入 JSON：`{"code": "def solve(x):\n    return x + 1\n", "tests": [{"args": [1], "expected": 2}]}`。

`curate_test_v0_10_2.py` 依据[测试隔离决定](../configs/data/test_reference_quarantine_v0_10_2.json)生成单独的 v0.10.2 测试视图，`audit_test_v0_10_2.py` 核查来源、排除项和请求/参考分离。`create_human_review_queue_v0_10_2.py` 为独立人工复核准备分层队列，队列包含测试参考，不能用于训练或设计 Prompt/Skill。具体的训练与验证组件见 v0.10.2 清单；不要自行合并不同旧版本。

上述版本必须配合相应配置和来源文件复现；不要混用历史构建结果。训练和评测脚本与运行条件见顶部入口。
