# 四元操作划分：文献依据、边界与待验证问题

**版本：2026-11-14。** 本文围绕当前课题中的 Produce、Judge、Choose、Change 四类操作。它是一份定向文献综述和研究设计备忘，不是系统性文献综述。

## 1. 当前结论

**四分法可以作为任务组织与实验假设，但现有文献尚不能证明它是唯一、完备或最优的功能原子划分。** 已有研究分别建立了事实核对、候选选择、文本编辑等任务，也提供了共享底座与模块装配的方法；这些证据支持“值得检验”，并不直接证明“四个 Adapter 必然优于其他划分”。

建议在论文初期使用**四类操作合同或操作族**这一表述：操作类别描述任务要求，而非宣称模型内部存在四个相互独立、不可再分的认知模块。单个业务任务可以由多个操作组成，也可以有多标签。

当前材料属于课题构想和实验计划阶段；本项目尚未提供验证四分法的实验结果。主要贡献方向可定位为：**在小模型和外置知识条件下，检验功能适配是否有效，以及按操作合同组织和装配是否有额外价值**。最大的风险是四类名称只是重新命名已有任务，或者适配、拆分和装配未带来可测量的额外价值。

## 2. 逐项文献依据

| 要讨论的主张 | 代表工作与直接支持 | 能支持到哪里 |
| --- | --- | --- |
| 任务可以按要求和输出合同整理 | Super-NaturalInstructions 提供大量有自然语言任务说明的 NLP 任务 [R02]；T5 将分类、问答、摘要等统一为文本输入输出 [R01]。 | 任务说明和合同是合理的组织方法；统一文本形式也说明表面输出格式不能证明存在四个底层能力。 |
| Judge 有独立任务传统 | FEVER 要求对事实声明给出支持、反驳或证据不足判断，并提供相应证据 [R03]。 | 支持将“对象—证据—关系”定义为一种任务合同；不证明所有核对任务共享一个 Adapter。 |
| Choose 有候选集合和排序合同 | HellaSwag 从多个候选续写中选择合理结果 [R04]；RankNet 学习排序函数 [R05]。 | 支持候选集、排序和选择的明确建模；不证明 Choose 一定以 Judge 为充分条件。 |
| Change 可以围绕现有对象与约束定义 | CoEdIT 将指令驱动的文本编辑作为研究任务 [R06]；SWE-bench 要求根据问题描述修改代码库 [R07]。 | 支持研究编辑和状态更新；编辑仍可由生成模型实现，不自动说明它是与生成严格互斥的模型能力。 |
| Judge 与 Choose 可以装配 | Cobbe 等先生成多个数学解答，再由验证器打分并选择候选 [R17]。 | 这是“生成—验证—选择”的具体先例；其结论针对论文中的数学任务与设置，不证明所有任务共用同一个 comparator。 |
| 自动扰动可构造核对数据 | FactCC 使用规则变换构造摘要事实一致性数据，包括否定、实体、代词和数字变化，以及回译改写 [R08，§3.1 和表 2]。 | H1 的基本思路已有明确先例。新工作应聚焦跨操作、跨领域、小模型成本与可靠性，而非把这些扰动本身称为首创。 |
| 细粒度核对可以作用于生成结果 | FActScore 将长文本拆为原子事实，衡量其中有多少得到知识源支持 [R09]。 | 这是**事实内容**的原子化与核对，不是四种模型操作或 Adapter 的原子化。 |
| Adapter 和任务装配可行 | AdapterFusion 先训练任务 Adapter，再学习融合 [R10]；LoRA 用低秩参数适配模型 [R11]；MAD-X 分别使用语言与任务 Adapter [R12]。 | 支持模块化适配与不同因素的工程分离；不能推出操作、领域一定参数正交，也不能保证零遗忘或四分最优。 |
| 外置知识是合理架构选择 | RAG 将参数化模型与非参数检索记忆结合 [R13]；FEVER 同时区分声明、证据和判断 [R03]。 | 支持检索与证据作为共享依赖的设计；并未证明最小底座能充分接地，也未证明参数知识可以普遍删除。 |
| 分组需要实证，通用能力仍有价值 | NLP 多任务学习的收益随任务关系变化 [R14]；通用指令数据可能对特定任务有帮助 [R15]。 | 应将全能模型、按领域分组和其他操作分组纳入对照，不能预设越窄越好。 |
| 可靠性需要单独测量 | CheckList 使用能力与扰动类型组织行为检查 [R19]；模型评判存在候选顺序偏差 [R18、R22]。 | 同一任务上的准确率不足以证明稳健或公平；选择顺序和证据扰动需要实际测量。 |
| 小模型的核对与自我修改不一定可靠 | Zhang 等研究了小模型推理自我修正及验证器的作用 [R21]。 | 验证器质量是关键变量；不能因为把 Judge 单列出来，就假设弱模型具备可靠自审能力。 |
| 近期已有能力分解与技能模块研究 | BADIT 研究多任务指令微调中的能力分解与 LoRA 专家 [R23]；SkillWeave 研究在固定内存预算下的领域技能模块 [R24]。 | “能力拆分 + 模块组合”不是空白；本项目需说明操作合同划分、外置知识和对照实验相对这些方法的差异。BADIT 当前引用的是预印本。 |

## 3. 建议采用的分类规则

分类依据是**调用合同中的主要目标、输入约束和后置条件**，不是某个模型最后输出了几个 token。下面是可供标注和注册表使用的初版：

| 类别 | 典型输入和主要目标 | 输出合同示例 | 推荐验证对象 |
| --- | --- | --- | --- |
| Produce | 给定提示、上下文或参考材料，产出新内容 | 新摘要、翻译、解释、草稿 | 格式、内容质量、证据一致性等 |
| Judge | 给定待核对对象以及证据或规则，判断它们的关系 | 支持/反驳/证据不足，或一致性评分及依据 | 关系标签、证据定位、校准 |
| Choose | 给定候选集合及取舍条件，决定行动或排序 | 候选 ID、排序、选择原因或弃答 | 候选有效性、排序、后果、弃答 |
| Change | 给定具有持续身份的原对象或状态，提出或执行受约束的改变 | 受保护区域约束下的编辑、补丁或状态转换 | diff、状态不变量、终态或可执行验证 |

这套规则是**操作化约定**，不是已证明的自然规律。建议一个请求允许记录主要操作和依赖操作；无法归类的样本保留“其他/待议”，避免强行证明覆盖率。

### 容易重叠的情况

- **Judge 与 Choose：** 判断“支持/反驳/证据不足”本身也可视为从标签集中选择；从数学表示上两者有重合。这里区分的是主要语义合同：Judge 陈述对象与证据的关系，Choose 对候选行动或结果作取舍。候选能被独立评分时可由比较器加决策规则实现，但涉及多样性、预算或相互约束的选择不一定能化约为独立的逐项评分。
- **Produce 与 Change：** 两者都可能生成文字。翻译或改写作为新作品可标为 Produce；如果合同要求维护现有对象身份、限定允许修改的区域或保持状态不变量，可标为 Change。CoEdIT 也把 paraphrasing 作为编辑任务 [R06]，所以不能把“改写永远属于 Produce”当作事实。
- **计划和工具调用：** 只输出一份建议计划可以是 Produce；执行有状态动作或输出需应用到现有状态的变更方案时可以是 Change。只读检索工具可作为 Read/Ground。具体由应用合同决定。
- **弃答：** 它可以出现在 Judge、Choose，甚至其他操作中，不是 Choose 独有。选择性预测研究以风险与覆盖率权衡拒答 [R20]。
- **Read/Ground：** 当前架构先把读取、检索和证据接地作为共享依赖。但当“返回相关文档/抽取证据”本身就是用户请求的最终输出时，是否单设一类需要比较，不能因架构假设把它从分析中排除。

## 4. 竞争解释和需要比较的划分

| 比较对象 | 对应问题 |
| --- | --- |
| 一个通用 Adapter 或仅提示基线 | 按操作拆分是否有价值？ |
| Judge 与 Choose 合并的三组 | 二者是否需要分开训练，还是共享模块更好？ |
| 将 Read/Ground 独立出来的五组 | 将检索和证据使用单独训练是否更好？ |
| 按内容领域分组 | 操作维度是否比领域维度更适合迁移？ |
| 按具体任务分别训练 | 四个较宽的操作族与更窄专家相比有何取舍？ |
| 匹配规模的随机分组 | 任何分组都能带来收益，还是四元分组确有额外效果？ |
| 已有的学习式能力分解或技能模块 [R23、R24] | 人工定义的四类合同，相比数据驱动分解或领域技能包是否更有用？ |

比较时应同时控制或报告底座、训练数据与标注、训练 token、计算预算、可训练参数、Adapter 总存储量和调参次数。不同组织方式很难在所有资源轴上同时完全相等，因此应明确匹配规则，并报告质量—训练成本—存储—切换延迟的权衡。

在比较分组之前，还需要比较任务 Adapter、未适配的提示基线、Skill 工作流，以及资源允许时的全量微调。某个 Adapter 不如提示或 Skill、或优于提示但不如其他微调方法，都会影响对方案的选择。单模块与端到端装配分别评估，避免把路由或验证器的影响归因于 Adapter 本身。详见 [Adapter 研究方案](../experiments/02_adapter_baselines/protocol.md)。

## 5. 最小验证方案

1. **先核对分类本身。** 从不同领域、语言和数据集抽取一批任务合同，分别由至少两名标注者按第 3 节规则标注主类、辅助类和“其他”，报告覆盖、分歧、一致性及难例。若大量样本只能靠任意约定分类，应修订分类边界。
2. **验证分组效用。** 在同一底座和固定训练数据下，比较四组、Judge/Choose 合并组、领域组、随机组以及通用基线。事先固定比较预算、测试集和评测指标；多次划分或种子报告波动。若随机组与四元组相当，则只能主张“分组有用”，不能主张“四元划分有独特优势”。
3. **验证 comparator。** 比较独立 Judge 与 Choose、共享比较器加独立输出合同，以及直接训练的 Choose；分别评估核对质量、排序质量、候选顺序、阈值和弃答。若共享方案无收益或干扰明显，应保留分离方案。
4. **验证 Change 的边界。** 对同样编辑任务比较直接生成与受约束修改，分别测量目标是否满足、未授权区域变化和终态验证结果；测试通过也可能受验证覆盖率限制。
5. **核查数据与接地。** 对规则扰动抽样人工检查语义与标签，并按源文档或同源样本组划分；比较正确、缺失、冲突及干扰证据，避免把同源样本泄漏当成迁移。

建议决策：先推进可执行的四类合同定义和小规模区分性实验；在竞争基线之前，不宣称原子性、唯一性或优越性已经成立。

## 6. 资料核对范围

截至 2026-11-14，使用 OpenAlex 定向检索，并核对下列原始论文页面、题名、作者、发表信息和摘要；对 FEVER、FactCC、CoEdIT、FActScore、AdapterFusion、MAD-X、多任务关系以及 2024 年两篇核对论文阅读了相关正文片段。2025—2026 年工作目前主要核对题录与摘要。不同论文采用的模型、任务和规模不同，本文没有把它们视为本项目实验结果；检索仍不穷尽。

## 7. 文献

- **[R01]** Raffel et al. (2020). [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://www.jmlr.org/papers/v21/20-074.html). JMLR.
- **[R02]** Wang et al. (2022). [Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks](https://aclanthology.org/2022.emnlp-main.340/). EMNLP.
- **[R03]** Thorne et al. (2018). [FEVER: a Large-scale Dataset for Fact Extraction and VERification](https://aclanthology.org/N18-1074/). NAACL.
- **[R04]** Zellers et al. (2019). [HellaSwag: Can a Machine Really Finish Your Sentence?](https://aclanthology.org/P19-1472/). ACL.
- **[R05]** Burges et al. (2005). [Learning to Rank Using Gradient Descent](https://doi.org/10.1145/1102351.1102363). ICML.
- **[R06]** Raheja et al. (2023). [CoEdIT: Text Editing by Task-Specific Instruction Tuning](https://aclanthology.org/2023.findings-emnlp.350/). Findings of EMNLP.
- **[R07]** Jimenez et al. (2023). [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770). arXiv 预印本。
- **[R08]** Kryściński et al. (2020). [Evaluating the Factual Consistency of Abstractive Text Summarization](https://aclanthology.org/2020.emnlp-main.750/). EMNLP.
- **[R09]** Min et al. (2023). [FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://aclanthology.org/2023.emnlp-main.741/). EMNLP.
- **[R10]** Pfeiffer et al. (2021). [AdapterFusion: Non-Destructive Task Composition for Transfer Learning](https://aclanthology.org/2021.eacl-main.39/). EACL.
- **[R11]** Hu et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). arXiv 预印本。
- **[R12]** Pfeiffer et al. (2020). [MAD-X: An Adapter-Based Framework for Multi-Task Cross-Lingual Transfer](https://aclanthology.org/2020.emnlp-main.617/). EMNLP.
- **[R13]** Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401). arXiv 预印本。
- **[R14]** Bingel and Søgaard (2017). [Identifying Beneficial Task Relations for Multi-Task Learning in Deep Neural Networks](https://aclanthology.org/E17-2026/). EACL.
- **[R15]** Shi et al. (2023). [Specialist or Generalist? Instruction Tuning for Specific NLP Tasks](https://aclanthology.org/2023.emnlp-main.947/). EMNLP.
- **[R16]** Khot et al. (2022). [Decomposed Prompting: A Modular Approach for Solving Complex Tasks](https://arxiv.org/abs/2210.02406). arXiv 预印本。
- **[R17]** Cobbe et al. (2021). [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168). arXiv 预印本。
- **[R18]** Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). arXiv 预印本。
- **[R19]** Ribeiro et al. (2020). [Beyond Accuracy: Behavioral Testing of NLP Models with CheckList](https://aclanthology.org/2020.acl-main.442/). ACL.
- **[R20]** Geifman and El-Yaniv (2017). [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500). arXiv 预印本。
- **[R21]** Zhang et al. (2024). [Small Language Models Need Strong Verifiers to Self-Correct Reasoning](https://aclanthology.org/2024.findings-acl.924/). Findings of ACL.
- **[R22]** Wang et al. (2024). [Large Language Models are not Fair Evaluators](https://aclanthology.org/2024.acl-long.511/). ACL.
- **[R23]** Wang et al. (2026). [Decomposing the Basic Abilities of Large Language Models: Mitigating Cross-Task Interference in Multi-Task Instruct-Tuning](https://arxiv.org/abs/2605.05676). arXiv 预印本。
- **[R24]** Li et al. (2026). [Skill Weaving: Efficient LLM Improvement via Modular Skillpacks](https://aclanthology.org/2026.findings-acl.1989/). Findings of ACL.
- **[R25]** Liu et al. (2025). [Select-Then-Decompose: From Empirical Analysis to Adaptive Selection Strategy for Task Decomposition in Large Language Models](https://aclanthology.org/2025.emnlp-main.278/). EMNLP.
