# 一条 ANLI 来源标签与理由疑似冲突的记录

状态：待独立复核，不改写原始标签；此个案不能估计该数据集的总体错误率。2026-11-17 核对的是远端原始 Parquet 文件与本项目派生训练/开发记录。

## 来源记录

- 来源文件：`data/raw/anli/plain_text/train_r3-00000-of-00001.parquet`，行索引 11307，UID `aa6bf932-b086-42bd-9fbb-6ecc71da3531`。
- 前提内容：Joyce 想养狗，决定领养救助犬，到了领养机构并与一只白色小狗建立感情，当天把它带回家。
- 假设：`Joyce likes dogs.`
- 原始字段：`label: 0`；原始 Parquet 的 Hugging Face 分类元数据列出标签顺序为 `[entailment, neutral, contradiction]`，所以项目解析为 `entailment` 符合该元数据。
- 同一原始记录的 `reason`：`It is possible to not like a dog and want a dog (maybe due to health reasons). Thus, the liking factor is not mentioned.`

这段 reason 的字面内容表示“想要狗并不必然喜欢狗，是否喜欢没有提及”，与 `entailment` 标签在普通推理下有明显张力。不能把这段原始 reason 自动当作支持 `entailment` 的金标准解释。

进一步查阅 ANLI 原论文 [Nie et al., 2020，第 2 节](https://arxiv.org/html/1910.14599)：`reason` 是原始出题者对模型为什么误判的解释；论文同时说明后续验证者在一定条件下可以推翻原始出题者的目标标签。因此 reason 的用途与最终标签的证据性理由并不相同。上述个案的具体原因仍未核实，不能仅凭论文断定是哪位标注者出错或发生了标签推翻。

## 对项目的影响

项目转换链把 ANLI 原始 `reason` 原样作为 `source_annotator_reason`，再在训练视图中与来源标签一起拼成 `ITEM|LABEL|RATIONALE` 目标。这条派生开发样本 `v010:anli:298f8a4c8c22f2414673105b` 的 s1 因而出现“`entailment` + 不喜欢也可能想养狗”的组合。开发集原始回答和参考仍全部保留。

首版位置对照训练视图包含 480 条 ANLI 训练回答，共 1,260 条逐项来源 reason；其中 338 条提及 `model/system/algorithm/classifier`，这只是关键词计数，不代表 338 条都错误。由于不能把这些 reason 直接视为支持标签的标准理由，首版队列已经终止以释放 GPU：Q+V 一组训练和开发集评价完成，QKVO r=4 的训练中断；结果与日志保留。首版结果只作为旧目标下的探索记录，不能用它选定最佳位置。

修订版保留 ANLI 来源标签，构造只输出 `ITEM|LABEL` 的训练及开发评价视图，不把 source reason 放入目标；其对理由的训练和评价能力因此是缺失的。该视图保留原训练样本 ID，四组位置共享相同数据与 SFT 设置；修订版队列已启动。旧数据和结果保持可追溯。对可提供证据的其他数据源仍需抽样核查，逐项证据与理由的功能训练需另行准备经过核实的目标。
