# 监督方向 SFT：跨来源开发评价

现有方向来自 HelpSteer3，同来源开发集不能说明这种方向会不会跟随任务来源和模板。因此增加一组既有开发数据的对照，四个模型分支接受相同样本和提示。

| 功能 | 已有开发来源 | 工作内容 | 数量 |
| --- | --- | --- | ---: |
| Produce | Dolly 15k | 根据给定材料生成摘要 | 32 |
| Judge | HaluEval 镜像 | 按材料判断回答是否包含无依据或矛盾内容，给出理由 | 32 |
| Choose | OpenAssistant | 在两条候选回答中选择较好者，给出理由 | 32 |
| Change | CoEdIT | 纠正语法或改写原句 | 32 |

Judge 的两个来源标签各 16 条；Choose 的 A/B 来源标签各 16 条；Change 的语法修改和改写各 16 条。同功能内的来源 group 不能重复。只读取既有 `candidate_validation`，不读取项目最终测试集；候选经过 token 长度限制。只检查原训练提示与外部提示的标准化完全相同情况，以及外部材料自身的已有 group；未检查近义改写或训练数据源中的所有原始子串。

每个分支对自己功能的 32 条计算参考 NLL。Judge 和 Choose 的参考 NLL 仅针对源数据的短结论标签；这不能衡量理由是否有依据。它们还会对全部 32 条自由生成结论及理由，记录能否解析开头的标签、是否与来源标签一致和原文。Produce 和 Change 各保存 8 条自由生成，便于比较是否保留信息和完成修改。所有自由输出都需要独立审阅。

不同来源也意味着不同任务和提示，不能将结果变化单独归因于来源。HaluEval 的来源标签、OASST 的人类偏好和开放文本参考都未在本项目独立核实；源数据可能已出现在基础模型预训练中。这是探索性开发比较，32 条不能代替最终独立测试。

配置：`configs/training/supervised_guided_cross_source_v0_1.json`  
实现：`experiments/10_online_sft_token_gradients/supervised_guided_cross_source_v0_1.py`  
队列：`experiments/10_online_sft_token_gradients/queue_guided_cross_source_v0_1.py`
