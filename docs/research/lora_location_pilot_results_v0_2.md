# LoRA 微调位置对照：开发集结果 v0.2

2026-11-17 的单种子探索；四组训练与开发集评价均已完成。此报告只描述这组模型、数据与训练设置，不能直接选定全局最优微调位置。

## 对照条件

- 底座：Qwen3-1.7B；四组均使用同一份 4,096 条混合训练样本，四种操作各 1,024 条，训练两轮、1,024 次优化器更新。四组数据哈希、训练顺序哈希和训练 token 数一致。
- 使用普通 SFT、相同学习率及 AdamW 等设置；该实验不涉及 A1 或 B 新损失。
- ANLI 修订为只训练和评价标签，避免将来源的模型误判解释当作支持标签的理由；因此 ANLI 不能用来评价理由质量。
- 测试对象是候选开发集。各子任务包含来源参考及合成规则，尚未全部独立人工核查；Python 结果仅表示通过有限测试。

## 严格自动代理结果

下表是各功能中整题满足现有自动规则的数量 / 全部题数；各功能的成功条件不同，**不是统一的人类评价分数**。

| LoRA 位置 | Produce /400 | Judge /279 | Choose /560 | Change /367 |
|---|---:|---:|---:|---:|
| Q+V，r=8 | 211 | 187 | 427 | 331 |
| Q+K+V+O，r=4 | 215 | 185 | 440 | 326 |
| Q+K+V+O，r=8 | 202 | 187 | 430 | 333 |
| Q+K+V+O+MLP，r=8 | 197 | 180 | 441 | 337 |

各功能有不同子任务，整体数量会受到任务组成影响。例如 Produce 的数值题只有 100 道，四组与参考一致数分别为 **18、19、14、12**；Judge 的 ANLI 标签题有 100 道，整题通过数分别为 **29、28、27、29**。表格核对和简单代码任务的结果通常更高，不能据此推断模型已掌握广义 Judge 或代码修改。

## 计算与存储成本

| LoRA 位置 | 训练参数 | Adapter 文件约 | 训练时间约 | 训练显存峰值 allocated 约 |
|---|---:|---:|---:|---:|
| Q+V，r=8 | 160.56 万 | 6.44 MB | 241 秒 | 17.22 GiB |
| Q+K+V+O，r=4 | 160.56 万 | 6.46 MB | 254 秒 | 18.92 GiB |
| Q+K+V+O，r=8 | 321.13 万 | 12.88 MB | 255 秒 | 18.95 GiB |
| Q+K+V+O+MLP，r=8 | 871.63 万 | 34.92 MB | 297 秒 | 23.27 GiB |

时间是训练阶段测量值，不含加载模型和保存 Adapter；单位 MB 为十进制字节换算。显存是 PyTorch 的 `max_memory_allocated`，GPU 保留显存及其他进程占用应另外看，不能当作完整显存预算。四组在同一 RTX 5090 上顺序运行，壁钟时间受当时负载及输出长度影响。推理生成所需时间与 token 数保存在各组 `summaries/*.json`。

## 可以初步观察到什么

1. 在本次实验里，扩大 LoRA 覆盖范围没有使四种功能的自动代理分同时提高。例如 Q+K+V+O+MLP 的 Choose、Change 数量高于 Q+V，但 Produce、Judge 数量较低，同时参数和显存成本更大。
2. Q+V r=8 与 QKVO r=4 的训练参数数目相同，但它们的覆盖位置和秩同时改变；这是相同参数预算下的配置比较，不能把差异全部归因于位置。
3. QV r=8 与 QKVO r=8 秩相同，但可训练参数翻倍；再加入 MLP 会进一步增加参数。该对照不能区分覆盖范围和容量带来的影响。
4. 四组仅各有一个训练种子；评价器的自然语言理由、来源标签和少量样本仍须独立核查，不能认为这些数字差异已经稳定或有统计显著性。此前部分开发集已用于检查和调整评价，下一轮需要新的隔离确认集。
5. PPL 是之后补充计算的探索指标；原始位置实验运行时未记录，现已依据单独协议补算，见 [PPL 结果](ppl_development_results_v0_1.md)。

## 结果文件

本地同步了 [Q+V](../../outputs/experiments/research_reset_v0_1/lora_location_corrected_v0_2/summaries/qv_r8.json)、[QKVO r=4](../../outputs/experiments/research_reset_v0_1/lora_location_corrected_v0_2/summaries/qkvo_r4.json)、[QKVO r=8](../../outputs/experiments/research_reset_v0_1/lora_location_corrected_v0_2/summaries/qkvo_r8.json)、[注意力 + MLP](../../outputs/experiments/research_reset_v0_1/lora_location_corrected_v0_2/summaries/attention_mlp_r8.json) 的完整汇总；逐题生成、训练日志、Adapter 权重和冻结数据以远端为准。
