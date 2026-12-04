# Round 14 结果：单调概率校准后的 Page CUSUM

## 实验合同

本轮只将 Round 13 的原始 BOCPD 预测概率 p_raw 先经稳定数据上拟合的单调 Platt 映射，再送入固定的低通过率备择与 Page CUSUM。BOCPD 的 run-length 和 Beta 统计量仍用原始 likelihood 更新。阶段样本为 forecast calibration、阈值 calibration、rate calibration 各 512 episodes/条件，dev 2,048，独立 evaluation 4,096；episode 是 bootstrap 单位。评估数据只用于报告，不用于拟合 Platt 参数或报警阈值。

## 校准器本身

Stable-only forecast calibration 共 245,760 个时间步观测，拟合到：

p_cal = sigmoid(-0.08781 + 3.01367 * logit(p_raw))

训练内 pooled Brier 从 0.17972 降到 0.16367；bias 从 -0.05219 到数值 0。该训练内改善不作为泛化结论。

在独立评价的 candidate 轨迹上，对同一反馈逐 episode 配对比较 raw/calibrated forecast：

| 指标 | 结果 |
|---|---:|
| Macro raw Brier - calibrated Brier | +0.016334 |
| Paired 95% episode bootstrap CI | [0.016240, 0.016429] |
| 解释 | 正值表示 Platt Brier 较低 |

预测概率的 pooled 刻度确实得到改善。但条件内偏差不同：ideal feedback 中大多仍低估通过率；historical proxy noisy 条件中仍高估。单一稳定池化映射没有消除条件异质性。

## 主要任务结果

Candidate Page CUSUM 减 global mean-rate matched fixed 的评价宏差：

| 指标 | 差值 | Paired 95% CI |
|---|---:|---:|
| 全程通过率 | -0.07922 pp | [-0.09736, -0.06037] pp |
| 动作准确率 | -0.11523 pp | [-0.13419, -0.09844] pp |
| 切换立即段 [60,70) 通过率 | -0.23071 pp | [-0.29756, -0.16479] pp |
| 切换后早段 [70,90) | -0.18189 pp | [-0.22812, -0.13274] pp |
| 切换后晚段 [90,120) | -0.12268 pp | [-0.16735, -0.07751] pp |
| candidate forecast Brier - matched fixed Brier | +0.007746 | [0.007445, 0.008057] |

Platt 改善了 candidate 自身概率预测，却没有改善其 CUSUM 控制效果；候选仍低于固定率对照。稳定 evaluation episode-any-alarm pooled 为 686/16,384 = 4.19%，但逐稳定条件不均衡。

Candidate 平均更新率为 0.50224。报警在 proxy 条件较多，ideal 条件几乎没有；这不是统一的“检测到切换”行为。阈值 14.2367 在每个稳定 calibration 子条件的经验越阈比例分别为：

| 稳定校准条件 | 越阈 episode 比例 |
|---|---:|
| clean / ideal | 0.00% |
| clean / proxy | 12.89% |
| noisy / ideal | 0.00% |
| noisy / proxy | 7.03% |

pooled calibration 目标约 5%，并不意味着每个 feedback subgroup 都达到 5%。

切换条件中，前半段未报警 episode 的后半段检测比例：

- mapping shift / ideal：0.00%
- mapping shift / proxy：7.9%
- noisy mapping shift / ideal：0.1%
- noisy mapping shift / proxy：6.2%

最大 CUSUM 对 stable 与 shift 的区分仍弱；按相同 feedback mode 比较 episode-max CUSUM，AUC 约为 0.51–0.55。

## 更新预算诊断

全局匹配固定率为 0.50224，而四个 ideal 条件的候选平均 eta 仍约 0.50000，因此全局主比较也包含了条件间更新预算的重新分配。另用独立 rate-calibration 各条件的平均候选 eta 构造**条件更新率匹配诊断基线**（该基线知道仿真条件，只作诊断，不作为主部署对照）：

- candidate 减 condition-matched fixed 的宏通过率差：-0.03115 pp；
- 95% CI：[-0.04385, -0.01833] pp。
- ideal 条件基本持平；负差主要出现在 proxy 条件。

因此，负效应并非全由 global matched-fixed 在 ideal 条件给了更大的更新预算造成；在 proxy 条件，候选按其自身的平均更新率匹配后仍较差。该后验诊断基于同一评价随机流，不替代预注册主比较。

## 失败类型与数学解释

本轮区分出三个问题：

1. **概率刻度可校准，但条件分布仍异质。** Pooled logistic loss 让整体平均 bias 接近零，不保证 ideal/proxy 或 clean/noisy 子群都校准。Observed feedback 的零假设概率不是单一稳定映射。
2. **CUSUM 的备择方向固定为“通过率下降”。** p1=clip(p_cal-0.40,0.05,0.95)。当校准误差或环境 feedback noise 被误当成下降时，CUSUM 会改变记忆更新；阈值 pooled 后又缺少某些子群的检测功效。
3. **误报率目标是 pooled episode maximum。** 统一 tau 对 pooled stable set 控制约 5%，但不能同时给每个稳定子群相同的 FWER；proxy 条件贡献了大部分越阈与错误更新。

故 Round 14 的结论是：**单调 Platt 校准能提升 pooled forecast Brier，但不足以让这一低通过率 CUSUM 获得决策收益。** 不能据此说概率校准整体无用；更准确地说，当前 Platt 家族/池化方式尚不能同时解决预测异质性和报警的条件误报。

## 下一轮只改什么

Round 15 将校准器家族作为唯一实验因素，对比：

- 未校准 p_raw；
- Platt logistic calibration；
- Beta calibration。

每个候选都用相同的 stationary-only forecast calibration、单独的稳定 episode-max FWER 阈值、独立 rate calibration，接着相同 dev/evaluation seeds、相同 Page CUSUM alternative 和同样的固定率/anchor 对照。主分析比较 forecast Brier 泛化、逐条件 bias、stable subgroup FWER、切换检测及 episode 通过率。不能用 evaluation 重新挑校准器后再把同一评价集当确认集。

## 代码与结果文件

- 实验脚本：round14_calibrated_predictive_cusum.py
- 方法定义：ROUND14_CALIBRATED_CUSUM_DESIGN.md
- 输出目录：run_20261129_round14_calibrated_cusum/
- 关键文件：forecast_calibrator.json、threshold_calibration_summary.csv、evaluation_metrics.csv、evaluation_pairs.csv、evaluation_macro_pairs.csv、evaluation_episode_metrics.csv、evaluation_step_metrics.csv、metadata.json

## 参考

- John Platt. “Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.” In *Advances in Large Margin Classifiers*, 1999, pp. 61–74.
- Alexandru Niculescu-Mizil and Rich Caruana. “Predicting Good Probabilities with Supervised Learning.” *Proceedings of ICML*, 2005. DOI: https://doi.org/10.1145/1102351.1102430.
- E. S. Page. “Continuous Inspection Schemes.” *Biometrika*, 41(1–2):100–115, 1954. DOI: https://doi.org/10.1093/biomet/41.1-2.100.
