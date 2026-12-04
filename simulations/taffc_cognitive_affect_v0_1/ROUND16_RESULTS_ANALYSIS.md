# Round 16 结果：多下降幅度 CUSUM 的独立确认

## 实验合同

本轮只改变 Page-CUSUM 的下降幅度表示。Candidate 并行运行 d∈{0.05,0.10,0.20,0.40} 四条递推，用 max_d C_t(d) 触发；直接消融为固定 d=0.40。两支使用同一 Round-16 五阶段种子、同一 Platt 拟合数据、相同场景世界与随机数，并各自重新拟合稳定 FWER 阈值和匹配固定更新率。每条件 calibration 512 episodes，dev 2,048，evaluation 4,096；bootstrap 1,000 次，独立统计单位为 episode。

变量、概率、递推和伪代码见 [Round 16 设计](ROUND16_GENERALIZED_CUSUM_DESIGN.md)。

## 结果

### 多幅度略高于固定幅度，但效应非常小

Candidate 减固定 d=0.40 detector 的八条件等权宏差：

| 指标 | 多幅度 − 固定 0.40 | 配对 95% CI |
|---|---:|---:|
| 全程通过率 | +0.0070 pp | [+0.0011,+0.0134] pp |
| 动作准确率 | +0.00048 pp | [−0.00870,+0.00862] pp |
| 切换立即段通过率 [60,70) | +0.0076 pp | [−0.0095,+0.0244] pp |
| 切换后早段通过率 [70,90) | +0.0230 pp | [+0.0060,+0.0414] pp |
| 切换后晚段通过率 [90,120) | +0.0014 pp | [−0.0158,+0.0175] pp |
| forecast Brier | −0.0000062 | [−0.0000209,+0.0000115] |

pp 是百分点；CI 是同一 episode 的配对 bootstrap 宏区间。全程通过率和 70–90 窗口差异虽非零，但改变量小于 0.03 个百分点，且没有检测信号同步改善。

任务主比较是每个 detector 对自己的独立 mean-rate matched-fixed。多幅度全程通过率差 −0.1059 pp，95% CI [−0.1267,−0.0873]；固定 d=0.40 为 −0.1037 pp，CI [−0.1240,−0.0849]。多备择没有消除动态门控相对固定更新率的负效用。

逐条件方向异质：多幅度在 stationary clean proxy 比固定 0.40 低 0.0267 pp（CI [−0.0531,−0.0004]），在 stationary noisy proxy 高 0.0409 pp（CI [+0.0205,+0.0629]）；两个 mapping-shift proxy 条件方向为正但各自区间跨零。ideal 条件差异都接近零。宏观 +0.007 pp 不能解释成稳定、普遍的 detector 优势。

### 报警没有转化为 ideal mapping-change detection

多幅度 episode-max 阈值 τ=13.7615，固定 d=0.40 阈值 τ=13.0351。Evaluation 中多幅度 stable condition 的 episode-any-alarm 比例：

| Stable 条件 | Any-alarm |
|---|---:|
| clean / ideal | 0.024% |
| clean / historical proxy | 12.305% |
| noisy / ideal | 0.195% |
| noisy / historical proxy | 8.765% |

pooled calibration 目标是 5%；按 proxy/ideal 子群分别看，误报高度不均。切换后、前半段未报警的 episode 中，ideal 条件检测为 0%（clean mapping shift）与 0.073%（noisy shift）；proxy 条件约 9.41% 与 6.95%。候选平均更新率 0.50349，几乎等于默认 0.5。多幅度分数没有使 ideal 条件发生实际动态更新。

### 最大证据分数不能区分稳定与变化

用每条 episode 的 max_t max_d C_t(d) 当作变化分数，比较同 reliability / feedback mode 下的 stable 与 shift episodes：

| 对照条件 | Stable 平均 max score | Shift 平均 max score | AUC |
|---|---:|---:|---:|
| clean / ideal | 2.854 | 2.980 | 0.531 |
| clean / proxy | 8.358 | 8.529 | 0.505 |
| noisy / ideal | 5.131 | 5.299 | 0.528 |
| noisy / proxy | 8.430 | 8.679 | 0.517 |

AUC 以 episode 为单位，通过所有 stable/shift episode 对的排序概率计算；0.5 表示该分数不能区分两类。各个下降幅度单独计算也约为 0.49–0.54。变化环境的 max score 均值略高，但与稳定分布高度重叠，解释了为何 pooled 95% 阈值触发不了 ideal shift。

## 逐步数学诊断

在 evaluation 的 mid_episode_mapping_shift__ideal_correct 条件，t=59 前模型和真实通过率约为 p0=0.778、q=0.857。切换 t=60 后，真实通过率降至 q=0.465，但 observation 前预测仅 p0=0.501。所选动作落在模型历史较弱的 cue-action 单元，Bernoulli null 已经预测约 0.5；真实反馈相对该预测只低 0.035，无法形成强证据。

四个幅度在 t=60 的平均单步 log-LR：

| d | p1(t=60) | 平均 ell(t=60) | 后续现象 |
|---:|---:|---:|---|
| 0.05 | 0.451 | +0.0097 | t=61 起转负，峰值 C 约 0.21 |
| 0.10 | 0.401 | +0.0012 | t=61 起转负，峰值 C 约 0.29 |
| 0.20 | 0.302 | −0.0535 | 证据不足，峰值约 0.40 |
| 0.40 | 0.103 | −0.4893 | 备择与实际下降幅度失配，峰值约 0.53 |

多幅度处理了固定 d=0.40 过大的单步方向问题：d=.05/.10 会在 t=60 给出略正证据；但证据量仍很小。agent 的通过率 t=61 已回升到 0.574，t=65 到 0.814；模型 p0 也从 0.501 更新到 0.721。负反馈只形成一两个弱信号步，episode CUSUM 峰值远低于阈值 13.76。逐幅度 C 轨迹显示，t=60 的 family max 仍常由先前累积较大的 d=.40 贡献。

Round 16 不是“只需把下降幅度调小”。当前 Bernoulli 成功率似然没有表达 cue、action 与 feedback 间的映射关系：它在新组合处把 null 预测拉回约 0.5，提前吸收了部分切换下降；策略又在约 10 步内恢复，减少持续同向证据。

## 相关方法检索

1. D. Siegmund and E. S. Venkatraman (1995), “Using the Generalized Likelihood Ratio Statistic for Sequential Detection of a Change-Point,” The Annals of Statistics. DOI [10.1214/aos/1176324466](https://doi.org/10.1214/aos/1176324466)。未知 post-change 参数下的 GLR 序贯检测；Round 16 是有限下降幅度格点适配。
2. S. I. M. Ko, T. T. L. Chong, and P. Ghosh (2015), “Dirichlet Process Hidden Markov Multiple Change-point Model,” Bayesian Analysis. DOI [10.1214/14-BA910](https://doi.org/10.1214/14-ba910)。将 HMM 用于多变化点建模；原文不是本项目的 mapping detector。
3. Yiwei Fan and Xiaoling Lu (2020), “An online Bayesian approach to change-point detection for categorical data,” Knowledge-Based Systems. DOI [10.1016/j.knosys.2020.105792](https://doi.org/10.1016/j.knosys.2020.105792)。类别分布的在线 Bayes 检测方向，较 Bernoulli 总通过率更贴合 cue-action 类别结构。
4. J. Kohlmorgen (1999), “Fast change point detection in switching dynamics using a hidden Markov model of prediction experts,” ICANN '99. DOI [10.1049/cp:19991109](https://doi.org/10.1049/cp:19991109)。用 HMM 组织多个预测专家处理 switching dynamics。
5. Page (1954) 的 CUSUM 和 Round 15 Platt calibration 仍作为已有方法参照；不把改写的 CUSUM 递推声称为新理论。

## 下一轮：结构化映射似然诊断

下一轮不改校准器或下降幅度，改查“成功率下降”是否遗漏了更直接的结构信号。先以 oracle-parameter diagnostic 为上界：检测器知道仿真生成器的 cue reliability、目标转移噪声和反馈 q 参数，但不能读取隐藏目标、切换时刻或 drift 标签；运行期只读取 cue、动作、二元 feedback。参数访问范围必须写进结果，不能把这个 diagnostic 当成公平部署比较或最终候选。

检测器将使用潜在目标 z_t 与映射状态 k_t 的联合 HMM：
- 目标按项目环境的 Markov 转移更新；
- cue likelihood 由 reliability 与映射假设决定；
- 二元 feedback likelihood 由当前 action 是否等于潜在目标及 q 决定；
- 映射状态用 hazard 转移；
- 同一观测世界下与独立更新率 fixed 和既有 detector 对照。

如果正确结构模型仍无法区分 shift/stable，说明轨迹信息弱或策略适应过快；若 oracle 参数下可区分，再单独测试从稳定校准数据估计这些参数。

## 文件和结果

- 设计：[ROUND16_GENERALIZED_CUSUM_DESIGN.md](ROUND16_GENERALIZED_CUSUM_DESIGN.md)
- 正式运行器：[round16_generalized_cusum.py](round16_generalized_cusum.py)
- 正式输出：[run_20261129_round16_generalized_cusum](run_20261129_round16_generalized_cusum)
- 逐幅度诊断：[round16_alternative_step_diagnostics.csv](run_20261129_round16_generalized_cusum/round16_alternative_step_diagnostics.csv)、[round16_alternative_episode_diagnostics.csv](run_20261129_round16_generalized_cusum/round16_alternative_episode_diagnostics.csv)

