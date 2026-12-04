# Round 15 独立确认结果与失败分析

## 本轮回答的问题

本轮比较三个概率映射：identity、单调 Platt 和单调 Beta calibration。除此之外，BOCPD 状态、下降型 Page CUSUM、报警阈值协议、记忆门控、环境、匹配固定率对照都沿用 Round 14。独立确认使用新阶段种子 `2026112961`–`2026112965`；每个校准、阈值、更新率阶段为 512 episodes/条件，dev 为 2,048，evaluation 为 4,096，bootstrap 1,000 次。

同一评价条件中的同一 episode 由三种校准器共享外部世界与随机数。统计独立单位是 episode；宏配对区间按四个固定基础世界分层重采样，八个条件等权。不把 120 个时间步当作独立样本。

方法公式、拟合顺序和伪代码见 [Round 15 设计](ROUND15_CALIBRATION_FAMILY_DESIGN.md)。

## 结果

### 概率预测确实变准

在四个稳定 forecast-calibration 条件上拟合映射；evaluation 在八条件等权汇总每条件 episode 级预测误差：

| 校准器 | evaluation raw Brier | evaluation mapped Brier | evaluation mapped bias |
|---|---:|---:|---:|
| Identity | 0.18137 | 0.18137 | −0.04391 |
| Platt | 0.18135 | 0.16471 | +0.00198 |
| Beta | 0.18135 | 0.16472 | +0.00198 |

Platt 相对 identity 的 paired Brier 差（identity − Platt）为 `+0.016661`，95% CI `[+0.016568,+0.016757]`；Beta 相对 identity 为 `+0.016658`，95% CI `[+0.016558,+0.016755]`。正值表示 identity 误差更高。Platt 与 Beta 的差异为 `−0.00000314`，95% CI `[−0.00001086,+0.00000467]`，未显示 Beta 的增益。

### 更准确的概率没有带来更好的适应控制

| 候选 | 全程通过率减匹配固定率 | 配对 95% CI | Candidate Brier 减固定法 Brier | 配对 95% CI |
|---|---:|---:|---:|---:|
| Identity | −0.1053 pp | [−0.1238, −0.0874] pp | +0.02380 | [+0.02349,+0.02408] |
| Platt | −0.1050 pp | [−0.1235, −0.0888] pp | +0.00715 | [+0.00683,+0.00744] |
| Beta | −0.1095 pp | [−0.1278, −0.0920] pp | +0.00715 | [+0.00684,+0.00743] |

这里的任务效用是 episode 内 120 步通过比例，先按同世界、同 episode 配对候选与其独立校准出的固定更新率，再以八条件等权宏平均。候选相对固定法的差均为负，区间均不跨零。

校准器之间的任务差却很小：Identity − Platt 的宏全程通过率差 `+0.0060 pp`，95% CI `[−0.0019,+0.0138]`；Identity − Beta 为 `+0.0068 pp`，95% CI `[−0.0012,+0.0142]`；Platt − Beta 为 `+0.0008 pp`，95% CI `[−0.0019,+0.0036]`。Platt/Beta 的校准误差显著降低，但该差异没有转换成可确认的任务效用差异。

### 误报与检测呈现明显条件不均

三种方法的阈值均以稳定 calibration episodes 的 episode 最大 CUSUM pooled higher 95th percentile 校准。评价中的稳定 proxy noisy 条件 episode-any-alarm 仍为：identity `12.50%`、Platt `7.93%`、Beta `8.23%`；稳定 clean proxy 条件分别为 `7.42%`、`9.79%`、`10.06%`。ideal 稳定条件大多接近零。因此 pooled FWER 校准不能确保子条件的误报率都约为 5%。

切换后、前半段没有报警的 episode 中，ideal 条件检测几乎为零；proxy 条件范围约 `4.1%–10.0%`（按方法和噪声变化）。候选的八条件宏平均更新率仅约 `0.5028–0.5031`，很接近默认 `0.5`，即报警对总体更新行为的改变量很小。

## 失败类型：变化备择幅度与实际反馈不匹配

候选的下降备择固定为

\[
p_{1,t}=\operatorname{clip}(p_{0,t}-0.40,0.05,0.95),\qquad
\ell_t=b_t\log\frac{p_{1,t}}{p_{0,t}}+(1-b_t)\log\frac{1-p_{1,t}}{1-p_{0,t}}.
\]

独立 evaluation 的 `mid_episode_mapping_shift__ideal_correct` 中，切换前第 59 步平均通过率为 `0.855`、模型预测 `p0=0.692`。切换后第 60 步实际通过率降到 `q=0.470`，但更新后的预测基准为 `p0=0.520`，固定备择为 `p1=0.121`。该观测的平均 log-LR 是 `−0.381`，CUSUM 未报警。

给定真实局部通过概率 `q`，上述二元 log-LR 的期望是

\[
\mathbb E_q[\ell]=q\log(p_1/p_0)+(1-q)\log((1-p_1)/(1-p_0)).
\]

在代表性点 `p0=0.52046, q=0.46997`，`p1=0.12126` 时期望约 `−0.364`。只有当通过率低于

\[
q_* = \frac{\log((1-p_1)/(1-p_0))}
{\log((1-p_1)/(1-p_0))-\log(p_1/p_0)} \approx 0.294
\]

该固定备择才给出正期望增量。实际切换后的通过率约 `0.47`，远高于 `q_*`，所以证据递推在数学上把这次中等幅度下降判为反对假设 `p1=0.12`。此外，策略收到反馈后会快速重学，切换后的低通过率是短暂的，持续证据时间很有限。

这比“校准不够好”更接近检测失败的底层原因：预测概率刻度可改进，但检测器所声称的 post-change 分布与实际下降幅度不相符；自适应控制还缩短了可累积证据的时段。此计算是对仿真生成机制和逐步轨迹的诊断，不是对真实情绪或认知状态的结论。

## 研究文献及其与下一步的关系

1. D. Siegmund and E. S. Venkatraman, “Using the Generalized Likelihood Ratio Statistic for Sequential Detection of a Change-Point,” *The Annals of Statistics*, 23(1), 1995. DOI: [10.1214/aos/1176324466](https://doi.org/10.1214/aos/1176324466)。论文明确研究未知 change point 下的 generalized likelihood-ratio sequential detection。它支持把固定单一 post-change 参数扩展为对多个候选变化幅度取最大似然比的经典路线；本文仿真适配本身不构成该方法的新理论。
2. P. K. Bhattacharya and Hong Zhou, “A generalized cusum procedure for sequential detection of change-point in a parametric family when the initial parameter is unknown,” *Sequential Analysis*, 15(3), 1996. DOI: [10.1080/07474949608836367](https://doi.org/10.1080/07474949608836367)。直接针对参数未知时的广义 CUSUM。
3. Marlo Brown, “Monitoring a sequence of Bernoulli random variables subject to gradual changes in the success rates where the success rates are unknown,” *Sequential Analysis*, 2024. DOI: [10.1080/07474946.2024.2338287](https://doi.org/10.1080/07474946.2024.2338287)。题目对象直接包括未知 Bernoulli 成功率和渐进变化，贴合二元反馈问题；本轮下一设计采用多个固定下降幅度作为有限候选族，不声称完整实现该文方法。
4. E. S. Page, “Continuous Inspection Schemes,” *Biometrika*, 41(1–2):100–115, 1954. DOI: [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100)。提供经典 CUSUM 递推基础。
5. Meelis Kull, Telmo M. Silva Filho, and Peter Flach, “Beyond sigmoids: How to obtain well-calibrated probabilities from binary classifiers with beta calibration,” *Electronic Journal of Statistics*, 11(2), 2017. DOI: [10.1214/17-EJS1338SI](https://doi.org/10.1214/17-EJS1338SI)。本轮将其 calibration family 与 Platt 作为概率刻度子模块比较；结果中 Beta 没有显示超越 Platt 的独立效用优势。

## 结论与下一轮边界

Round 15 的确认结论是：Platt/Beta 的 stationary pooled calibration 改善了预测 Brier；Platt 与 Beta 相互接近；三种校准器加到当前 Page detector 后都低于更新率匹配固定控制，且误报按反馈子条件分层不均。下一轮冻结较简单的 Platt 校准程序和所有下游模块，只把固定 `0.40` 下降幅度改为预设有限集合 `D={0.05,0.10,0.20,0.40}` 的多备择 CUSUM。若它提高检测但任务通过率仍不升，则问题会转向报警后的更新策略，而不继续改概率校准。

## 复现位置

- 正式运行器：[round15_calibration_family.py](round15_calibration_family.py)
- 正式输出：[run_20261129_round15_calibration_family_confirmatory](run_20261129_round15_calibration_family_confirmatory)
- 方法设计：[ROUND15_CALIBRATION_FAMILY_DESIGN.md](ROUND15_CALIBRATION_FAMILY_DESIGN.md)
- 早期复用种子的 pilot 有单独审计：[PILOT_SEED_AUDIT.md](run_20261129_round15_calibration_family/PILOT_SEED_AUDIT.md)
