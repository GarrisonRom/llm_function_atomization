# Round 21 结果：三种反馈记忆目标的同世界复核

## 研究问题与运行合同

Round 21 在同一批新世界中并行比较原始二元反馈、动作正确后验、后验预期通过效用三个记忆目标。唯一算法因素是写入 cue-action memory 的 (u_t)；HMM belief、冻结 Round-18 参数、alarm likelihood 和 gate 公式一致。

正式运行：每臂每情景 forecast/threshold/rate calibration 各 512 episodes，dev 2,048，evaluation 4,096；1000 次 episode-level paired bootstrap；8 个情景。三臂的 evaluation world seeds 和 episode key 全部校验一致。完整方法、公式、伪代码、种子和文献见 [Round 21 设计](ROUND21_THREE_TARGET_REPLICATION_DESIGN.md)；执行器为 [round21_three_target_replication.py](round21_three_target_replication.py)。

数值来源为运行目录的三份配对 CSV：

- `posterior_correctness_minus_raw_feedback_evaluation.csv`
- `posterior_expected_pass_minus_raw_feedback_evaluation.csv`
- `posterior_expected_pass_minus_posterior_correctness_evaluation.csv`

各情景行的 `difference`, `ci95_low`, `ci95_high` 是 candidate 减 baseline 的 episode 配对均值和 95% bootstrap 区间；全局宏行先在每个基础 world 内配对并联合 resample 两种 feedback mode，再对四个基础 world 等权。成功率和准确率数值换算为百分点（pp）；Brier 保留原始比例单位。

## 核心结果：expected-pass 在同世界中优于两种记忆目标

| 配对差 | 全程通过率（pp） | 95% CI（pp） | 动作准确率（pp） | 95% CI（pp） |
|---|---:|---:|---:|---:|
| Correctness − raw feedback | +0.551 | [+0.513, +0.586] | +2.070 | [+2.018, +2.124] |
| Expected pass − raw feedback | **+0.828** | **[+0.794, +0.864]** | **+2.022** | **[+1.973, +2.071]** |
| Expected pass − correctness | **+0.277** | **[+0.253, +0.302]** | −0.049 | [−0.074, −0.023] |

相对 raw feedback，expected-pass 全程 pass 与准确率都上升；相对 correctness，它再提高 pass，同时准确率轻微下降。这清楚显示了本研究需要区分的两个目标：提高对潜在目标的分类正确率，与提高按类别可靠度加权后的任务通过效用。

Expected-pass 的三个切换窗口通过率差：相对 raw feedback，切换立即段 +0.582 pp [+0.450,+0.710]、切换后早段 +1.122 pp [+1.033,+1.212]、晚段 +0.609 pp [+0.535,+0.681]。相对 correctness，三段分别 +0.712 pp [+0.617,+0.806]、+0.480 pp [+0.420,+0.541]、+0.419 pp [+0.367,+0.476]。

## 按 profile 看结果

`posterior_expected_pass − raw_feedback`：

| 情景 | 全程通过率差（pp） | 95% CI（pp） | 动作准确率差（pp） | 95% CI（pp） |
|---|---:|---:|---:|---:|
| Stable clean / ideal | −0.016 | [−0.034, +0.002] | −0.016 | [−0.034, +0.003] |
| Stable clean / proxy | +2.298 | [+2.196, +2.398] | +4.569 | [+4.430, +4.720] |
| Stable noisy / ideal | −0.080 | [−0.133, −0.030] | −0.080 | [−0.132, −0.027] |
| Stable noisy / proxy | +0.752 | [+0.616, +0.887] | +2.542 | [+2.383, +2.711] |
| Mapping shift clean / ideal | −0.022 | [−0.041, +0.000] | −0.022 | [−0.042, −0.003] |
| Mapping shift clean / proxy | +3.330 | [+3.208, +3.465] | +6.489 | [+6.267, +6.719] |
| Mapping shift noisy / ideal | +0.014 | [−0.043, +0.072] | +0.014 | [−0.052, +0.080] |
| Mapping shift noisy / proxy | +0.346 | [+0.186, +0.508] | +2.675 | [+2.482, +2.871] |

Expected-pass 相对 correctness 在四个 proxy profiles 的全程 pass 都上升：stable clean +0.096 pp、stable noisy +0.971 pp、clean mapping shift +0.095 pp、noisy mapping shift +1.010 pp；四个 ideal profiles 的绝对变化均不超过 0.022 pp。noisy-proxy mapping shift 上一轮的负 pass 差被修复，而且同世界对比 raw-feedback 仍为正 +0.346 pp。

理想反馈下 expected-pass 的很小负差表明它并非对所有设定严格支配 raw-feedback；但对 noisy stable 条件 −0.080 pp 的区间不跨零，提醒我们不要把主张写成每个子情景都获益。论文应报告这个小型 trade-off。

## 和 matched-fixed 的比较

各分支分别按相同流程校准自己的 matched-fixed 更新率；evaluation 的宏配对差为：

| 动态分支 − 自身 matched-fixed | 全程通过率（pp） | 95% CI（pp） | 动作准确率（pp） | 95% CI（pp） |
|---|---:|---:|---:|---:|
| Raw feedback | +0.195 | [+0.164, +0.229] | +0.111 | [+0.078, +0.147] |
| Posterior correctness | +0.746 | [+0.707, +0.791] | +2.181 | [+2.128, +2.238] |
| Posterior expected pass | **+1.023** | **[+0.985, +1.065]** | +2.133 | [+2.083, +2.186] |

三个 matched-fixed 更新率分别为 0.59657、0.59628、0.59639，几乎相等。因此本轮差异不太可能由平均记忆更新频率解释；这里仍按配对区间说明，不称为抽象的机制证明。

## 找到的数学机制与剩余失败类型

在合成 proxy 条件里，各类别 (q_a) 差异明显。仅更新 (r_t=P(z_t=a_t\mid\mathcal H_t)) 会让控制器偏向“更可能是目标”的动作；更新 (hat q_{a_t}r_t) 则偏向“后验下预期更容易通过”的动作。相同 world seeds 的结果支持这种 utility mismatch 解释：expected-pass 比 correctness 多获得 +0.277 pp 总 pass，且优势在 noisy proxy profile 更明显；理想 (q\approx1) 时两目标基本重合。

本轮仍有两个明确限制：

1. **效用来源可比性**：各操作的 (q_a) 来源于旧 SFT proxy 的成功率，不同功能的任务合同与评分器不同。它们未必是在同一效用尺度上的真实可靠度。expected-pass 的收益是相对于“把这些 proxy rates 当成真实 pass probability”的模拟设定。
2. **概率校准与效用不是同一指标**：expected-pass 对 correctness 的 episode Brier 差为 −0.0011，较好；但相对 raw-feedback 的 Brier 宏差为 +0.0055，反而更差。目标效用提高并不保证每个 pass-probability forecast 都更校准。

因此下一循环不继续换记忆 target 公式，而是检验 (q_a) 估计误差：在固定 \,\(\rho,\nu\) 与共同 worlds 下，降低 q 校准暴露量并观察 posterior expected-pass 相对 raw/correctness 的收益是否衰减或反转。这直接检验它是否依赖近乎准确的 q profile。

## 报警检查

三臂 HMM 均在 mapping-shift evaluation episodes 触发后半程检测；四个稳定情景的 `episode_any_trigger` 比例约 4.7%–6.2%。因此 Round 21 的 pass 差异与 memory target 和闭环动作轨迹相符，未发现“新 target 使 shift 完全漏检”的迹象。stable noisy 误报仍略高于 pooled 5% 校准目标，完整逐情景 alarm rate 在各分支 `evaluation_metrics.csv` 中。

## 文献定位与解释范围

Round 19–21 使用的 belief 过滤与后验效用读取来自经典 POMDP / Bayesian decision 体系：Smallwood & Sondik (1973)、Kaelbling et al. (1998)，以及 Bayesian RL survey Ghavamzadeh et al. (2015)。本项目实现的是简化的 one-step belief utility memory target，不是完整最优 POMDP，也不主张提出新的 Bayesian RL 理论。书目信息和 DOI 已列入 [Round 21 设计](ROUND21_THREE_TARGET_REPLICATION_DESIGN.md)。

所有结论仅适用于此合成环境、固定 HMM、给定 (q) profile 和当前旧 proxy 的模拟转换。没有真实语言模型、用户或心理学情感状态实验。
