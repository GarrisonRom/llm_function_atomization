# Round 20 结果：后验预期通过效用记忆目标

## 本轮只检验什么

Round 19 发现 posterior-correctness target 提高动作准确率，却在 noisy historical-proxy mapping shift 中降低通过率。Round 20 只把目标从“动作符合潜在目标的概率”改成“动作符合目标的后验概率 × 该类别估计通过率” (\hat q_a r_t)。两支共用冻结 Round-18 MAP-EM 参数、HMM 似然和 alarm gate。

数学定义、变量、边界情况、逐式对应伪代码及已核验的文献定位见 [Round 20 设计](ROUND20_POSTERIOR_EXPECTED_PASS_DESIGN.md)。执行器是 [round20_posterior_expected_pass.py](round20_posterior_expected_pass.py)。

## 实验规模和证据来源

- 两个分支：`posterior_correctness`、`posterior_expected_pass`；相同 evaluation world seeds。
- 每情景 forecast calibration、threshold calibration、rate calibration 各 512 episodes；dev 2,048；最终 evaluation 4,096；episode-level paired bootstrap 1,000 次。
- 四个基础 world × 两种反馈模式，共 8 个情景。主要分析单位是配对 episode。情景内重采样 episode 后，宏值对 4 个基础 world 等权，并在每个 world 内联合重采样两种反馈模式。
- 原始来源是 `run_20261129_round20_posterior_expected_pass/posterior_expected_pass_minus_posterior_correctness_evaluation.csv`：`difference`, `ci95_low`, `ci95_high`。表中通过率与准确率换算为百分点（pp）；Brier 保持原单位。
- calibration/dev/evaluation 的实际计数、stage seeds、参数文件散列和运行环境见运行根目录 `metadata.json`。控制器只接收去掉 validation-only truth 的 Round-18 参数快照。

## 主要结果：后验预期通过目标改善通过率，尤其是 noisy proxy

`posterior_expected_pass − posterior_correctness` 的最终配对 evaluation：

| 情景 | 全程通过率差（pp） | 95% CI（pp） | 动作准确率差（pp） | 95% CI（pp） |
|---|---:|---:|---:|---:|
| Stable clean / ideal | +0.004 | [−0.001, +0.010] | +0.004 | [−0.001, +0.010] |
| Stable clean / proxy | +0.093 | [+0.035, +0.151] | −0.437 | [−0.502, −0.369] |
| Stable noisy / ideal | +0.011 | [−0.008, +0.032] | +0.011 | [−0.009, +0.033] |
| Stable noisy / proxy | +0.803 | [+0.693, +0.915] | +0.037 | [−0.079, +0.151] |
| Mapping shift clean / ideal | +0.001 | [−0.004, +0.005] | +0.001 | [−0.004, +0.005] |
| Mapping shift clean / proxy | +0.102 | [+0.038, +0.165] | −0.402 | [−0.472, −0.332] |
| Mapping shift noisy / ideal | +0.016 | [−0.002, +0.035] | +0.016 | [−0.003, +0.035] |
| Mapping shift noisy / proxy | **+1.007** | **[+0.879, +1.138]** | +0.251 | [+0.113, +0.393] |
| Equal-weight macro | **+0.255** | **[+0.230, +0.278]** | **−0.065** | **[−0.089, −0.036]** |

Brier 差为 **−0.001037**，95% CI [−0.001104, −0.000973]，方向代表候选分支的通过概率预测误差更低。切换立即段通过率宏差 +0.648 pp [ +0.557, +0.740 ]，切换后早段 +0.409 pp [ +0.347, +0.476 ]，晚段 +0.420 pp [ +0.364, +0.477 ]。

候选目标在 4 个 proxy profile 的通过率都高于 correctness baseline；ideal profile 的差都很小且区间跨零。与此同时，stable clean / proxy 和 clean mapping-shift / proxy 的动作准确率下降约 0.4 pp，说明方法把策略从“更常选中潜在目标”转向“提高模拟通过率”，不是所有评价指标同时上升。

## 相对 matched-fixed 的结果

每个分支各自用独立校准数据确定 mean-rate matched-fixed：

| 动态分支 − 自身 matched-fixed | 全程通过率（pp） | 95% CI（pp） | 动作准确率（pp） | 95% CI（pp） |
|---|---:|---:|---:|---:|
| Posterior correctness | +0.785 | [+0.741, +0.828] | +2.217 | [+2.163, +2.270] |
| Posterior expected pass | **+1.039** | **[+0.997, +1.080]** | +2.152 | [+2.102, +2.202] |

这表示新目标与相同 detector 的固定更新率相比有更大的平均通过率优势。两分支的 matched-fixed 更新率约为 0.5964 与 0.5961，基本一致。但它们的阈值分别校准，且 matched-fixed 是各自策略下独立匹配的对照；因此主要 target 因果比较仍以同世界的 `expected_pass − correctness` 配对差为准。

## 失败类型和数学原因

Round 19 的核心失败类型是 **优化目标与评价效用错位**。当 (q_a) 不相同时，最大化 (r(a)=P(z=a\mid\mathcal H)) 与最大化 (q_a r(a)) 的动作排序可能不同。Round 20 的分层结果与此预测一致：4 个 proxy 情景通过率提升；动作准确率却在 clean-proxy 两个 profile 下降。因而本轮结果支持“类别可靠度需要进入记忆目标”这一机制解释。

本轮没有发现两支在 ideal profile 中有可辨别差异；这也符合估计的 (q_a\) 接近 1 时 (q_ar\approx r)。这构成机制特异性证据，但不是独立的现实验证。

本轮结果**不能**证明控制器总体优于原始 raw-feedback，因为 Round 20 主要比较正确率目标与预期通过目标，raw-feedback 的结果来自 Round 19 不同的 world seeds。不能把跨轮独立模拟均值当作配对检验。该复核已在 [Round 21](ROUND21_RESULTS_ANALYSIS.md) 完成：三臂同世界时，expected-pass 相对 raw-feedback 宏通过率 +0.828 pp [+0.794,+0.864]，noisy-proxy mapping shift 为 +0.346 pp [+0.186,+0.508]。

## 报警与控制诊断

两支在所有 mapping-shift evaluation episodes 都出现后半段报警，`second_half_detection_given_no_pre=1.0`。四个 stable profile 的任何报警率：

| Profile | Correctness | Expected pass |
|---|---:|---:|
| Clean / ideal | 4.39% | 4.37% |
| Clean / proxy | 4.10% | 4.05% |
| Noisy / ideal | 6.23% | 6.10% |
| Noisy / proxy | 5.25% | 5.42% |

报警率围绕校准目标浮动；noisy 条件约 6.1%–6.2%，存在小幅超出 5% 的 Monte Carlo 波动，不能写成零误报保证。alarm 结构本身没有变更，因此这一轮的任务差异主要来自报警后写入记忆的 target 和由此改变的策略动作分布。

## 文献定位

Round 20 实现的是 belief-state 上的一步期望任务效用，不是新 POMDP 求解算法。Smallwood & Sondik (1973) 以及 Kaelbling et al. (1998) 支撑部分可观测状态的 belief 表示；Ghavamzadeh et al. (2015) 综述 Bayesian RL 的不确定模型与决策；Sutton & Barto 是模型无关 reward/TD 基线背景。完整书目信息、DOI 和与本轮实现边界见 [Round 20 设计](ROUND20_POSTERIOR_EXPECTED_PASS_DESIGN.md)。

这是一项固定有限状态环境、冻结估计参数和旧 SFT proxy 条件下的仿真消融。proxy 来源标签本身明确为探索性评分，不是验证过的真实任务效用。因此结果支持的是机制内的因果干预结论，不支持真实模型、用户或通用认知/情感结论。
