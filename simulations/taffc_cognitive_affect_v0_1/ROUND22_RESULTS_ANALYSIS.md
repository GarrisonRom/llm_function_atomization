# Round 22 结果：q 校准 episode 数敏感性

## 研究问题与实现

Round 21 的 expected-pass 目标使用稳定校准得到的类别可靠度 (q_a)。Round 22 只改变 q 的稳定校准 episode 数：每 profile 取 8、32、128 个 episode，各用 3 个确定性嵌套子样本；512 个 episode 用完整数据作参照。每条 calibration episode 有 120 步，故“8 episodes”包含最多 960 步观测，不能读成只有 8 个 Bernoulli 结果。

使用 q-only MAP-EM；(\rho,\nu) 固定为 Round 18 的 stable-only MAP-EM 估计。每个 q 估计同时进入 HMM feedback likelihood 和 expected-pass memory target，其他 HMM 形式、目标公式和 gate 不变。控制器不接触 validation truth。

方法公式、变量形状、伪代码、校准 episode 子集的 hash seed 及文献出处见 [Round 22 设计](ROUND22_Q_CALIBRATION_SAMPLE_SIZE_DESIGN.md)，程序是 [round22_q_calibration_sample_size.py](round22_q_calibration_sample_size.py)。运行 metadata、q 参数、EM 轨迹、逐 episode 指标和比较 CSV 都在 `run_20261129_round22_q_calibration_sample_size/`。

## q 估计误差随校准数据增加而下降

验证真值只用于拟合完成后的诊断。每个值为 4 个 profile × 4 个动作的绝对 q 误差平均；小样本列跨三次子样本重复计算均值和重复范围，512 列是完整数据单次拟合：

| 每 profile calibration episodes | 3 次重复的 q MAE | 重复范围 | profile-action 条目 |
|---:|---:|---:|---:|
| 8 | 0.01258 | 0.01034–0.01621 | 48 |
| 32 | 0.00583 | 0.00512–0.00628 | 48 |
| 128 | 0.00228 | 0.00197–0.00280 | 48 |
| 512 | 0.00113 | 单次完整校准 | 16 |

noisy / historical-proxy profile 的平均 q MAE 分别为：8 episodes **0.02045**、32 **0.01326**、128 **0.00358**、512 **0.00269**。噪声和低可靠类别的 q 更难估。有效后验 action-state 暴露量也说明 episode 数不是观测量本身：在 n=8 子样本中，各 action 的 (N_a=\sum_{i,t}\mathbf1[a_{it}=a]\gamma_{it}(a)) 大约 52–375；n=32 约 349–1,235；n=128 约 1,494–3,636。它们是 EM 的后验加权计数，不是相互独立的样本数。

完整 n=512 的 fitted q 与诊断真值都接近；最大绝对误差是 noisy-proxy 的类别 0，0.00705。各参数值逐一保存在 `target_q_calibration_diagnostics.csv`，EM 每次迭代、expected trials/successes 保存在 `target_q_em_trace.csv`。

## 控制收益没有随 q MAE 单调变化

候选与 n=512 expected-pass 完整校准分支在相同 evaluation worlds 配对。下面每格给出 3 次子样本的百分点差 (q_n-q_{512})：

| n | 宏全程通过率差，三次重复（平均） | noisy mapping-shift proxy 通过率差，三次重复（平均） |
|---:|---|---|
| 8 | +0.007, +0.051, +0.045（+0.034） | +0.037, +0.084, +0.341（+0.154） |
| 32 | −0.008, +0.039, +0.045（+0.025） | −0.025, +0.146, +0.190（+0.104） |
| 128 | +0.028, +0.002, +0.021（+0.017） | +0.045, −0.002, −0.028（+0.005） |

宏 episode bootstrap CI 针对每个已拟合 q 分支条件化，不能当作校准子样本层级的区间。noisy-shift 各重复的 episode 级 95% CI 也有正负差异：n=32 的重复 1 为 −0.025 pp [−0.108,+0.050]，重复 2 +0.146 pp [+0.043,+0.242]，重复 3 +0.190 pp [+0.099,+0.276]；n=128 的重复 2/3 区间均跨零。只做三次 q 子样本，尚不足以估准 calibration-split 的尾部风险。

效果不随 MAE 单调收敛。尽管 q MAE 从 n=8 到 128 明显下降，宏 pass 差的平均值只是从 +0.034 到 +0.017 pp；noisy mapping-shift 的平均差从 +0.154 降至 +0.005 pp。这个分层模式很有信息：n=8/32 三个子样本中的最大改善依赖某些 q 估计 split；n=128 的结果已非常靠近 full-q branch。

## 失败类型：参数精度变好，但闭环策略收益仍随校准 split 改变

本轮确认了两层不同现象：

1. **估计层的有限样本误差**：尤其是 noisy / proxy 里的低 q 类别，少数 episode 子样本可出现明显偏差。
2. **闭环敏感性和 split 变异**：q 不仅用于 memory target (2\hat q_a r_t-1)，也用于 HMM 的 feedback likelihood，所以 q 偏差会同时改变“怎样解释反馈”和“记住什么效用”。新的 belief 影响下一动作，下一动作又决定后续 feedback 与 cell exposure。因而 q MAE 下降，不会保证单次 trajectory 逐轮单调变好；最终指标是 HMM filtering、memory update、动作 softmax 与环境反馈组成的闭环函数。

这轮发现**没有支持**“q 样本数越少，expected-pass 就越差”的简单结论。实际 n=8/32 结果在三个子样本间波动较大；三次重复的数量有限，当前更稳妥的说法是：q 参数误差随数据量下降，但策略收益/损害呈非线性，且需增加 calibration split 重复并记录 action-category exposure。

## 设计限制和下一轮

- (\rho,\nu) 用 Round 18 完整 512-episode calibration 估计，因此 n=8/32/128 是“在高质量冻结 HMM dynamics 下减少 q 的校准样本”，不是“整个 HMM 只看 n 条序列”。这是有意固定其他参数以聚焦 q，但会使小样本结果较乐观。
- q 样本重复数只有 3；每个 episode bootstrap CI 仅表示条件于该 q fit 的 evaluation Monte Carlo 波动，不表示 q calibration uncertainty。
- profile q 来自四类操作代理评分，其任务合同不可比。模型参数误差测试不能解决 proxy 定义效度问题。

下一轮应针对 noisy-proxy 的 n=32 q 子样本增加独立 split 重复，并逐条件记录动作类别占比、实际正确动作数、各 cue-action cell 更新次数与 alarm 后 eta，检验 q 偏差通过什么闭环通路影响 pass。若这类中间暴露与 q 偏差关系不稳定，就停止从三次重复推机制。

## 文献定位

q-only MAP-EM 使用 forward–backward 的潜变量期望充分统计量，定位于 Dempster, Laird, & Rubin (1977), DOI [10.1111/j.2517-6161.1977.tb01600.x] 的 EM 基础框架；模型不确定性与 belief-state 决策见 Ghavamzadeh et al. (2015), DOI [10.1561/2200000049]，以及 POMDP 基础工作 Smallwood & Sondik (1973), DOI [10.1287/opre.21.5.1071]、Kaelbling et al. (1998), DOI [10.1016/S0004-3702(98)00023-X]。本程序是标准 EM / belief 公式在本项目四状态模拟器中的实现，不宣称原创 EM 或完整 Bayesian-adaptive POMDP。
