# Round 19 结果：后验动作正确率更新记忆

## 研究问题与控制

Round 18 已冻结结构 HMM 参数估计。Round 19 只改变 HMM 报警后写入当前 cue-action memory 的 target：

- 对照：\(u^{raw}=2b-1\)，把实际 pass/fail 直接编码成 ±1。
- 候选：\(u^{post}=2r-1\)，其中 \(r=P(z_t=a_t\mid\) 本步 cue/action/feedback 与可观察历史\()\)，由 Round 18 estimated mapping HMM 的过滤后验计算。

两支共用同一份 Round 18 \(\hat\rho,\hat\nu,\hat q\)，不读取隐藏 goal 或 drift label，且使用相同 stage seeds/worlds。每支分别拟合 stable-only forecast Platt、5% episode-FWER 阈值和 own mean-rate matched-fixed；因为 target 变了，stable calibration trajectories 也可能变。

完整数学、变量、公式对应伪代码与边界情况见 [Round 19 设计](ROUND19_QAWARE_MEMORY_UPDATE_DESIGN.md)，执行器为 [round19_qaware_memory_update.py](round19_qaware_memory_update.py)。

## 直接结果

### correctness target 明显提高动作准确率，也提高平均通过率

posterior-correctness target 减 raw-feedback target 的 8-condition 等权宏配对差：

| 指标 | posterior correctness − raw feedback | episode 配对 95% CI |
|---|---:|---:|
| 全程 pass rate | +0.515 pp | [+0.477,+0.552] pp |
| 动作准确率 | +2.008 pp | [+1.953,+2.065] pp |
| 切换立即段 \([60,70)\) pass | −0.187 pp | [−0.326,−0.050] pp |
| 切换后早段 \([70,90)\) pass | +0.576 pp | [+0.475,+0.683] pp |
| 切换后晚段 \([90,120)\) pass | +0.096 pp | [+0.013,+0.181] pp |
| forecast Brier | +0.006407 | [+0.006280,+0.006537] |

pp 表示百分点。动作准确率的提升明显大于通过率提升，且预测 Brier 变差；这表明候选更偏向“选对潜在目标”，但不一定按仿真里的反馈通过率对齐。Brier 只评概率预测，不是控制质量的替代指标。

相对各自的 mean-rate matched-fixed，raw-feedback 动态 HMM pass rate 为 +0.222 pp（95% CI [+0.192,+0.255]）；posterior-correctness 动态 HMM 为 +0.737 pp（[+0.692,+0.780]）。后者 absolute gain 更大，但把它解释成所有 profile 普遍更好是错误的。

### 失败类型：按正确率优化，不等于按反馈通过率优化

| 情景 | Q-aware − raw pass | Q-aware − raw accuracy |
|---|---:|---:|
| stationary clean / proxy | +2.109 pp | +4.882 pp |
| mapping shift clean / proxy | +3.145 pp | +6.700 pp |
| stationary noisy / proxy | −0.205 pp | +2.421 pp |
| mapping shift noisy / proxy | **−0.749 pp** | **+2.240 pp** |
| clean / ideal shift | −0.029 pp | −0.029 pp |
| noisy / ideal shift | −0.050 pp | −0.050 pp |

最关键的新失败类别是 noisy proxy：后验正确 target 让选出的动作更常等于隐藏目标，但实际 pass 反而下降。这不再支持“所有负效果都是随机 false negative 污染”的简单说法。当前环境的 proxy 通过概率依赖目标类别 \(q_z\)；正确率把四种 goal 一视同仁，而 pass utility 是 \(P(\mathrm{pass})=P(z=a)q_a\)。如果动作分布改变了 goal 类别构成，accuracy 与 pass 就会背离。

clean proxy 条件明显改善，noisy proxy 条件 pass 下降；因此新证据指向 **目标函数与评价指标错位 / q-profile 异质性**。HMM 估参和映射检测不是这轮主要差异来源，但 memory target 还未对齐所优化的 outcome。

### 检测信号没有因 target 变化而消失

posterior-correctness 分支的 stable/shift episode-max AUC：

| 配对 | AUC | stable any-alarm | shift 检出（无提前报警） |
|---|---:|---:|---:|
| clean / ideal | 1.000 | 3.83% | 97.29% |
| clean / proxy | 1.000 | 3.44% | 97.53% |
| noisy / ideal | 1.000 | 5.20% | 97.24% |
| noisy / proxy | 0.99999 | 4.66% | 97.29% |

raw-feedback 分支 AUC 也是 1.000；stable any-alarm 为 3.69%–5.27%，shift 检出为 97.07%–97.56%。检测表现近似不变，说明 R19 的控制结果变化来自 memory target 与由此引起的策略轨迹，而不是映射证据结构的大幅改变。两支 alarm threshold 也接近（2.075 vs 2.100）。

## 数学上为什么会发生 pass 与 accuracy 背离

反馈模型是：选对目标 \(z=a\) 时 \(b\sim\mathrm{Bernoulli}(q_a)\)，选错时 \(b=0\)。因此，仿真通过率的条件期望为：

\[
\mathbb E[b\mid\mathcal H_{t-1},s_t,a_t]
=P(z_t=a_t\mid\mathcal H_{t-1},s_t,a_t)\,q_{a_t}
=\pi_t q_{a_t}.
\tag{1}
\]

R19 的 posterior-correctness target 用 \(r_t\) 更新 accuracy-like state，不乘 \(q_a\)。它能有效缓和 \(b=0\) 的不确定性，因此动作正确率升高；但当不同 action/goal 的 \(q_a\) 不同时，它和式 (1) 目标不一致。

原始 pass target 的条件期望为 \(\mathbb E[2b-1\mid\cdot]=2\pi_tq_{a_t}-1\)，在单步条件均值上已经对 pass reward 对齐。它的缺点是方差较大，尤其反馈噪声较高时，且算法的非线性 memory/softmax/门控会让“无偏噪声”仍改变闭环策略。R19 说明后验 target 改善了 accuracy 和部分 profile 的 pass，却不能仅因 posterior 更平滑就宣称更合理。

## 下一轮设计：比较 q 加权的后验预期通过效用

下一轮只改 target 的语义：从 correctness posterior \(r_t\) 改成后验预期通过效用 \(\hat q_{a_t}r_t\)：

\[
v_t=\hat q_{a_t}r_t,\qquad u^{pass-post}_t=2v_t-1,
\tag{2}
\]
\[
m_{t+1}[s_t,a_t]=(1-\eta_t)m_t[s_t,a_t]+\eta_tu^{pass-post}_t.
\tag{3}
\]

与当前 \(2r_t-1\) 相比，唯一变化是乘以冻结的 profile-specific \(\hat q_{a_t}\)。这把各 profile 下的反馈质量带回被记忆表示，并对应任务 pass utility。需要警惕 \(r_t\) 是看过本步 \(b_t\) 后的 posterior；式 (2) 是“给定后验 latent state，重复当前 action 的期望通过率”，不是本步已观察 pass 的概率。论文必须按此精确定义，不能含糊说“去噪奖励”。

新轮应以相同新 seeds 对比 correctness target 与 pass-utility target，并各自校准 stable FWER 和 matched-fixed。关键判据：

- 是否保留 clean-proxy 改善；
- noisy-proxy shift 的负差是否消失；
- accuracy 与 pass 是否重新按预定主指标取舍；
- 对 ideal profile 是否产生不必要的退化；
- 预期效用 target 与实际反馈 Brier/动作正确率是否一致。

如果 q-weighted posterior 仍不能改善 noisy-proxy pass，就停止继续加 target 变体，改为检查 \(q_z\) 估计与动作类别覆盖、完整报告目标冲突。

## 文献定位与限制

- Rabiner (1989), HMM filtering / forward-backward，DOI [10.1109/5.18626](https://doi.org/10.1109/5.18626)：提供隐状态过滤后验的标准计算方法。
- Smallwood & Sondik (1973), belief state 与部分可观测控制，DOI [10.1287/opre.21.5.1071](https://doi.org/10.1287/opre.21.5.1071)：posterior correctness 是 belief 的事件概率读出；本项目没有求完整 POMDP 最优策略。
- Round 18 的 Baum et al. MAP-EM 参数估计与稳定校准被本轮冻结；Round 19 不是新的参数估计实验。
- 本结果来自固定的四目标仿真、固定 proxy \(q_z\) 和中途一个 cyclic offset shift。它不是现实用户实验，也不是普遍强化学习改进结论。

