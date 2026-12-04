# Round 25 结果：冻结校准后的 q 通道效应

## 运行和审计

Round 25 使用 Round 24 full/full 的固定 forecast calibrator、alarm threshold、gate gain、temperature 与 evaluation world seeds，只改变 noisy historical-proxy q 在两个通道中的位置。31 个 branch 全部完成：1 个 full/full 基线和 10 个 q32 split 的三种通道干预。每个 branch 使用 8 个 evaluation 情景、每情景 4,096 episodes；1,000 次 episode paired bootstrap 与 10 个 q split 的外层汇总分开保存。

输出目录：[Round 25](run_20261129_round25_fixed_calibration/)；设计：[ROUND25_FIXED_CALIBRATION_DESIGN.md](ROUND25_FIXED_CALIBRATION_DESIGN.md)。文件审计通过，status=complete，30 个 comparison CSV、factorial_effects_evaluation.csv 和 split_summary 均已生成。

## 主情景

主情景为 \`mid_episode_shift_noisy__historical_sft_proxy\`。通过率差单位为百分点（pp）。

| 因子 | 10-split 平均差 | split SD | 范围 | 正差 split 数 | episode CI 下限为正 |
|---|---:|---:|---:|---:|---:|
| L：q 进入 HMM likelihood | −0.0160 pp | 0.0831 pp | −0.1165–+0.0829 pp | 4/10 | 2/10 |
| U：q 进入 utility target | +0.0681 pp | 0.0376 pp | +0.0162–+0.1283 pp | 10/10 | 6/10 |
| L×U 交互 | +0.0160 pp | 0.0292 pp | −0.0214–+0.0798 pp | 6/10 | 1/10 |

固定校准后 U 的平均效应仍为正，数值与 Round 24 的 +0.0649 pp 接近；L 仍接近零且正负交替；交互项仍很小。这说明 Round 24 的主线结果不是由每臂重新选择 threshold 单独造成的。

## 八情景等权宏观结果

| 因子 | 10-split 平均差 | split SD | 范围 | 正差 split 数 |
|---|---:|---:|---:|---:|
| L | −0.0016 pp | 0.0182 pp | −0.0233–+0.0202 pp | 5/10 |
| U | +0.0159 pp | 0.0120 pp | +0.0016–+0.0365 pp | 10/10 |
| L×U 交互 | +0.0025 pp | 0.0061 pp | −0.0055–+0.0152 pp | 6/10 |

全情景宏准确率平均为 L −0.0066 pp、U +0.0202 pp、交互 +0.0033 pp。宏 Brier 平均为 L +0.0024 pp、U +0.0030 pp、交互 +0.0008 pp；Brier 的正值表示预测误差略增。

## 与 Round 24 对照

| 情景/效应 | Round 24：重校准 | Round 25：固定校准 |
|---|---:|---:|
| 主情景 L | −0.0150 pp | −0.0160 pp |
| 主情景 U | +0.0649 pp | +0.0681 pp |
| 主情景 L×U | +0.0155 pp | +0.0160 pp |
| 宏观 L | −0.0012 pp | −0.0016 pp |
| 宏观 U | +0.0156 pp | +0.0159 pp |
| 宏观 L×U | +0.0032 pp | +0.0025 pp |

两轮方向和量级基本一致。因而“重校准造成表面提升”没有得到支持；更具体的候选解释是：U 通道对 memory target 的直接改动产生稳定但很小的通过率收益，L 通道在当前 HMM/gate 下没有稳定的总体收益。这个结论仍是本模拟器和当前 q split 池内的机制证据，不是普适因果结论。

## 失败类型和数学解释

1. **L 通道的符号不稳定。** feedback likelihood 中的 q 改变后验 \(p_t^L\) 和报警信号，但动作又改变后续 feedback；因此 L 的边际效应随轨迹和切换条件变号。它不能作为单独的稳定改进模块。
2. **U 通道收益小但方向稳。** \(y_t=2q^U_{a_t}p_t^L-1\) 直接改变当前 cue-action cell 的更新目标，影响下一步 softmax 动作。10 个 split 都是正差，但宏观均值只有 +0.0159 pp；这更像低幅度局部修正，而不是算法级跃迁。
3. **交互很小但不为零。** \(q^U_{a_t}p_t^L\) 是乘积；L 改变 \(p_t^L\)，U 改变 q multiplier，所以交互来自乘法和后续 action exposure。主情景交互 +0.0160 pp，宏观 +0.0025 pp。
4. **准确率和 Brier 分离。** U 同时提高 accuracy，但 Brier 略增，说明行为选择改善与概率预测校准并非同一个目标。
5. **q split 仍有外层不确定性。** 10 个 split 都来自同一 512-episode calibration pool，split SD 是有限校准池敏感性，不能按 10 个独立实验做总体显著性检验。

## 数学底层原因与下一轮

当前 utility target 的局部变化为：

\[
\frac{\partial y_t}{\partial q^U_a}=2p_t^L\mathbf1[a_t=a],\qquad
\frac{\partial M_{t+1}(s_t,a_t)}{\partial q^U_a}
=2\eta_t p_t^L\mathbf1[a_t=a].
\]

因此 U 只在动作 a 被访问时更新对应 memory cell，且影响幅度与 \(p_t^L\)、\(\eta_t\) 成乘积。低 q 类别的估计误差只有在该类别被实际访问时才进入更新；这解释了为什么整体 q MAE 不直接决定收益，而 action exposure 和 gate 时序很关键。

L 通道对 posterior 的变化经过归一化 Bayes 更新：

\[
p_t^L=\frac{\sum_{h}H_t^L(h,a_t)}
{\sum_{h,z}H_t^L(h,z)},\qquad
H_t^L(h,z)\propto H_{t}^{-,L}(h,z)
O(s_t\mid h,z,\hat\rho)F_L(b_t\mid a_t,z,q^L).
\]

q_L 改变分子和分母，同时改变后续 \(S_t^L\) 与 \(\eta_t\)，所以其影响不是一个固定的线性权重。下一轮应把 q 的 plug-in 点估计改为带不确定性的 utility：

\[
\bar y_t=2\,\mathbb E_{q\sim\Pi(q\mid D)}
[q_{a_t}p_t(q)]-1,
\]

并与当前 plug-in \(2\hat q_{a_t}p_t(\hat q)-1\) 比较；若使用独立 q posterior samples，必须同时记录 posterior 生成、随机种子和计算预算。L 通道继续保留为对照，不再把它当作主要改进方向。


