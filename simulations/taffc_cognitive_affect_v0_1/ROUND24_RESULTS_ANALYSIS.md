# Round 24 结果：q 的 HMM likelihood 与 utility 通道因子分解

## 运行状态和审计

Round 24 正式运行已完成，输出目录为 \`run_20261129_round24_q_pathway_factorial/\`，状态为 \`complete\`。共 31 个臂：

- 1 个 \`Lfull_Ufull\` 基线；
- 10 个 q32 split，每个包含 \`Lq32_Ufull\`、\`Lfull_Uq32\`、\`Lq32_Uq32\) 三个臂。

每个臂使用 forecast/threshold/rate calibration 各 512 episodes、dev 2,048、evaluation 4,096；evaluation 包含 8 个情景。所有臂的 world seed 一致，31 个 branch status 都是 complete；episode 数、动作/反馈计数和文件闭合检查通过。输出包括：

- \`factorial_effects_evaluation.csv\`：逐 split、逐情景、逐指标的 L 主效应、U 主效应和 L×U 交互的 episode-bootstrap CI；
- \`factorial_effects_evaluation_split_summary.csv\`：10 个 q split 的均值、样本 SD、范围；
- \`*_minus_Lfull_Ufull_evaluation.csv\`：每个因子臂相对 full/full 的逐情景配对差；
- 每个 branch 的 \`hmm_step_diagnostics.csv\`、\`evaluation_action_exposure.csv\`、\`selected_parameters.json\` 和 \`metadata.json\`。

## 主情景结果

主情景为 \`mid_episode_shift_noisy__historical_sft_proxy\`。通过率差单位为百分点（pp）；每个 q split 的 CI 是条件于该 q fit 的 episode paired bootstrap，10 个 split 的 SD 另行计算。

| 因子 | 10-split 平均差 | split SD | 范围 | 正差 split 数 |
|---|---:|---:|---:|---:|
| L：q 进入 HMM likelihood | −0.015 pp | 0.084 pp | −0.116–+0.089 pp | 4/10 |
| U：q 进入 expected-pass target | +0.065 pp | 0.038 pp | +0.014–+0.127 pp | 10/10 |
| L×U 交互 | +0.016 pp | 0.028 pp | −0.010–+0.083 pp | 6/10 |

U 因子的方向在 10 个 split 全部为正，且 6 个 split 的 episode CI 下限大于 0；L 因子的方向在 split 间正负交替，只有 3 个 split 的 episode CI 下限大于 0。交互项平均很小，只有 1 个 split 的 episode CI 下限大于 0。把三项相加得到 q32/q32 相对 full/full 的对角线效应，10 split 平均为 **+0.065 pp**，范围 **−0.084–+0.189 pp**；这与 Round 23 的 q32 联合改变结果一致地表现出 split 敏感性。

主情景中，U 的平均效应大于 L 的平均效应，且 U 的 split 间波动更小。这个结果支持“Round 23 的小幅收益主要通过 utility target 传导”的候选解释，但不构成因果定理：L 和 U 仍通过动作轨迹和重校准相互影响，交互项没有完全为零。

## 全情景宏观结果

八情景等权宏通过率差：

| 因子 | 10-split 平均差 | split SD | 范围 | 正差 split 数 |
|---|---:|---:|---:|---:|
| L | −0.0012 pp | 0.0183 pp | −0.0235–+0.0202 pp | 5/10 |
| U | +0.0156 pp | 0.0126 pp | +0.0017–+0.0365 pp | 10/10 |
| L×U | +0.0032 pp | 0.0060 pp | −0.0057–+0.0164 pp | 6/10 |

全情景宏准确率的平均效应为 L −0.0062 pp、U +0.0199 pp、交互 +0.0040 pp。宏观 Brier 差为 L +0.0027 pp、U +0.0029 pp、交互 +0.0009 pp；Brier 是预测误差，正值表示变差，不能把通过率提升直接解释为校准改善。

因此，Round 24 的最稳定结果是：把 q32 放进 utility target 的通过率效应在 10 个 split 中始终为正；把 q32 放进 HMM likelihood 的通过率效应接近零且方向不稳定；L×U 交互小于 U 主效应，但在切换噪声情景中并非严格为零。

## 为什么会出现这种结果

### 1. Utility 通道直接改变 memory target

在每一步，utility 通道使用

\[
y_t=2q^U_{a_t}p_t^L-1,\qquad
M_{t+1}(s_t,a_t)=(1-\eta_t)M_t(s_t,a_t)+\eta_ty_t.
\]

在 L 固定时，q32 对 \(q^U_{a_t}\) 的改变直接改变被访问 cue-action 单元的更新方向和幅度。因为 softmax 下一步动作从 \(M_t(s_t,\cdot)\) 产生，utility 偏差会沿 memory→action→feedback 传播。q0 是被访问较多且不可靠的类别，q0 在不同 split 的变化可以改变低效用动作被保留或抑制的程度；这解释了 U 效应方向较一致，但不能把 q0 单独视为唯一中介。

### 2. Likelihood 通道改变的是 belief 和报警证据

L 通道把 q 放入反馈发射：

\[
F(b_t\mid a_t,z_t,q^L)=
\begin{cases}
(q^L_{z_t})^{b_t}(1-q^L_{z_t})^{1-b_t},&a_t=z_t,\\
\mathbf1[b_t=0],&a_t\ne z_t.
\end{cases}
\]

它先改变后验 \(p_t^L=P(z_t=a_t\mid h_t)\)，再改变 log Bayes factor、累计报警信号和 \(\eta_t\)。这是一个间接通道：q 的变化会改变反馈解释，但动作本身又改变后续反馈和可见 cell。因此 L 的作用依赖场景和轨迹，出现正负交替并不矛盾。宏观 L 接近零说明在当前 gate 和 HMM dynamics 下，单独改变 q likelihood 没有稳定的总体通过收益。

### 3. 交互项来自乘法和闭环

utility target 同时包含 \(q^U_{a_t}p_t^L\)。因此即使 q_L 和 q_U 分开操纵，二者仍通过乘法耦合：

\[
\Delta(q^L,q^U)\approx
\frac{\partial \Delta}{\partial q^L}\delta q^L+
\frac{\partial \Delta}{\partial q^U}\delta q^U+
\frac{\partial^2 \Delta}{\partial q^L\partial q^U}\delta q^L\delta q^U.
\]

L×U 项不是额外手工奖励，而是闭环中 belief 对 utility target 的调制和动作暴露变化的结果。本轮交互均值较小，表示主导差异更接近 U 的直接 memory-target 改变；在 noisy shift 主情景中交互均值为 +0.016 pp，说明切换噪声下仍有可测的耦合痕迹。

### 4. 每臂重校准是结果的一部分

不同 q 通道会改变 calibration 阶段的预测和报警轨迹，所以每个臂重新估计 threshold、forecast calibrator 和 matched rate。主基线阈值约为 1.848；各臂阈值约在 1.820–1.872 之间，属于同一量级。故结果不是“固定 threshold 的局部导数”，而是“指定 q 通道变化经过同一校准协议后”的系统效果。若要得到固定 threshold 的机制效应，需另开一轮冻结 calibration 的实验，不能从本轮结果倒推。

## 失败类型

1. **Likelihood 不稳定：** L 主效应在 split 间正负交替，宏平均接近零；不能把 HMM feedback likelihood 宣称为稳定收益来源。
2. **收益很小：** U 主效应虽然方向一致，但宏观提升只有 +0.0156 pp，主情景 +0.065 pp，远小于 Round 20/21 的整体方法差异；它是机制线索，不是大幅性能改进。
3. **校准 split 仍是变异源：** 10 个 q32 split 来自同一有限 512-episode 池，不能当成 10 个独立数据集；split SD 反映有限校准池敏感性。
4. **指标之间不完全一致：** U 提高 pass 和 accuracy，同时 Brier 小幅上升，说明选择行为变好不等于预测概率校准变好。
5. **机制仍未完全识别：** L×U 交互不为零，且 action exposure、alarm gate 和 memory cell 更新共同变化；本轮定位了主效应大小，却没有把所有闭环中介拆开。

## 下一轮：固定校准的局部机制实验

Round 25 不再重新校准，避免 threshold 变化与通道效应混在一起。具体做法：

- 读取 Round 24 full/full 的唯一 threshold、Platt calibrator、gate 参数和 matched rate；
- 使用同一组 evaluation worlds；
- 只运行主情景和其稳定 noisy 对照，比较 full/full、Lq32/Ufull、Lfull/Uq32、Lq32/Uq32；
- 记录逐步 \(p_t^L,\lambda_t^L,S_t,\eta_t,q^U_{a_t},y_t,M_t\)；
- 计算固定 calibration 下的 L、U、L×U 效应，并与 Round 24 的重校准效应并列。

这样可以区分“通道本身改变了决策轨迹”与“通道改变后 calibration 重新选择了 threshold”。如果固定 calibration 下 U 仍稳定为正而 L 仍接近零，下一步检索和实现 q 不确定性边际化；如果差异消失，原因是重校准而不是 target 通道。
