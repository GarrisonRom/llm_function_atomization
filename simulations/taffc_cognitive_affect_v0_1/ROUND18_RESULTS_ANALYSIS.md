# Round 18 结果：稳定校准估计的结构 HMM

## 研究问题与边界

Round 17 的 HMM 在知道仿真器参数时，几乎完全区分了 stable 与 abrupt mapping shift。Round 18 只撤掉这项参数 oracle：从独立的 stable calibration 序列估计 cue reliability \(\rho\)、目标转移率 \(\nu\) 和反馈通过率 \(q_z\)，再用于独立 episode。Round 17 exact-parameter HMM 同随机世界作为上界；Round 16 多幅度 CUSUM 和单一 \(d=.40\) CUSUM 作为对照。

该实验是数学仿真结果。潜在状态是机制模型中的变量，不是 AI 的真实情感。

## 方法及复现条件

完整参数、公式、逐步伪代码和文献基线见 [Round 18 设计](ROUND18_ESTIMATED_PARAMETER_HMM_DESIGN.md)，运行器为 [round18_estimated_parameter_hmm.py](round18_estimated_parameter_hmm.py)。

- 四种已知校准 profile（clean/noisy × ideal/proxy）各用 512 条独立 episode，每条 120 步做四起点 MAP-EM。拟合器只看 cue、action、binary feedback；隐藏目标不输入拟合器。
- 拟合、forecast 校准、报警阈值、更新率、dev 和 evaluation 使用不同 stage seeds。
- Dev 每个情景 2,048 episodes；最终 evaluation 每个情景 4,096 episodes；1,000 次 bootstrap。估计 HMM、oracle HMM、多幅度和固定幅度三支对照具有相同 evaluation world seeds。
- 每种 detector 独立校准 5% pooled episode FWER 阈值和自己的 mean-rate matched-fixed 对照。
- 统计单位是 episode；宏结果保持四个基础 world 内的配对，再对两种反馈模式联合重采样并让四个基础 world 等权。

## 参数估计

| Profile | \(\hat\rho\)（真值） | \(\hat\nu\)（真值） | \(q\) 的 MAE |
|---|---:|---:|---:|
| clean / ideal | 0.81991 (0.82) | 0.04046 (0.04) | 0.00015 |
| clean / proxy | 0.82023 (0.82) | 0.04059 (0.04) | 0.00110 |
| noisy / ideal | 0.57958 (0.58) | 0.12074 (0.12) | 0.00060 |
| noisy / proxy | 0.57877 (0.58) | 0.12137 (0.12) | 0.00269 |

四种 profile 的 4 组 MAP-EM 都收敛；最少的“目标类别正确动作有效暴露数”约 6,269，其他类别更多。ideal 条件的 \(q_z\) 真值为 1，估计约为 0.9993–0.9999；这是 Beta 先验与严格内点概率约束的结果。

## 检测结果：移除 oracle 后仍保留

| stable / shift 配对 | episode-max AUC | stable any-alarm | shift 检出（无提前报警条件下） | 首次报警延迟中位数 |
|---|---:|---:|---:|---:|
| clean / ideal | 1.000 | 4.96% | 95.65% | 3 步 |
| clean / proxy | 1.000 | 4.64% | 96.31% | 4 步 |
| noisy / ideal | 1.000 | 5.71% | 96.00% | 9 步 |
| noisy / proxy | 1.000 | 5.44% | 96.02% | 10 步 |

AUC 比较每组 stable episode 与对应 shift episode 的 episode-max \(S\) 排序概率；统计样本单位是 episode。首次报警延迟相对仿真切换时刻 \(t=60\)，中位数以报警 episode 计算。稳定误报围绕预设 pooled 5% 目标，但按条件仍有约 4.6%–5.7% 的波动；这不是零误报保证。

估计 HMM 对 oracle HMM 的评价总通过率宏差为 **−0.000003**，episode 配对 95% CI **[−0.000024, +0.000016]**；accuracy、切换后早段/晚段和 Brier 的差异也都很小，区间跨零。就该仿真、这些校准 profile 和此校准样本量而言，没有看到估参数造成可分辨的检测/控制损失。参数估计步骤不是当前主瓶颈。

## 任务效用：有小幅整体收益，也有清楚的失败情景

estimated HMM 相对自身 mean-rate matched-fixed：

| 指标 | 配对宏差 | 95% CI |
|---|---:|---:|
| 全程通过率 | +0.216 pp | [+0.186, +0.247] pp |
| 动作准确率 | +0.131 pp | [+0.095, +0.166] pp |
| 切换立即段通过率 \([60,70)\) | −0.517 pp | [−0.610, −0.425] pp |
| 切换后早段通过率 \([70,90)\) | +0.509 pp | [+0.419, +0.605] pp |
| 切换后晚段通过率 \([90,120)\) | +0.675 pp | [+0.586, +0.773] pp |

pp 是百分点。总体提升真实但绝对量小；它主要来自切换后的持续恢复，代价是最初十步适应较慢。情景方向并不相同：

- clean ideal shift：全程 +0.551 pp；切换后早段 +1.588 pp、晚段 +1.436 pp。
- clean proxy shift：全程 **−0.328 pp**；切换后早段 **−0.814 pp**、晚段 **−0.767 pp**。
- noisy ideal shift：全程 +1.289 pp；切换后晚段 +3.540 pp。
- noisy proxy shift：全程 +0.525 pp；切换后晚段 +1.777 pp。

因此不能概括成“检测更强就必然提高所有条件的任务质量”。clean proxy shift 是需要解释和修复的失败类别。

## 为什么怀疑记忆目标，而不是检测分数

1. **估计瓶颈已被排除到当前可辨分辨率。** Estimated 与 oracle 的参数误差很小、预测轨迹及行为差也很小；不能再把 clean proxy shift 的负收益归因于估参。
2. **变化信号可用。** clean proxy shift 在切换后平均几步内报警，且该情景 4,096 条 evaluation episode 的条件检测率约 96.3%。这不是“检测器没发现变化”。
3. **报警触发的是同一个未校准记忆目标。** 当前更新把任何 \(b=0\) 都编码为 \(-1\)：\(m'=(1-\eta)m+\eta(2b-1)\)。然而仿真 proxy 的正确动作通过率按目标类别明显不同；Produce 的 \(q_0\approx0.4995\)，其余类别约为 .97–.996。即使动作正确，目标 0 也约一半时间回传未通过。故原更新把“正确动作但随机未通过”与“错误动作”当作同一负证据。报警后 \(\eta\) 可升到 .95，这会放大这个反馈编码的差异。
4. **证据只是机制线索，不是因果证明。** 情景结果与“高更新率 × 异方差/类别不均反馈 × 原始二元 target”相符，但 Round 18 没有单独干预反馈更新方程；下一轮要只改这一项验证。

宏观上，各 detector 相对自身 matched-fixed 的结果是：estimated HMM **+0.216 pp**（95% CI [+0.186,+0.247]），多幅度 CUSUM **−0.114 pp**（[−0.134,−0.095]），固定 .40 CUSUM **−0.104 pp**（[−0.122,−0.085]）。HMM 结构似然在当前仿真里比总成功率下降似然更能抓到 mapping shift；但宏观数字不能掩盖各 profile 的方向差异。

## 参考方法及其与本实验的关系

- Baum, Petrie, Soules & Weiss (1970), HMM 最大似然与 EM 经典递推，DOI [10.1214/aoms/1177697196](https://doi.org/10.1214/aoms/1177697196)。
- Rabiner (1989), HMM forward-backward 与参数学习教程，DOI [10.1109/5.18626](https://doi.org/10.1109/5.18626)。
- Cappé (2011), online HMM EM，DOI [10.1198/jcgs.2011.09109](https://doi.org/10.1198/jcgs.2011.09109)。本轮用稳定校准 batch MAP-EM，不声称复现 online EM。
- Fan & Lu (2020), categorical online Bayesian change-point detection，DOI [10.1016/j.knosys.2020.105792](https://doi.org/10.1016/j.knosys.2020.105792)；Kohlmorgen (1999), switching dynamics HMM prediction experts，DOI [10.1049/cp:19991109](https://doi.org/10.1049/cp:19991109)。它们是检测方法路线参照，本代码不是论文算法的完整复现。
- Page (1954), CUSUM，DOI [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100)，为 Round 16 的序贯似然对照背景。

Round 18 不是认知或情感心理学实证，不支持“模型真的具有情感”或对真实人类效果的断言。

## 下一轮：只改记忆更新目标

候选修改用过滤后的映射 HMM 给出的后验正确动作概率 \(r_t=P(z_t=a_t\mid s_{0:t},a_{0:t},b_{0:t})\) 替代原始 pass 标签：

\[
m_{t+1}[s_t,a_t]=(1-\eta_t)m_t[s_t,a_t]+\eta_t(2r_t-1).
\]

在切换世界中，该更新使用已估计的 \((\hat\rho,\hat\nu,\hat q)\) 与当前映射状态后验；无需把隐藏目标输入 controller。下一轮固定 HMM 证据结构与门控公式，只比较 raw-feedback target 与 posterior-correctness target，并让两支分别校准稳定 FWER 与 matched-fixed 更新率。需报告 clean-proxy 负收益是否消失，同时检查稳定条件和各切换条件，不以宏平均单独判胜负。

该更新是待检验的控制假设：后验可能错配模型，所以还需保留固定率对照，并检查校准概率与行为轨迹。

