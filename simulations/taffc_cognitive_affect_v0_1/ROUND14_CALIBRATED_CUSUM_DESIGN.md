# Round 14：先校准预测概率，再积累序贯似然证据

## 动机与本轮唯一干预

Round 13 在独立评价中，Page predictive CUSUM 相对均值更新率匹配固定方法的宏通过率差为 −0.099 个百分点，95% CI [−0.119,−0.082] pp；动作准确率差为 −0.126 pp。stable pooled episode-any-alarm 约 5.38%，但四个 stable 子情景不一致。更关键的是 CUSUM 的零假设预测概率与反馈均值在不同 outcome/proxy 条件下方向不一：ideal 条件大多低估约 3.5–14.9 个百分点，proxy 条件则会低估或高估。CUSUM 因此可能在累积预测误差，而非变化证据。

Round 14 只增加一个**预测概率校准子模块**。从一个独立的、只含 stationary 场景的校准集拟合单调 logistic (Platt) 映射，把 BOCPD 原始预测概率映射成校准概率；随后把校准概率输入 Round 13 原有似然比及 Page CUSUM。BOCPD 内部的 Beta 状态和 run-length 更新仍使用原始分支预测，避免将概率校准倒灌进改变点状态。CUSUM alternative、累计式、更新率函数及实验对照不变。因报警信号分布改变，阈值在另一组稳定 calibration episodes 上重新估计。

本轮检验：**预测失准是否是 Round 13 的主要失败原因？** 若单调概率校准改善独立 episode 的 Brier/bias，但稳定与切换仍难区分，失败就不在平均概率刻度，而在观测/备择似然的结构或可识别信息。

## 预测和校准公式

### 原始延续概率

每个 episode 的 BOCPD 状态沿用 Round 12：运行长度 posterior \(R_{i,t}(r)\)，shape \([E,121]\)；每个运行长度分支有 16 个 cue-action 单元的 Beta 统计量 \(\alpha,\beta\)，shape \([E,121,4,4]\)。对当前观测 \(s_{it}\) 与所选 \(a_{it}\)，原始预测为

\[
p^{raw}_{it}=
\operatorname{clip}\left(
\sum_{r=0}^{t-1}R_{i,t-1}(r)
\frac{\alpha_{i,t-1,r,s_{it},a_{it}}}
{\alpha_{i,t-1,r,s_{it},a_{it}}+
 \beta_{i,t-1,r,s_{it},a_{it}}},
10^{-6},1-10^{-6}\right).
\tag{1}
\]

这是看到本步反馈前，根据当前 cell 的旧统计量得到的 prequential 概率。BOCPD posterior 更新仍然直接使用原始分支 Beta 均值 \(\mu_{itr}\) 的 Bernoulli 似然，完全不使用 \(p^{cal}\)。

### 单调 Platt 概率映射

令 \(x_{it}=\operatorname{logit}(p^{raw}_{it})\)。校准后的零假设概率：

\[
p^{cal}_{it}=
\sigma(c_0+c_1x_{it}),\qquad c_1\ge0.
\tag{2}
\]

\(c_1\ge0\) 保证映射单调，不会把高预测变成低预测。拟合数据是独立 forecast-calibration 阶段中的**四个 stationary 条件**，每条件 512 episode、每条 120 步；不使用切换世界，不使用 dev/evaluation 数据。由于每个条件同样 episode 数和 horizon，每个观测权重相等，等价于四条件等权。

参数为 logistic negative log likelihood 的最小值：

\[
(c_0^\*,c_1^\*)=
\arg\min_{c_0\in\mathbb R,c_1\ge0}
-\sum_{(i,t)\in\mathcal C_{stable}}
\left[b_{it}\log p^{cal}_{it}
+(1-b_{it})\log(1-p^{cal}_{it})\right].
\tag{3}
\]

代码用 Newton–Raphson 更新。令 \(x_i=[1,\operatorname{logit}(p_i^{raw})]^T\)、\(\theta=[c_0,c_1]^T\)、\(q_i=\sigma(x_i^T\theta)\)，梯度与 Hessian（仅对斜率加极小 ridge \(\lambda=10^{-8}\)）：

\[
g=X^T(q-y)+\lambda(0,c_1)^T,\quad
H=X^T\operatorname{diag}(q(1-q))X+
\lambda\operatorname{diag}(0,1),
\tag{4}
\]
\[
\theta\leftarrow\theta-H^{-1}g.
\tag{5}
\]

最多 100 步；最大坐标更新绝对值小于 \(10^{-9}\) 即收敛。为保证单调，若所得 slope 非有限或小于 0，则使用 intercept-only 的退化模型 \(c_1=0,c_0=\operatorname{logit}(\bar b)\)。数值输入先 clip 到 \([10^{-6},1-10^{-6}]\)，linear predictor clip 到 [-30,30]。若 calibration outcomes 只有一个类别或有效观测少于 2 条，停止并报错。

Round 14 同时记录 \(p^{raw}\)、\(p^{cal}\)、独立校准与评价 Brier、bias，直接检查这一步是否改善了预测质量。

## 似然比、CUSUM 与门控（其余固定）

固定下降备择（与 Round 13 相同）：

\[
p^{alt}_{it}=\operatorname{clip}(p^{cal}_{it}-0.40,0.05,0.95).
\tag{6}
\]

本步观察 \(b_{it}\) 后，低通过率备择相对校准后延续模型的 log likelihood ratio 增量：

\[
\ell_{it}=b_{it}\log\frac{p^{alt}_{it}}{p^{cal}_{it}}
+(1-b_{it})\log\frac{1-p^{alt}_{it}}{1-p^{cal}_{it}}.
\tag{7}
\]

Page 单侧 CUSUM：

\[
C_{it}=\max(0,C_{i,t-1}+\ell_{it}),\quad C_{i,-1}=0.
\tag{8}
\]

在另外一批稳定阈值校准 episodes 中，固定 gate_gain=0（因此 memory 更新恒为 \(\eta=0.5\)），得到每 episode 极值 \(M_i=\max_{0\le t<120}C_{it}\)。合并四个 stable 条件，取 higher 经验 95% 分位：

\[
\tau=\widehat Q^{higher}_{.95}(\{M_i\mid i\in\mathrm{stable\ threshold\ calibration}\}).
\tag{9}
\]

报警使用严格阈值 \(A_{it}=\mathbf1[C_{it}>\tau]\)。独立 evaluation stable 条件报告实际 episode-any-alarm；它们不参与调阈值。

门控及 memory update 沿用 Round 13：

\[
\eta_{it}=\operatorname{clip}\left(
0.5+0.45\max(C_{it}-\tau,0),0.02,0.95\right),
\tag{10}
\]
\[
m_{i,t+1}[s_{it},a_{it}]
=(1-\eta_{it})m_{it}[s_{it},a_{it}]
+\eta_{it}(2b_{it}-1).
\tag{11}
\]

本轮中，原始 \(\mu_{itr}\) 仍负责按 Round 12 更新 run-length posterior 和 Beta 统计量；式 (2) 只改变式 (7) 的 predictive likelihood-ratio 输入及后续 CUSUM。当前 action 先按旧 memory 选，不能读取本步 outcome。

### 为什么校准有数学动机，仍不保证成功

若 \(p^{cal}\) 真是当前条件下的零假设概率，则

\[
\mathbb E_0[\ell\mid\mathcal H_{t-1}]
=-D_{KL}(\mathrm{Bern}(p^{cal})\Vert
         \mathrm{Bern}(p^{alt}))\le0.
\tag{12}
\]

式 (12) 只在逐步条件概率校准正确时成立。Platt 映射优化的是 pooled 平均 logistic loss；它不保证各 cue/action、语言、环境或自适应策略子群都校准，也不保证时间相关被消除。episode-level threshold calibration 因此继续保留。

## 训练/校准阶段和独立样本

| 阶段 | 数据 | 数量 | 只做什么 |
|---|---|---:|---|
| Forecast calibration | 四种 stationary 条件 | 每条件 512 episode | 拟合式 (2) 单调映射；报告 raw/calibrated Brier 与 bias |
| Threshold calibration | 四种 stationary 条件，新 seeds | 每条件 512 episode | 使用已冻结 Platt 参数，按式 (9) 拟合 CUSUM 阈值 |
| Rate calibration | 八条件，新 seeds | 每条件 512 episode | 估计 candidate 的平均 \(\eta\)，冻结均值匹配固定率 |
| Dev | 八条件，新 seeds | 每条件 2,048 episode | 过程诊断 |
| Evaluation | 八条件，新 seeds | 每条件 4,096 episode | 独立主指标、检测、误报和预测校准 |

base seeds 为 forecast=2026112951，threshold=2026112952，rate=2026112953，dev=2026112954，evaluation=2026112955。条件 seed 由原 world_seed 函数根据 base scenario 名派生；同一 base 的 ideal/proxy 两种 mode 共享世界种子，不同阶段 seed 集合不重叠。所有方法同条件共享随机 world 和外部随机数。

如果 forecast calibration 轨迹被用于估计 Platt 参数，它只能用于拟合；它的 Brier 是训练内诊断。判断校准是否泛化要看 threshold calibration 或 evaluation 的独立逐 episode预测误差。阈值 calibration 不能回过头修改 Platt 参数。

## 对照与指标

- Candidate：calibrated-forecast Page CUSUM。
- matched_fixed：独立 rate calibration 上 candidate 八条件平均更新率的等权均值，温度相同；不匹配报警时点。
- r8_anchor：原参数与实现冻结复现。
- 主效用：candidate 减 matched-fixed 的 episode 全程通过率；同时报正确动作率。episode 先汇总全段/窗口比例，再作配对 bootstrap。
- 时间窗：[30,60)、[60,70)、[70,90)、[90,120)。变化点是仿真隐藏的 t=60，只用于事后分析。
- 误报/检测：stable evaluation episode-any-alarm；动态场景 t<60 假报警、t≥60 报警、前段无报警 episode 的后段检测率、首次后段报警偏移。
- 预测校准：每 episode 分别算 raw Brier 与 calibrated Brier，并报 prediction bias。两者使用同一 candidate 轨迹上的同一反馈序列，只换概率映射，因此可配对比较；同时记录基线 forecast 但不把它当作同一预测模型。
- 更新动态：平均 \(\eta\)、trigger fraction、episode-any-alarm。若平均 \(\eta\) 仍接近 0.5，描述为信号对更新弱。
- 所有效应区间以 episode 配对 bootstrap 1,000 次；宏区间在四个固定 base world 内联合重采样 ideal/proxy 对，再等权平均。120 个时间步不是独立样本。

## 与公式一一对应的逐步伪代码

~~~text
输入：stationary forecast-calibration worlds、threshold/rate/dev/evaluation worlds
状态：每 episode memory[E,4,4]；R[E,121]；alpha,beta[E,121,4,4]；
     CUSUM[E]；全局 T=120
超参数：H=.01, delta=.40, floor=.05, eta0=.5, kappa=.45

# A. 独立 stationary forecast calibration
for 四个 stationary 条件:
  用固定 eta=.5 的 monitor 运行每个 calibration episode
  每步先从旧 BOCPD 状态计算 p_raw（式 1），再看到 outcome b
  保存对 (p_raw,b)；本阶段不允许切换场景进入拟合
用式 (2)-(5) 在 pooled stable 观测上拟合 c0,c1，若 slope<0 则 c1=0
保存校准参数；不可用 threshold/dev/evaluation 反馈再改它

# B. 独立 threshold calibration
for 四个 stationary 条件的新 seed:
  用冻结 c0,c1 得到 p_cal（式 2）
  计算 p_alt、ell、CUSUM（式 6-8）
  gate_gain=0，因此 memory 仍 eta=.5
  每 episode 保存 max_t C
tau=pooled higher quantile(.95, episode maxima)             # 式 9

# C. 独立 rate calibration
for 八个条件的新 seed:
  candidate 按式 (1)-(8) 产生 signal，按式 (10)-(11) 更新 memory
  每条件求 mean episode eta；八条件等权平均作 fixed eta

# D. Dev 和 evaluation
for 每个条件:
  在相同外部 world 分别运行 calibrated-CUSUM、matched-fixed、R8 anchor
  保存 raw p、calibrated p、LLR、CUSUM、threshold trigger、eta
  每 episode 算任务指标及 raw/calibrated Brier
  按同 episode 配对差 bootstrap；evaluation 不能再用来调 Platt 或 threshold
~~~

对应关系：步骤 A 的 p_raw 对式 (1)，映射拟合对式 (2)–(5)；步骤 B 对式 (6)–(9)；步骤 C/D 对式 (10)–(11)。空 calibration set、单一结果类别、非有限 Newton 迭代、CUSUM NaN/Inf 或 BOCPD normalizer 非正都必须明确报错，不能静默修值。

## 文献定位

- John Platt. “Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.” In *Advances in Large Margin Classifiers*, 1999, pp. 61–74. Logistic/Platt calibration 的经典来源；本轮只借用 sigmoid calibration 形式，不是 SVM 分类。
- Alexandru Niculescu-Mizil and Rich Caruana. “Predicting Good Probabilities with Supervised Learning.” *Proceedings of ICML*, 2005. <https://doi.org/10.1145/1102351.1102430>. 讨论监督概率预测及校准；支持将概率质量和任务结果分开评价。
- E. S. Page. “Continuous Inspection Schemes.” *Biometrika*, 41(1–2):100–115, 1954. <https://doi.org/10.1093/biomet/41.1-2.100>. 单侧累计证据的 CUSUM 背景。
- Ryan Prescott Adams and David MacKay. “Bayesian Online Changepoint Detection.” arXiv:0710.3742, 2007. <https://arxiv.org/abs/0710.3742>. Round 12 的 run-length forecast state 来源；Round 14 不改其 posterior 更新。

## 结果解释边界

概率校准只处理 \(p^{raw}\) 到事件频率的单调刻度，不自动修复自适应采样、反馈噪声、alternative 错误或跨条件异质性。只有 independent evaluation 上 raw-to-calibrated Brier 有稳定改善，且报警发生率受控、主任务效用不劣，才支持“概率刻度失准是可修正问题”。若 Brier 改善而 CUSUM 仍不能区分 stable/shift，则问题更可能在变化备择、条件似然或仿真反馈的可识别性。历史 SFT proxy 仍不是语义质量真值。
