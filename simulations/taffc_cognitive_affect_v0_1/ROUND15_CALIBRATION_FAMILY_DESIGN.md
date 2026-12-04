# Round 15：概率校准函数族的受控比较

## 研究问题

Round 14 的 Platt sigmoid 在独立评价中使 pooled raw→calibrated Brier 改善 0.01633，但 Page CUSUM 相对更新率匹配固定法仍下降 0.079 pp；ideal 与 proxy 子群的预测 bias 方向不同，单一全局映射没有同时校准所有条件。

Round 15 只研究**概率校准函数族**，比较：

1. identity / 无校准：\(p^{cal}=p^{raw}\)；
2. Platt logistic：\(\sigma(c_0+c_1\operatorname{logit}p)\)；
3. Beta calibration：\(\sigma(c+a\log p-b\log(1-p))\)。

其余不变：Round 12 的全局 BOCPD 与原始 Beta 预测状态、Round 13 的下降备择 \(p_1=\mathrm{clip}(p^{cal}-.4,.05,.95)\)、Page CUSUM、episode-FWER 阈值目标、门控函数、反馈记忆、仿真条件、共同随机流、窗口和统计量。每种校准器各自用同一 forecast-calibration set 拟合，再各自用新的阈值校准和 rate-calibration 数据拟合 \(\tau\) 与 matched-fixed rate。

这比较的是一个子模块的数学形式；它不让算法读取 ideal/proxy 模式或隐藏环境标签。所有校准映射均是 stationary calibration 轨迹中观察到的 \((p^{raw},b)\) 对训练而成。

## 数学定义

对当前 cue-action 单元，未看到 feedback 前的 BOCPD 预测为

\[
p^{raw}_{it}=\mathrm{clip}\left(\sum_rR_{i,t-1}(r)
\frac{\alpha_{i,t-1,r,s_{it},a_{it}}}
{\alpha_{i,t-1,r,s_{it},a_{it}}+\beta_{i,t-1,r,s_{it},a_{it}}},
10^{-6},1-10^{-6}\right).
\tag{1}
\]

此值在三个方法中相同定义；BOCPD 内部 run-length posterior 的似然更新仍使用各分支原始 \(\mu_r\)，校准只影响 CUSUM likelihood 输入。

### 方法 A：identity

\[
p^{cal}_A=p^{raw}.
\tag{2}
\]

### 方法 B：Platt

\[
p^{cal}_P=\sigma(c_0+c_1\operatorname{logit}p^{raw}),\quad c_1\ge0.
\tag{3}
\]

参数最小化 stable forecast-calibration episode 上的 Bernoulli log loss。单调斜率约束避免概率排序反转。

### 方法 C：Beta calibration

\[
p^{cal}_B=\sigma(c+a\log p^{raw}-b\log(1-p^{raw})),
\quad a\ge0,\ b\ge0.
\tag{4}
\]

它允许左右概率端有不同的校准形状；导数为
\[
\frac{d\,\operatorname{logit}(p^{cal}_B)}{dp}
=\frac{a}{p}+\frac{b}{1-p}\ge0,
\]
所以映射单调不减。\(c,a,b\) 由同一 stable calibration pairs 的 Bernoulli negative log-likelihood 拟合。数值上先将 p 裁到 \([10^{-6},1-10^{-6}]\)，logit 输入裁到 [-30,30]。若优化失败、参数非有限或任一 slope 小于 0，停止该 run，不静默替换。

### 共用变化证据与控制

所有校准器使用同一备择形式：
\[
p^{alt}_j=\mathrm{clip}(p^{cal}_j-.40,.05,.95),\quad
\ell_t=b_t\log\frac{p^{alt}_j}{p^{cal}_j}
+(1-b_t)\log\frac{1-p^{alt}_j}{1-p^{cal}_j}.
\tag{5}
\]

Page CUSUM：
\[
C_t=\max(0,C_{t-1}+\ell_t),\quad C_{-1}=0.
\tag{6}
\]

各校准器用独立 stationary threshold-calibration episodes 计算
\[
M_i=\max_{0\le t<120}C_{it},\quad
\tau_j=\widehat Q^{higher}_{.95}(M_i).
\tag{7}
\]
严格超过触发。门控与记忆：
\[
\eta_t=\mathrm{clip}(.5+.45\max(C_t-\tau_j,0),.02,.95), \tag{8}
\]
\[
m_{t+1}[s_t,a_t]=(1-\eta_t)m_t[s_t,a_t]+\eta_t(2b_t-1). \tag{9}
\]
固定控制使用另一组 rate-calibration trajectories 上该候选的全局平均 \(\eta\)，同温度。这匹配更新量均值，不匹配更新发生时间。Round 8 anchor 按冻结代码运行。

## 阶段及隔离

| 阶段 | 场景数 | Episodes/场景 | 用途 |
|---|---:|---:|---|
| Forecast calibration | 4 stable | 512 | 拟合 Platt 与 Beta 参数；identity 无参数 |
| Threshold calibration | 4 stable，新 seeds | 512 | 每个校准器单独估计 episode-FWER 阈值 |
| Rate calibration | 8 条件，新 seeds | 512 | 每个校准器单独估计 mean-rate fixed control |
| Dev | 8 条件，新 seeds | 2,048 | 诊断 |
| Evaluation | 8 条件，新 seeds | 4,096 | 独立预测、误报、检测和任务结果 |

基础 seed：2026112961、2026112962、2026112963、2026112964、2026112965。各条件真实 world seed 由现有 world_seed 函数按 base scenario 派生；ideal/proxy 两模式共享同一基础世界；阶段 seed 集合不重叠。三种校准器在各阶段使用完全相同 world 与外部随机数，实现配对比较。

Calibration set 仅含 stationary，不含切换标签；threshold/rate/dev/evaluation 使用独立 seed。评价结果不能反过来挑校准器后再称为无偏确认；若依据 evaluation 选择最终家族，后续确认需要新的 evaluation seeds。

## 评价量

- **Forecast calibration：**每个 episode 的 raw/calibrated Brier 和 prediction bias；按 episode 计算后跨 episode 汇总。相同 candidate 轨迹的 raw/calibrated 差是配对比较。
- **Alarm behavior：**stable evaluation 的 episode-any-alarm pooled 及 clean/noisy × ideal/proxy 四层；切换情景的前段误报、后段报警、前段无报警时的后段检测概率、首次后段报警位置。
- **Task outcome：**Candidate 减其自有 matched-fixed 的 episode 全程通过率与动作准确率；另报窗口 [30,60), [60,70), [70,90), [90,120)。
- **Matched control：**每个校准器有自己的独立 matched eta，防止校准器触发率不同造成不公平控制预算。
- **Family comparison：**identity、Platt、Beta 三 candidate 在同一评价 worlds 的配对 episode 差，用相同指标做 family-level paired intervals。
- **总体汇总：**八条件等权宏平均；四个 base world 视为固定设计，在各 world 内联合重采样 episode 与两反馈模式。episode 是统计独立单位，不把 120 时间步当独立样本。
- **资源：**报告运行时间、阈值和拟合参数，避免只比较分数。

## 与公式对应的逐步伪代码

~~~text
输入：共有的 stable forecast-calibration worlds；threshold/rate/dev/evaluation worlds
校准器集合 K={identity, Platt, Beta}
对每个方法 j 初始化独立参数、tau_j 与 matched_eta_j

forecast calibration:
  用 eta=.5 的 monitor 在四个 stable 条件运行，记录 (p_raw,b)
  identity: 不拟合参数，按式(2)
  Platt: 用 Bernoulli log-loss 拟合 c0,c1 且 c1>=0  # 式(3)
  Beta: 用同一 log-loss 拟合 c,a,b 且 a,b>=0       # 式(4)
  保存训练/预测校准指标

threshold calibration:
  对每个 j 和四个 stable 新 seed 条件:
    用冻结校准器得 p_cal
    按式(5)-(6)计算 likelihood increment 和 CUSUM
    固定 eta=.5，只记录每 episode max C
  tau_j=pooled higher empirical .95 quantile          # 式(7)

rate calibration:
  对每个 j 在八条件新 seeds 运行式(5)-(9)
  每条件先求 episode mean eta，再八条件等权平均为 matched_eta_j

dev/evaluation:
  在相同 world 下运行三个 candidate、各自 matched fixed、共同 Round8 anchor
  保存每 episode 与每步的 p_raw/p_cal/LLR/CUSUM/eta/action/outcome
  计算 candidate-fixed 与校准器家族间 paired episode differences
  使用 episode bootstrap；evaluation 仅报告，不回调参数
~~~

Formula / pseudocode correspondence is explicit: forecast fit maps to (2)-(4), CUSUM and gate to (5)-(9), stage ordering prevents using evaluation for fitting.

## 文献依据

- Meelis Kull, Telmo M. Silva Filho, and Peter Flach. “Beta calibration: a well-founded and easily implemented improvement on logistic calibration for binary classifiers.” *AISTATS*, 2017, PMLR 54:623–631. <https://proceedings.mlr.press/v54/kull17a.html>. 提出 Beta calibration 形式，作为 Platt 的二元概率校准替代模型；本轮比较它在逐步反馈概率上的泛化，不把原论文结论直接外推到自适应序列。
- Meelis Kull, Telmo M. Silva Filho, and Peter Flach. “Beyond sigmoids: How to obtain well-calibrated probabilities from binary classifiers with beta calibration.” *Electronic Journal of Statistics*, 11(2), 2017. DOI: <https://doi.org/10.1214/17-EJS1338SI>.
- John Platt. “Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods.” In *Advances in Large Margin Classifiers*, 1999, pp. 61–74.
- E. S. Page. “Continuous Inspection Schemes.” *Biometrika*, 41(1–2):100–115, 1954. DOI: <https://doi.org/10.1093/biomet/41.1-2.100>.

## 解释边界

Beta calibration 参数更多，较低训练 log loss 不足以成为优胜证据。只有独立 evaluation 的 Brier/bias 改善、稳定各子群误报不恶化、且相对匹配固定率的任务效用有可重复优势，才支持采用。若 Beta 只改进 pooled Brier，而 detector 仍无效，则概率映射不是核心瓶颈；下一轮应分析备择/变化信号，而不是继续增加校准参数。
