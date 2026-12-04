# Round 11：以 episode 级误报率校准 BOCPD 报警

## 研究问题和本轮改动

Round 10 中，Beta–Bernoulli BOCPD 相对平均更新率匹配固定方法的宏通过率提高 0.075 个百分点，但 Brier 增加 0.879 个百分点；校准后平均更新率 0.500958，几乎等于基值 0.5。触发条件是后验变化概率 γ 大于先验 hazard H，稳定情景每个时间步仍触发 7.2%–25.8%。

本轮只改变报警阈值的统计定义：固定 Round 10 选择的 H=0.01、Beta–Bernoulli 运行长度后验、记忆更新基值 η0=0.5、增益 κ=0.45、softmax 温度、环境与所有对照。把 γ>H 改成 γ>τ，其中 τ 根据稳定校准 episode 的全程最大 γ 的 95% 经验分位确定。对照为均值更新率匹配固定法和 Round 8 锚点。

待检验假设：将逐步“后验超过先验”改成经过 episode 级误报目标校准的阈值，可能减少稳定环境中的无效加速。如果误报受控但切换 episode 也不报警，说明当前反馈序列对变化缺少区分度；应检查观测模型、单元访问和动作条件化，而非任意放宽门槛。

## Round 10 的数学原因

BOCPD 的单步变化概率为
\[
\gamma_t=P(r_t=0\mid b_{1:t},s_{1:t},a_{1:t}).
\]
在“新段”和“旧段延续”两个分支之间，后验赔率为
\[
\frac{\gamma_t}{1-\gamma_t}
=\frac{H}{1-H}
\frac{p(b_t\mid r_t=0,\mathcal H_{t-1})}
     {p(b_t\mid r_t>0,\mathcal H_{t-1})}.
\]
所以 γ>H 等价于新段相对旧段的 Bayes factor 大于 1。它表示当前数据让变化分支比先验时更占优势，不表示误报率低于 5%，也不是统计显著性阈值。连续看 120 次，稳定噪声下也会频繁出现 Bayes factor 大于 1。

Round 10 的 η=0.5+0.45 max(γ−H,0)，平均 η 只有 0.500958。这意味着即使触发，实际更新幅度通常很小。通过率的极小差异不等于检测机制带来有意义的收益；Brier 同时变差。

## 数学定义和张量

- i=1,…,E：episode，是独立统计单位。
- t=0,…,119：episode 内全局时间。
- s_it∈{0,1,2,3}：观测 cue；a_it∈{0,1,2,3}：动作；b_it∈{0,1}：通过反馈。
- j=4s+a∈{0,…,15}：cue-action 单元。
- r∈{0,…,120}：单元局部运行长度；该单元被访问时才增加。
- R_ijn(r)：episode i 中单元 j 第 n 次观测后的运行长度后验。
- α_ijnr、β_ijnr：Bernoulli 成功概率的 Beta 充分统计量。
- H=0.01：冻结的每次单元访问 hazard；不是全局逐步报警率。
- m_ijt∈[-1,1]：策略反馈记忆，初始为 0。
- Ua、Ub：配对方法共享的动作与反馈随机数。
- Ts=0.003125、η0=0.5、κ=0.45：冻结温度、更新基值和增益。

每条 episode 独立拥有 R、α、β、m。状态张量形状为 [E,4,4,121] 和 [E,4,4]。只更新当前动作选择对应的 cue-action 单元。运行长度上限 120 来自 episode 总长度，不做窗口合并或近似截断。

## BOCPD 后验（本轮冻结）

\[
\pi_{it}(a\mid s)=
\frac{\exp(m_{isat}/T_s)}{\sum_{a'=0}^{3}\exp(m_{isa't}/T_s)},\quad
a_{it}=F^{-1}_{\pi_{it}}(U^a_{it}). \tag{1}
\]
\[
b_{it}=\mathbf1[a_{it}=z_{it}]\mathbf1[U^b_{it}<q_{z_{it}}]. \tag{2}
\]
对所选单元 j=(s,a)：
\[
\mu_r=\frac{\alpha_{j,n-1,r}}{\alpha_{j,n-1,r}+\beta_{j,n-1,r}},\quad
\hat p^-_{j,n}=\frac H2+(1-H)\sum_rR_{j,n-1}(r)\mu_r. \tag{3–4}
\]
Bernoulli 似然：
\[
L_r(b)=\mu_r^b(1-\mu_r)^{1-b}. \tag{5}
\]
未归一化更新与后验：
\[
\tilde R_{j,n}(0)=H/2,\quad
\tilde R_{j,n}(r+1)=(1-H)R_{j,n-1}(r)L_r(b), \tag{6}
\]
\[
Z_{j,n}=\sum_r\tilde R_{j,n}(r),\quad
R_{j,n}(r)=\tilde R_{j,n}(r)/Z_{j,n},\quad
\gamma_{j,n}=R_{j,n}(0). \tag{7}
\]
Beta 更新为
\[
\alpha_{j,n,0}=1+b,\quad\beta_{j,n,0}=1+(1-b),
\]
\[
\alpha_{j,n,r+1}=\alpha_{j,n-1,r}+b,\quad
\beta_{j,n,r+1}=\beta_{j,n-1,r}+(1-b). \tag{8}
\]
本步动作先于反馈与 γ 计算；γ 只改变本步记忆更新，不会改变已经选出的动作。

## Episode 级误报统计量与阈值

阈值校准仅使用无映射切换 episode。用门控增益 0 的监测策略，即固定 η=0.5，记录每个稳定 episode 的全程最大变化后验：
\[
M_i=\max_{t=0,\ldots,119}\gamma_{it}. \tag{9}
\]
四个稳定条件（clean/noisy × ideal/proxy）等量合并，设
\[
\tau=\widehat Q^{higher}_{0.95}(\{M_i:i\text{ 为稳定校准 episode}\}). \tag{10}
\]
报警用严格比较 γ>τ。校准集经验 episode 级误报率
\[
\widehat{FWER}_{cal}=N_0^{-1}\sum_{i\in stable}\mathbf1[M_i>\tau]\le 0.05. \tag{11}
\]
默认 N0=4×512=2048。higher 分位规则选不低于目标分位的观测值。此结果仅保证当前校准轨迹的经验比例，不构成未来分布的精确 5% 保证。

新门控：
\[
A_{it}=\mathbf1[\gamma_{it}>\tau], \tag{12}
\]
\[
\eta_{it}=\operatorname{clip}(0.5+0.45\max(\gamma_{it}-\tau,0),0.02,0.95),\quad
m_{ij,t+1}=(1-\eta_{it})m_{ij,t}+\eta_{it}(2b_{it}-1). \tag{13}
\]
因此未报警时 η=0.5。Round 10 的更新映射保持不变，只将 H 替换为校准阈值 τ。

均值匹配固定率在独立 calibration 种子上计算：
\[
\eta_{fixed}=\frac18\sum_{c=1}^{8}
\frac1{E_c}\sum_{i=1}^{E_c}\left(\frac1{120}\sum_t\eta_{it}^{BOCPD}\right). \tag{14}
\]
先在每个条件内对 episode 与时间取平均，再八条件等权平均。该基线匹配更新强度均值，不匹配更新时间。

## 仿真、随机种子和阶段

沿用 simulate.py 的 stationary_clean、stationary_noisy、mid_episode_mapping_shift、mid_episode_shift_noisy；动态条件在 t=60 改变 cue-target 映射。每个条件配 ideal_correct 与 historical_sft_proxy 两种反馈，共八个固定条件。Proxy 来自历史摘要的四个功能通过率，仅是探索性参数。

| 阶段 | 样本数/条件 | 用途 |
|---|---:|---|
| 阈值校准 | 4 个稳定条件 × 512 | 只拟合 τ |
| 更新率校准 | 8 条件 × 512 | 只计算匹配固定率 |
| 开发 | 8 条件 × 2,048 | 诊断 |
| 独立评价 | 8 条件 × 4,096 | 效果与误报确认 |

阶段基础种子依次为 2026112921、2026112922、2026112923、2026112924；实际场景种子由 world_seed 按 base scenario 派生。Ideal/proxy 在同一基础 world 下共享目标和随机流，不同阶段 seed 不重叠。evaluation 不调参；基于其结果改方法后，正式确认须换新种子。

## 指标

1. 主结果：候选减匹配固定率的全程 episode 通过率差；报告八条件等权宏平均、95% paired percentile bootstrap 区间和逐条件结果。
2. 辅助：动作准确率、全程和 [30,60)、[60,70)、[70,90)、[90,120) 通过率/准确率。
3. 稳定环境误报率：evaluation 中 episode 内是否出现任意 γ>τ，按 clean/noisy 及 ideal/proxy 分层报告。
4. 切换检测：动态条件分别统计 t<60 的 episode 误报、t≥60 的触发；并报告前段无报警 episode 中后段至少报警一次的比例，以及首次后段报警偏移。
5. 预测：每 episode Brier=(1/120)Σ_t(b_it−p_hat_it^-)²；也报 mean prediction−observed pass 的 bias。BOCPD 用式 (3–4) 预测，记忆基线用 clip((m+1)/2,0,1)。Brier 衡量概率预测，不等同任务表现。
6. 每个结果都以 episode 为单位；窗口先在 episode 内计算，再跨 episode bootstrap。四个 base world 是固定设计，不将它们视为随机抽样的环境总体。

## 公式对应伪代码

~~~text
输入：稳定阈值校准世界、更新率校准世界、dev/evaluation 世界
常量 H=.01, eta0=.5, kappa=.45, Ts=.003125, target_FWER=.05
每条 episode 状态：R[4,4,121]、alpha[4,4,121]、beta[4,4,121]、m[4,4]

# 仅稳定世界拟合阈值，监测器不控制 memory（gate_gain=0）
for 每个稳定条件:
  for 每条 episode:
    初始化 m=0、R[...,0]=1、alpha=beta=1
    for t=0..119:
      用式(1)选动作；按式(2)生成 b
      用式(3–8)计算反馈前预测、Bernoulli 似然和更新的 run-length posterior
      gate_gain=0，故仍以 eta=.5 更新 m
      保存 gamma_t
    M_i=max_t gamma_t                                # 式(9)
tau=经验 95% higher 分位(M_i)                         # 式(10)
报告各稳定条件 P(M_i>tau)                              # 式(11)

# 新随机流上校准平均更新率
for 八个条件:
  使用冻结 tau 按式(1–8)、(12–13)运行 episode
  计算每 episode mean_t(eta)
eta_fixed=八个条件各自 episode 均值的等权平均             # 式(14)

# dev 和 evaluation
for 八个条件:
  在共同外部目标、观测及动作/反馈随机数下运行：
      calibrated BOCPD，均值匹配固定率，Round-8 anchor
  记录每个 episode 的全段/窗口结果、Brier、报警及 η
  episode 配对差 bootstrap；稳定条件算 episode-any-alarm
  动态条件使用隐藏的切换标签做事后触发时点分析
~~~

伪代码中的每个阶段与对应公式逐一对齐。空区间、越界或归一化值非有限/非正时脚本应停止并报错；运行长度只右移仍可增长的 120 个旧状态，最长状态不再增长；分位相等时触发用严格大于，避免将恰好位于阈值的值算作误报。

## 文献依据及定位

- Ryan Prescott Adams and David MacKay. “Bayesian Online Changepoint Detection.” arXiv:0710.3742, 2007. https://arxiv.org/abs/0710.3742。运行长度后验框架；本项目选 Beta–Bernoulli 共轭似然。后验 hazard 并不自动给出特定 episode 级误报保证。
- J. Kuhn, Michel Mandjes, and Thomas Taimre. “Practical Aspects of False Alarm Control for Change Point Detection: Beyond Average Run Length.” Methodology and Computing in Applied Probability, 20, 2018. https://doi.org/10.1007/s11009-018-9636-1。变化检测研究需明确误报控制的操作定义；本轮以有限 episode 内“至少一次报警”的经验概率直接校准。
- E. S. Page. “Continuous Inspection Schemes.” Biometrika, 41(1–2):100–115, 1954. https://doi.org/10.1093/biomet/41.1-2.100。累积变化检测背景；本轮不加 CUSUM，避免同时改变多个子模块。

## 失败诊断与下一轮选择

1. 若独立稳定 evaluation 的 FWER 明显高于 5%，说明阈值不跨随机世界迁移。下一轮可研究分层阈值、序贯 alpha-spending 或 e-value；一次只改一个统计控制机制。
2. 若误报受控但切换 episode 几乎不触发，应先分析 t=60 后每个 cue-action 单元访问次数及连续反馈序列，再决定是否改联合 cue-action 似然或 hazard 时钟。
3. 若切换触发增加但任务效用没改善，检查报警延迟、更新幅度和动作访问结构；不能仅依据检测率声称任务方法变好。
4. 若效果改善，必须保留误报约束，并用新种子确认。
5. Evaluation 一旦用于改下一版，即转为开发依据。

## 解释边界

经验分位数只适用于当前校准策略、horizon、场景和反馈 proxy；不是分布无关、跨模型或跨任务保证。若环境或策略变动，须重新校准并做独立评价。Historical proxy 不是人工语义质量真值；仿真不能单独证明真实 AI 内部或真实用户行为。
