# Round 16：固定幅度与有限多备择 CUSUM 对照

## 问题与唯一干预

Round 15 的独立确认显示：Platt/Beta 把 stationary pooled forecast Brier 从约 0.1814 降到 0.1647，但三种校准器下 Page-CUSUM 都低于更新率匹配固定法约 0.105–0.109 个百分点。映射变化的 ideal evaluation 中，切换后第 60 步通过率约 0.470，模型预测 p0≈0.520；固定的 p1=clip(p0−0.40,0.05,0.95)≈0.121，因而该步平均 log-LR 为负。

本轮只改变化备择幅度：从单一 0.40 概率下降改成有限集合 D={0.05,0.10,0.20,0.40}，每个幅度各维护一条 Page CUSUM，触发信号取这些轨迹的最大值。其余保持：Platt 校准程序、BOCPD 状态、反馈记忆、策略、仿真场景、共同随机数、episode-FWER 校准、更新门控和对照方法。

问题是：不知道下降幅度时，多备择 CUSUM 是否比固定 0.40 更能发现映射变化，并在相同误报控制下提高实际任务效用？

## 变量与张量形状

i 是独立 episode，t=0,...,119 是时间步，切换在 t=60；s_it,a_it∈{0,1,2,3} 是反馈前 cue 和动作；b_it∈{0,1} 是二元反馈。p_raw_it 是 observation 前的 BOCPD 延续概率，p0_it 是 Platt 后概率。d∈D 是绝对概率下降值。ell_it(d) 和 C_it(d) 分别是该幅度的 log-likelihood increment 和 Page 状态。C 张量形状 [E,4]，S_it=max_d C_it(d) 形状 [E]。BOCPD 的 R 形状 [E,121]，Beta 充分统计量 alpha/beta 形状 [E,121,4,4]；记忆 m 形状 [E,4,4]。

幅度顺序固定为 [.05,.10,.20,.40]。argmax 并列选择最小索引。概率 clip epsilon=1e−6，alternative floor=.05。

## 数学定义

沿用 Round 14/15 的 observation 前概率和 Platt 变换：

\[
\mu_{itr}=\frac{\alpha_{i,t-1,r,s_{it},a_{it}}}{\alpha_{i,t-1,r,s_{it},a_{it}}+\beta_{i,t-1,r,s_{it},a_{it}}},
\quad p^{raw}_{it}=\operatorname{clip}\!\left(\sum_r R_{i,t-1}(r)\mu_{itr},\epsilon,1-\epsilon\right).
\tag{1}
\]

\[
p_{0,it}=\operatorname{clip}\{\sigma[c_0+c_1\operatorname{logit}(p^{raw}_{it})],\epsilon,1-\epsilon\},\quad c_1\ge0.
\tag{2}
\]

c0,c1 使用 Round 14 的稳定样本 Bernoulli log-loss 拟合程序，在 Round 16 新的独立 forecast-calibration seeds 重拟合；校准函数族和数据使用规则不变。

对每个 d：

\[
p_{1,it}(d)=\operatorname{clip}(p_{0,it}-d,0.05,0.95).
\tag{3}
\]

\[
\ell_{it}(d)=b_{it}\log\frac{p_{1,it}(d)}{p_{0,it}}+
(1-b_{it})\log\frac{1-p_{1,it}(d)}{1-p_{0,it}}.
\tag{4}
\]

\[
C_{i,t}(d)=\max\{0,C_{i,t-1}(d)+\ell_{it}(d)\},\quad C_{i,-1}(d)=0.
\tag{5}
\]

\[
S_{it}=\max_{d\in D}C_{i,t}(d).
\tag{6}
\]

式 (5) 是对所有可能变点起始时刻递归取最大；式 (6) 是对预设幅度网格取 generalized likelihood-ratio maximum。它不是对幅度做概率混合。最大化引入的多重候选效应由整个 S 的 episode 阈值校准吸收。

仅在独立 stationary threshold-calibration episodes 运行，固定 eta=.5，记录：

\[
M_i=\max_{0\le t<120}S_{it},\quad \tau=\widehat Q^{higher}_{.95}(M_i).
\tag{7}
\]

严格越阈触发 A_it=1[S_it>tau]。原门控保持：

\[
\eta_{it}=\operatorname{clip}\{0.5+0.45\max(S_{it}-\tau,0),0.02,0.95\}.
\tag{8}
\]
\[
m_{i,t+1}[s_{it},a_{it}]=(1-\eta_{it})m_{it}[s_{it},a_{it}]+\eta_{it}(2b_{it}-1).
\tag{9}
\]

BOCPD run-length posterior 的 Bernoulli likelihood 仍使用未校准分支均值 mu，不使用 Platt 概率：

\[
L_{itr}=\mu_{itr}^{b_{it}}(1-\mu_{itr})^{1-b_{it}},\quad
\widetilde R_{it}(0)=H/2,\quad
\widetilde R_{it}(r+1)=(1-H)R_{i,t-1}(r)L_{itr},\quad
R_{it}=\widetilde R_{it}/\sum_r\widetilde R_{it}(r),\quad H=.01.
\tag{10}
\]

新分支用 Beta(1,1) 先验计入本步反馈，增长分支复制前一 run-length 分支统计量并更新当前格。

## 阶段、对照与种子

| 阶段 | 条件 | 每条件 episodes | 用途 |
|---|---:|---:|---|
| forecast calibration | 4 stable | 512 | 拟合 Platt c0,c1 |
| threshold calibration | 4 stable、新种子 | 512 | pooled episode-FWER 5% |
| rate calibration | 8 | 512 | 各候选自身的 matched-fixed eta |
| dev | 8 | 2,048 | 诊断 |
| evaluation | 8 | 4,096 | 确认 |

阶段基础种子分别为 2026112971、2026112972、2026112973、2026112974、2026112975；按冻结 world_seed 函数派生场景种子。阶段间不得重叠。两种 detector 及其基线在每阶段使用相同外部世界和随机数。

- Candidate：D={.05,.10,.20,.40} 的 generalized CUSUM。
- Detector 消融：固定 d=.40 的 Round 15 Platt Page-CUSUM；使用相同新种子，独立重新校准 tau 和 matched-fixed。
- 效用对照：每个 detector 单独校准的 mean-rate matched fixed。
- 系统锚点：冻结 Round 8 anchor。

## 指标与统计单位

1. 全程通过率：每 episode 的 120 步通过均值；candidate 减各自 matched-fixed，按同条件配对，再八条件等权宏平均。
2. 动作准确率、窗口通过率/准确率：[30,60)、[60,70)、[70,90)、[90,120)，先 episode 内平均。
3. Forecast Brier：每 episode mean_t (b_it−p0_it)^2，仅为概率预测质量。
4. 稳定误报：episode 指标 1[max_t S_it>tau]；报 pooled 与 clean/noisy × ideal/proxy 条件。
5. 切换检测：前 60 步未报警时后 60 步是否越阈，及首次后段报警偏移；ideal/proxy 分层。
6. 每 episode mean eta、trigger fraction；完整指标含逐条件值。
7. 诊断文件保存每个 d 的逐步 mean ell(d)、mean C(d)、active argmax 比例，以及每 episode max C(d)、首次越阈步。
8. 逐条件 paired percentile bootstrap 1,000 次，以 episode 为重采样单位；宏区间在四个固定基础世界内联合重采样两种 feedback mode，再四 world 等权。120 时间步不得作为独立样本。

## 与公式对应的伪代码

~~~
输入：新种子各阶段 worlds、反馈率、D=[.05,.10,.20,.40]
拟合：
  stable forecast-calibration 世界运行 BOCPD，记录 observation 前的 (p_raw,b)
  用 Bernoulli log-loss 拟合单调 Platt c0,c1>=0                         # (1)-(2)

阈值校准：
  对每个 stable episode 初始化 C[4]=0，其他状态同 Round 14
  每步先选 action，再生成 b
  由旧状态算 mu、p_raw，套冻结 Platt 得 p0                            # (1)-(2)
  对 D 中每个 d：
      p1[d]=clip(p0-d,.05,.95)                                       # (3)
      ell[d]=b*log(p1[d]/p0)+(1-b)*log((1-p1[d])/(1-p0))             # (4)
      C[d]=max(0,C[d]+ell[d])                                        # (5)
  S=max(C)                                                            # (6)
  记录每 episode max_t S；pooled higher 95% quantile 得 tau          # (7)

更新率校准：
  新 seeds 跑 Candidate (8)-(9)
  每条件先均值 episode mean eta，再对八条件等权，得到该 candidate 的 fixed eta

dev/evaluation：
  同世界运行 generalized CUSUM、d=.40 消融、各自 matched-fixed、R8 anchor
  每步保存所有 d 的 ell/C、S、alarm、active d、eta
  每 episode 保存任务/预测结果和每个 d 的最大 C
  逐条件 episode 配对统计，再按固定四世界方案构造宏区间
~~~

反馈缺失、非有限概率、BOCPD normalizer 非有限/非正立即报错；不静默删除样本。阈值用严格大于，数组越界或空 episode 报错。上述伪代码与式 (1)–(10) 顺序一一对应。

## 文献依据与边界

- Siegmund & Venkatraman (1995), “Using the Generalized Likelihood Ratio Statistic for Sequential Detection of a Change-Point,” The Annals of Statistics. DOI [10.1214/aos/1176324466](https://doi.org/10.1214/aos/1176324466)：未知参数的 GLR 序贯变点检测，支撑对候选变化幅度最大化的经典路线。
- Bhattacharya & Zhou (1996), “A generalized cusum procedure for sequential detection of change-point in a parametric family when the initial parameter is unknown,” Sequential Analysis. DOI [10.1080/07474949608836367](https://doi.org/10.1080/07474949608836367)：广义 CUSUM 背景。
- Brown (2024), “Monitoring a sequence of Bernoulli random variables subject to gradual changes in the success rates where the success rates are unknown,” Sequential Analysis. DOI [10.1080/07474946.2024.2338287](https://doi.org/10.1080/07474946.2024.2338287)：未知 Bernoulli 成功率渐变监测；本轮不声称复现其专门算法。
- Page (1954), “Continuous Inspection Schemes,” Biometrika. DOI [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100)：基础 CUSUM。

若报警检测变好而任务效用仍差，下一轮只分析并改变报警后的更新动作映射；若 D 网格也无改善，不再增加幅度数量。

