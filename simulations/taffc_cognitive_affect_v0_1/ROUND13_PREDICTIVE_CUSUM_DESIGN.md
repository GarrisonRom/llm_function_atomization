# Round 13：对数预测似然比的 Page CUSUM

## 本轮只改什么

Round 12 用全局 BOCPD run-length posterior 控制记忆更新，但 episode 最大 posterior 区分 stable / mapping-shift 约为随机（AUC 0.46–0.48），在 noisy mapping shift 中变化概率只从约 0.0099 升至 0.0107。每 30 步覆盖约 6–12 个 cue–action 单元，说明不只是只访问单元太少。阈值过严会几乎不触发；门控平均更新率约 0.500002，行为接近固定 0.5。

本轮只换门控的证据累积器：保留 Round 12 的全局 BOCPD 和 cell-specific Beta 预测；不用变化点 posterior mass γ 作触发量，改为低通过率备择相对延续模型的逐步条件 log likelihood ratio，再用 Page 单侧 CUSUM 累积。动作策略、环境、反馈记忆更新映射、对照、评价指标保持不变。用独立 stationary episode 的最大 CUSUM 校准 5% episode-any-alarm 阈值。

这是经典 Page CUSUM 在仿真信号上的适配，不把 CUSUM 本身宣称为新方法。待检验解释是：posterior mass 受 hazard prior 缩放而较小，累积 log evidence 可能保留连续预测失败的信息。低通过率 alternative 和 Bernoulli 预测仍是待验证的模型假设。

## 变量、张量及环境

- i=1,...,E：episode；统计独立单位是完整 episode。
- t=0,...,119：全局时间步；映射变化环境在 t=60 切换。
- s_it、a_it∈{0,1,2,3}：观测 cue 与选择动作；b_it∈{0,1}：通过反馈。
- z_it：隐藏目标，对检测器不可见。环境反馈为 b_it=1[a_it=z_it]1[U^b_it<q_zit]。
- m_it∈[-1,1]^(4×4)：动作反馈记忆，shape [E,4,4]，初值 0。
- R_it(r)：全局 run-length posterior，shape [E,121]，初始 R_i0(0)=1。
- alpha,beta：每个 run-length branch 内各 16 个 cue-action 单元的 Beta 充分统计，shape [E,121,4,4]，新段先验 Beta(1,1)。
- C_it≥0：每条 episode 一条全局 CUSUM，shape [E]，初值 0。
- p0_it：旧状态预测的当前所选 cell 通过概率；p1_it：下降备择概率。
- 冻结参数 H=.01、Beta prior=(1,1)、Tsoftmax=.003125、eta0=.5、kappa=.45、下降 delta=.40、p_floor=.05。
- ideal feedback 令 q_k=1；historical proxy 使用已有四操作 proxy rate，仅作为未校准模拟参数。四个基础环境分别配 ideal/proxy 共 8 条件。

算法只读取当前 cue、所选 action、二元反馈和历史状态。不同方法共享预生成目标、观测、动作与结果随机数。

## 数学定义和事件顺序

### 动作与反馈

先由旧 memory 选动作，再观察反馈：

(1)  pi_it(a|s) = exp(m_it[s,a]/T) / sum_a' exp(m_it[s,a']/T),
     a_it = InverseCDF(pi_it, U_action_it).

(2)  b_it = 1[a_it=z_it] * 1[U_outcome_it < q_zit].

本步 feedback 不影响已经选出的 action。

### 延续模型与备择预测

对本步所选 cell (s,a)，在每个旧 run-length branch r 中，Beta 均值为：

(3)  mu_itr = alpha[i,t-1,r,s,a] /
             (alpha[i,t-1,r,s,a] + beta[i,t-1,r,s,a]).

延续当前 regime 的观测前概率为：

(4)  p0_it = clip(sum_r R[i,t-1,r] * mu_itr, 1e-6, 1-1e-6).

p0 在观察 b 前由历史状态得到，是可预测的条件概率，不是隐藏目标正确率。低通过率备择固定为：

(5)  p1_it = clip(p0_it - delta, p_floor, 1-p_floor),
     delta=.40, p_floor=.05.

看到 b 后的条件对数似然比增量：

(6)  ell_it = b_it*log(p1_it/p0_it)
              +(1-b_it)*log((1-p1_it)/(1-p0_it)).

如果零假设下 b|history ~ Bernoulli(p0)，则

(7)  E0[ell|history] = -KL(Bern(p0)||Bern(p1)) <= 0.

若反馈符合备择 p1，则

(8)  E1[ell|history] = KL(Bern(p1)||Bern(p0)) >= 0.

该条件均值关系说明连续低于延续模型预测的反馈倾向于累积正证据。策略会自适应地挑动作，且 p0 可能失准，所以实际误报必须由仿真校准，不能套用理想 IID 结论。

### Page CUSUM 与报警

(9)  C_it = max(0, C_i,t-1 + ell_it), C_i,-1=0.

CUSUM 为负向通过率变化的一侧累积量；当负证据抵消旧的正证据时归零。每条稳定校准 episode 记录：

(10) M_i = max_{0<=t<120} C_it.

四个 stable 条件各 512 episodes 合并，取 higher empirical 95% 分位：

(11) tau = Qhat_higher(.95; M_i on stationary calibration episodes).

严格超过才触发：A_it=1[C_it>tau]。这是当前校准世界中 episode-any-alarm 目标，不是分布无关的 5% 保证。稳定 evaluation 独立报告误报，不用它重调阈值。

门控映射保持 Round 12 形式，只把信号换成 C：

(12) eta_it=clip(.5+.45*max(C_it-tau,0),.02,.95).

(13) m_i,t+1[s_it,a_it]=(1-eta_it)*m_it[s_it,a_it]
                         +eta_it*(2*b_it-1).

仅更新本步所选 cell；其他 cell 保持。低于阈值 eta=.5。signal 在动作选择后计算，不会影响本步动作。

### 保留 Round 12 的预测状态更新

候选继续更新全局 BOCPD 预测状态，供后续 p0 使用。当前观测在每分支的 Bernoulli likelihood：

(14) L_itr = mu_itr^b * (1-mu_itr)^(1-b).

全局 run-length 更新：

(15) R_tilde_i,t(0)=H/2;
     R_tilde_i,t(r+1)=(1-H)*R_i,t-1(r)*L_itr;
     R_i,t(r)=R_tilde_i,t(r)/sum_q R_tilde_i,t(q).

变点分支将 16 个 Beta cell 重置为 (1,1)，并将本步 b 加到当前 cell。增长分支复制上一长度的全部 cell 计数，并只更新当前 cell。shape [E,121,4,4]；run length 120 不再增长。若 normalizer 非有限或非正，立即终止并报错。注意：posterior 只为 p0 预测服务，本轮 gate 使用 C，不使用 posterior mass。

## 对照与阶段设计

- Candidate：Page predictive CUSUM，冻结 delta=.40 与 floor=.05。
- Matched fixed：在独立 rate calibration seed 上，用 candidate 八条件的平均 eta 等权校准一个固定 eta；同 softmax 温度。
- Round 8 anchor：参数 eta0=.5、kappa=.5、tau=.1、temperature=.003125 按冻结实现回放。
- Threshold calibration：4 个稳定条件 × 512 episodes，monitor 固定 eta=.5（gate_gain=0），只拟合 tau。
- Rate calibration：8 条件 × 512 episodes，拟合 matched fixed。
- Dev：8 条件 × 2,048 episodes。
- Evaluation：8 条件 × 4,096 episodes。
- stage base seeds：2026112941、2026112942、2026112943、2026112944；真实 world seeds 由原 world_seed 函数按 base scenario 派生。相同 base world 的 ideal/proxy 共用世界种子；阶段种子不重叠。
- Candidate、fixed、anchor 在各阶段共享外部 world 和随机数。Evaluation 若用于修改下一轮，即转为开发证据。

## 指标与统计单位

1. 主指标：episode 全程通过率差 candidate−matched-fixed；先每 episode 算 120 步通过比例，再做配对 bootstrap。
2. 辅助：动作准确率与 [30,60)、[60,70)、[70,90)、[90,120) 通过率/准确率。
3. 误报：稳定 evaluation episode 中任一步 C>tau 的比例；按 clean/noisy 与 ideal/proxy 分层并报告 pooled。
4. 检测：mapping shift episode 中 t<60 报警、t>=60 报警、前段无报警后段至少一次报警的比例，及首次后段报警偏移。
5. 更新量：每 episode mean eta、trigger fraction、max CUSUM；若 eta≈.5，明确说行为接近 fixed。
6. 预测：episode Brier = mean_t (b_it-p0_it)^2，及 mean prediction−observed pass。Brier 是预测概率质量，不是任务得分。
7. episode 是独立单位；120 时间步不作独立样本。逐条件配对 percentile bootstrap 1,000 次。宏区间在四个固定 base world 内联合重采样同 episode 的两 feedback mode，再四 world 等权平均；world 是固定设计，不推为总体。

## 与公式一致的伪代码

~~~
输入：外部世界、proxy q、独立校准/开发/评价 seeds
常量：H=.01, delta=.40, p_floor=.05, eta0=.5, kappa=.45, T=.003125
状态：memory[E,4,4]=0; R[E,121]=0 且 R[:,0]=1
      alpha,beta[E,121,4,4]=1; CUSUM[E]=0

for t=0,...,119:
  读 cue；按式(1)用旧 memory 和 U_action 选动作
  按式(2)生成 feedback b
  对当前 cell 计算所有 run-length 的 mu[r]                # 式(3)
  从旧 R 与 mu 得到 p0                              # 式(4)
  p1=clip(p0-.40,.05,.95)                            # 式(5)
  按 b 计算 ell                                  # 式(6)
  C=max(0,C+ell)                                     # 式(9)
  用 b、mu、H 按式(14)-(15)更新 R 与所有分支 Beta
  alarm=(C>tau); eta=clip(.5+.45*max(C-tau,0),.02,.95) # 式(11)-(12)
  用 b 按式(13)更新所选 memory cell
  保存 p0,p1,ell,C,alarm,eta,b,action

threshold calibration:
  仅 stationary 场景运行；gate_gain=0，故 eta=.5
  每 episode 取 max_t C_t                         # 式(10)
  tau=pooled higher empirical quantile(M,.95)      # 式(11)

rate calibration:
  新 seed、八条件运行冻结 tau candidate
  每条件先 episode/time 求 eta 均值，再八条件等权取平均

dev/evaluation:
  在共同 world 运行 candidate、matched fixed、R8 anchor
  每 episode 保存整段/窗口指标；按 episode 配对 bootstrap
  用隐藏切换标签只做事后检测时序分析
~~~

阈值并列用严格大于；概率裁剪按式 (4)-(5)；run length 121 个槽位中最后一个不再增长；任何非有限状态必须报错，不静默清零。伪代码中的每一步均标注对应公式。

## 文献与创新边界

- E. S. Page. “Continuous Inspection Schemes.” Biometrika, 41(1–2):100–115, 1954. DOI: https://doi.org/10.1093/biomet/41.1-2.100。经典 sequential CUSUM/累积证据思路；本轮依据它使用 log-likelihood increment 的 Page recursion。
- Ryan Prescott Adams and David MacKay. “Bayesian Online Changepoint Detection.” arXiv:0710.3742, 2007. https://arxiv.org/abs/0710.3742。提供 run-length posterior 框架；Round 13 保留它为预测模型，不再用其 posterior mass 直接门控。
- J. Kuhn, Michel Mandjes, and Thomas Taimre. “Practical Aspects of False Alarm Control for Change Point Detection: Beyond Average Run Length.” Methodology and Computing in Applied Probability, 20, 2018. DOI: https://doi.org/10.1007/s11009-018-9636-1。变化检测必须明确误报定义；此处用 episode 内任意报警的经验率校准 max statistic。
- Page CUSUM 是已有统计方法。本轮只研究它在该仿真反馈预测信号下的效果；不得将 CUSUM 递推本身包装成原创方法。

## 结果失败时怎么解释

- FWER 达标但 shift detection 低：低通过率 alternative 或当前观测不识别映射变化；检查 p0/p1 与反馈轨迹，不盲目降低阈值。
- detection 提高但任务效用不升：检测不等于决策改进，查报警延迟和记忆更新后动作选择。
- 稳定与 shift CUSUM max 分布大量重叠：先改 alternative likelihood 子模块做受控消融。
- 平均 eta 近 .5：如实说动态影响小。
- Historical proxy 与 ideal 结论相反：限制结论，不能将 proxy 说成真实语义评估。
