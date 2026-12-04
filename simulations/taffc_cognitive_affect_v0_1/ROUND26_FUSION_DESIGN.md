# Round 26：Expected-pass 与 Kuremoto/UCB 融合的受控比较

## 1. 这一轮要回答什么

Round 25 只改变 q 在 HMM likelihood 和 expected-pass utility 两条路径中的位置。已有文献适配基线则分别使用 Kuremoto 的局部动机项 (P A) 或 UCB1 的不确定性探索。Round 26 检查它们能否作为 **expected-pass 的附加决策项**，以及提升是否来自真正的机制，而不是温度、校准或额外参数自由度。

这不是原 Kuremoto 机器人环境或原 UCB1 问题的直接复现。融合方法是本地仿真环境中的明确适配；原方法的独立适配结果继续作为外部基线报告。

本轮只在本地仿真环境运行，不把合成通过率称作真实语言质量或真实情感测量。

## 2. 固定的公共部分

每个 episode 有 (E) 条轨迹、长度 (T=120)。目标 (z_t)、观测 cue (s_t)、动作随机数 (u^a_t) 和结果随机数 (u^o_t) 由同一 world seed 预先生成，所有方法共享同一份 world。隐藏目标不提供给控制器。

Round 25 的 full/full q、HMM 参数 ((\hat\rho,\hat\nu))、报警阈值、gate gain、temperature 和 Platt calibrator 全部冻结。evaluation 不重新校准这些量。

对于 profile (c)，q-aware expected-pass 的公共更新为：

\[
p_t=P(z_t=a_t\mid h_t, s_t,a_t,b_{<t};\hat\rho,\hat\nu, q_L),
\qquad
v_t=q_U(a_t)p_t,
\]
\[
m_{t+1}(s_t,a_t)=(1-\eta_t)m_t(s_t,a_t)+\eta_t(2v_t-1).
\tag{1}
\]

其中 (m\in[-1,1]^{4\times4}) 是 expected-pass memory，
\(
\eta_t=\operatorname{clip}(\eta_0+g\max(S_t-\tau,0),0.02,0.95)
\)
使用 Round 25 冻结的 (\eta_0,g,\tau)。

## 3. 三种融合项

### 3.1 Kuremoto 形式的局部门控项

为使文献形式有可复核的本地定义，维护两个只在当前 cue-action 格子更新的状态：

\[
P_{t+1}(s_t,a_t)=0.8P_t(s_t,a_t)+0.2(2b_t-1),
\tag{2}
\]
\[
A_{t+1}(s_t,a_t)=0.8A_t(s_t,a_t)+0.2|b_t-v_t|.
\tag{3}
\]

(P) 是反馈方向，(A\in[0,1]) 是当前 expected-pass 预测误差的局部强度。这里用预测误差替代原论文的机器人情境信号，故称为 **Kuremoto-compatible adaptation**，不能写成原论文实验复现。融合动作分数为：

\[
M_t^{K}(s,a)=m_t(s,a)+\lambda P_t(s,a)A_t(s,a).
\tag{4}
\]

### 3.2 UCB 不确定性项

对每个 cue-action 格子维护访问次数 (n_t(s,a))。令 (N_t(s)=\sum_a n_t(s,a))。为避免 (N=0) 时的未定义值，未访问动作使用固定有限 bonus (U_t=1)，已访问动作使用：

\[
U_t(s,a)=
\begin{cases}
1,&n_t(s,a)=0,\\
\sqrt{\dfrac{2\log\max(2,N_t(s))}{n_t(s,a)}},&n_t(s,a)>0.
\end{cases}
\tag{5}
\]

每步选择后更新 (n_{t+1}(s_t,a_t)=n_t(s_t,a_t)+1)。融合分数为：

\[
M_t^{U}(s,a)=m_t(s,a)+\beta U_t(s,a).
\tag{6}
\]

这保留 UCB1 的“均值/不确定性”思想，但 expected-pass memory 仍是主利用项；它不是把 UCB1 重新命名为情感机制。

### 3.3 两项同时融合

\[
M_t^{KU}(s,a)=m_t(s,a)+\lambda P_t(s,a)A_t(s,a)+\beta U_t(s,a).
\tag{7}
\]

动作分布统一为：

\[
\pi_t(a\mid s_t)=
\frac{\exp(M_t(s_t,a)/T)}{\sum_{a'}\exp(M_t(s_t,a')/T)}.
\tag{8}
\]

Round 25 的 (T=0.003125)、threshold、gate 和 calibrator 固定不变。这样融合项的作用不会和重新调温度混在一起。

## 4. 参数选择与公平对照

只在独立 pilot world 上选择融合强度，evaluation world 完全不参与选择：

\[
\lambda\in\{0.01,0.03,0.1,0.3,1.0\},\qquad
\beta\in\{0.01,0.03,0.1,0.3,1.0\}.
\]

分别选择：

1. `kuremoto_fusion`：在 ((\lambda,0)) 中选择八情景等权平均通过率最高者；
2. `ucb_fusion`：在 ((0,\beta)) 中选择最高者；
3. `kuremoto_ucb_fusion`：在 25 个 ((\lambda,\beta)) 组合中选择最高者；
4. `expected_pass`：固定 ((0,0))，不因融合实验重新调参。

并列时选择网格中先出现的配置。每种融合方法只有一个跨情景共享配置。融合 pilot 不使用 evaluation episode，也不读取隐藏目标。

外部文献基线使用 Round 8 已冻结的适配参数：

- Kuremoto-compatible：(Q+wPA)，`weight=16`、`temperature=0.003125`；
- UCB1-compatible：每 cue 维护历史通过次数和尝试次数，`coefficient=0.5457818488`。

这两个外部基线不和融合方法共享 HMM 校准；因此表中明确标为“legacy adapted baseline”，不把参数预算差异隐藏起来。

## 5. 评价量

每条 episode 先计算 120 步平均，再在 episode 层汇总。主指标：

\[
Y_i=\frac1T\sum_{t=0}^{T-1}b_{i,t},\qquad
Acc_i=\frac1T\sum_t\mathbf 1[a_{i,t}=z_{i,t}].
\]

同时记录：全程/切换前/切换后 0–10 步/70–90 步/90–120 步通过率和准确率、Brier、平均 gate rate、动作变化率、K 项幅度、UCB bonus 幅度、每个 cue-action 的 exposure。

所有候选相对 expected-pass 的比较使用同 world 的 episode 配对 bootstrap 95% 区间；八情景宏平均按四个基础 world 分层，两个 outcome mode 先在同一 episode 配对后等权。重叠时间步不作为独立样本。

## 6. 失败类型诊断

对每个融合候选和 expected-pass 配对记录：

- `candidate_wrong_ep_right`：候选改变动作后变错，表示探索/动机项伤害；
- `candidate_right_ep_wrong`：候选改变动作后变对，表示新增项收益；
- `action_changed`：两者动作不同的比例；
- `feedback_loss = accuracy - pass_rate`：正确动作由于结果噪声损失的比例；
- `shift_recovery = post_early_accuracy - pre_accuracy`：切换后的恢复情况；
- `brier`：预测通过概率的校准误差。

这些量把“收益来自找到更好动作”与“收益只是接受了更多噪声反馈”分开。若 `candidate_wrong_ep_right` 明显高于 `candidate_right_ep_wrong`，则融合方法的失败是过度探索；若两者接近但 pass 下降，优先检查 q/reliability 路径；若只在切换窗口改善，不能写成全局提升。

## 7. 对应伪代码

```text
读取 Round-25 frozen calibration、Round-23 full q 和 Round-18 rho/nu
建立独立 pilot world 与 evaluation world；方法共享每个 world 的 goals、cue、ua、uo

for 每个方法配置 (lambda, beta):
    for 每个 episode:
        m, P, A, n, HMM posterior, CUSUM ← 零/先验初始化
        for t = 0,...,119:
            计算 HMM 的 posterior_correct p_t 和 eta_t                 # (1)
            对每个动作 a 计算 K=P*A                                  # (4)
            对每个动作 a 计算 UCB bonus U_t                         # (5)
            score[a] = m[s_t,a] + lambda*K[a] + beta*U[a]              # (7)
            按 score/T 和 ua_t 采样 action a_t                       # (8)
            用共享 goals/uo 计算 b_t
            v_t = q_U[a_t]*p_t; 更新 m[s_t,a_t]                       # (1)
            更新 P[s_t,a_t]、A[s_t,a_t]                               # (2),(3)
            n[s_t,a_t] ← n[s_t,a_t]+1
            保存动作、通过、准确率、posterior、eta、K、U
    以 episode 平均通过率在 pilot 中选择配置

在冻结配置的 evaluation world 上重新运行所有融合方法和两个 legacy baseline
以 episode 为单位计算 paired differences、bootstrap CI 和失败类型计数
```

## 8. 循环决策规则

第一轮只改变融合项，不改变 HMM、q、temperature 或评价预算。若某项失败：

- K 项只在 `candidate_wrong_ep_right` 上升时，检查 (A) 是否把稳定噪声误判为高强度；下一轮候选是换成 posterior uncertainty，而非继续加大 \\(\lambda\\)；
- UCB 项只在稳定情景伤害而切换情景改善时，检查 exploration bonus 是否没有衰减；下一轮候选是按 change posterior 衰减 \\(\beta_t\\)，并保留固定 \\(\beta\\) 对照；
- 三者融合不超过单项时，检查 (P A) 与 UCB 是否在同一动作上重复奖励；下一轮用正交化 bonus 或只融合改善最大的通道；
- 若所有融合都接近 expected-pass，记录“当前策略近确定，新增项很少改变动作”作为数学解释，不能凭小差异宣称融合有效。

每轮只根据预先定义的失败类型提出一个下一轮机制修改，并保留上一轮冻结结果。

## 9. 文献定位

- Kuremoto et al. (2013), *Affective Q-learning for a multi-agent robot*, Robotics 2(3), 149–167：动机项与动作价值的乘积/softmax 形式；本轮只适配其形式。
- Auer, Cesa-Bianchi & Fischer (2002), *Finite-time Analysis of the Multiarmed Bandit Problem*, Machine Learning 47, 235–256：UCB1 的经验收益加不确定性上界。
- Smallwood & Sondik (1973) 与 Kaelbling et al. (1998)：belief state 在部分可观测决策中的作用。
- Ghavamzadeh et al. (2015)：模型/回报不确定性下的 Bayesian RL 背景。

本轮的研究问题是这些机制在同一有限状态仿真中的组合是否互补，不声称提出新的 Kuremoto、UCB1、POMDP 或 Bayesian RL 定理。
