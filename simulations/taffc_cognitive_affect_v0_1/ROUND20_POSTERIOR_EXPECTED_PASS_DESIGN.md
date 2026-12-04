# Round 20：用后验预期通过效用更新反馈记忆

## 研究问题

Round 19 比较原始通过反馈 (b_t) 与动作正确后验 (r_t=P(z_t=a_t\mid\mathcal H_t)) 作为记忆更新目标。后验正确目标提高了总体动作准确率 **2.008 个百分点**，总体通过率提高 **0.515 个百分点**，但 noisy-proxy mapping-shift 的通过率下降 **0.749 个百分点**。这说明“更可能选中潜在目标”不等价于“更可能通过任务”：模拟通过还取决于目标类别特定的可靠度 (q_a)。

Round 20 只比较两个记忆目标：

1. **Round-19 correctness baseline**：(u_t^{C}=2r_t-1)。
2. **posterior expected-pass candidate**：(u_t^{P}=2\hat q_{a_t}r_t-1)。

两支共用冻结的 Round-18 HMM 参数估计、似然、报警分数和 gate 形式；每个分支沿用 Round 19 的独立稳定校准程序、matched-fixed 对照和相同阶段 seeds。实验要回答：把可靠度 (q_a) 放回目标函数后，noisy-proxy shift 的负通过率差是否消失，且会否损害其他 profile？

仿真状态是机制模型里的数学变量，不表示语言模型或 AI 存在真实情绪。

## 变量、观测与冻结条件

- (i=1,\ldots,E)：独立 episode；(t=0,\ldots,T-1)，本环境 (T=120)。episode 是统计独立单位，时间步不是独立样本。
- (z_{it}\in\{0,1,2,3\})：模拟器隐藏目标；仅环境用来生成反馈和最终计算准确率。控制器不读 (z_{it})。
- (s_{it}\in\{0,1,2,3\})：当前观察 cue；(a_{it}\in\{0,1,2,3\})：控制器选择的动作；(b_{it}\in\{0,1\})：模拟通过反馈。
- (\mathcal H_{it}=(s_{i,0:t},a_{i,0:t},b_{i,0:t}))：截至本步可观察的 cue、动作和反馈历史。
- (W^1_{it}(k,z)\in[0,1])：mapping-HMM 在观测本步 cue 与反馈后的过滤后验，形状为 episode × mapping-offset(4) × target(4)，且对 (k,z) 的和为 1。
- (r_{it}=\sum_{k=0}^{3}W^1_{it}(k,a_{it})\in[0,1])：本步已选动作与潜在目标相同的后验概率。
- (\hat q_a\in(0,1])：Round-18 在对应稳定反馈 profile 上估计并冻结的类别 (a) 通过率。它不是从本轮 evaluation 的隐藏真值计算的。
- (m_{it}[s,a]\in[-1,1])：cue-action 记忆表；每步只更新当前索引 ((s_{it},a_{it}))。
- (\eta_{it}\in[0.02,0.95])：沿用原报警门控产生的记忆更新率。

两种条件唯一改变式 (6) 的目标 (u)。HMM 的 \,\(\hat\rho,\hat\nu,\hat q\)、cue/反馈似然、累积 Bayes factor、温度、动作随机数、gate 形状和场景生成方式保持冻结。每个分支分别使用相同的校准程序拟合预测校准、稳定期报警门槛和 mean-rate matched-fixed；这里的“相同”指算法、样本数与 seeds 相同，不强制两分支最后校准出的数值相同。

## 机制推导与目标定义

在该模拟器里，若动作 (a_t) 等于目标 (z_t)，反馈以概率 (q_{a_t}) 通过；若选错则不通过。因此给定过滤前信息与当前动作：

\[
\Pr(b_t=1\mid \mathcal H_{t-1},s_t,a_t)
=\Pr(z_t=a_t\mid\mathcal H_{t-1},s_t,a_t)q_{a_t}
=\pi_t(a_t)q_{a_t}.
\tag{1}
\]

R19 的 (r_t) 是利用本步反馈更新后的 (\Pr(z_t=a_t\mid\mathcal H_t))。Round 20 将 **基于本步完整观察历史的后验状态中，重复当前 action 的模拟期望通过率** 定义为：

\[
v_t^{P}=\hat q_{a_t}r_t.
\tag{2}
\]

为保持记忆 target 和 R19 在同一 ([-1,1]) 区间，使用线性映射：

\[
u_t^{P}=2v_t^{P}-1=2\hat q_{a_t}r_t-1,
\qquad
m_{t+1}[s_t,a_t]=(1-\eta_t)m_t[s_t,a_t]+\eta_tu_t^{P}.
\tag{3}
\]

基线为：

\[
u_t^{C}=2r_t-1,
\qquad
m_{t+1}[s_t,a_t]=(1-\eta_t)m_t[s_t,a_t]+\eta_tu_t^{C}.
\tag{4}
\]

当不同动作的 (q_a) 不同，最大化 (r_t) 与最大化 (q_ar_t) 可能选出不同动作。比如候选 A 的正确后验为 (0.85)、(q_A=0.50)，其期望通过率为 (0.425)；候选 B 的正确后验为 (0.60)、(q_B=0.99)，期望通过率为 (0.594)。正确率目标偏好 A，期望通过目标偏好 B。Round 20 检验这个目标错位在闭环记忆策略中是否造成 Round 19 的条件性失败。

**严格解释：**(v_t^P) 不是本步已观察到的 (b_t) 的条件概率。本步反馈已经参与了 (r_t) 的 HMM 后验；(v_t^P) 表示在该后验下“若重复当前 action，其模型化通过率”的后验期望。它把已观测到的 pass 作为状态证据后，再评估重复 action 的期望收益。

## 公式对应的逐步算法

HMM 更新和预测仍用 Round 19 冻结公式 (1)–(6)，并在两个分支完全相同。伪代码只展开变化的决策目标；每步引用对应公式，所有数组按 episode 轴向量化。

```text
输入：冻结 Round-18 profile 参数 (rho_hat, nu_hat, q_hat[0:4])；
      当前 cue s[E]、动作 a[E]、通过反馈 b[E]；旧记忆 m[E,4,4]；
      HMM belief W[E,4,4]；alarm score S[E]、阈值 tau、gate gain kappa
输出：更新后的 belief、目标 u[E]、新记忆，以及任务结果

校验 shape(W)=(E,4,4)，shape(s)=shape(a)=shape(b)=(E,)
校验 0<=s,a<=3，b 属于 {0,1}，W 有限非负且每行和为 1       # 定义
对每个 episode i:
    用冻结 HMM 的相同转移及发射概率更新 W[i,:,:]              # Round19 Eq.(1)-(4)
    r[i] = sum over k=0..3 of W[i,k,a[i]]                      # Eq.(5)
    如果分支是 CORRECTNESS：
        u[i] = 2*r[i]-1                                        # Eq.(4)
    如果分支是 EXPECTED_PASS：
        v[i] = q_hat[a[i]] * r[i]                               # Eq.(2)
        u[i] = 2*v[i]-1                                         # Eq.(3)
    检查 r[i],v[i] 均有限且在 [0,1]；否则停止报错
    eta[i] = clip(eta0 + kappa*max(S[i]-tau,0), .02, .95)      # Round19 Eq.(10)
    old = m[i,s[i],a[i]]
    m[i,s[i],a[i]] = (1-eta[i])*old + eta[i]*u[i]              # Eq.(3)/(4)
    其他 15 个 cue-action cell 保持不变
记录完整 belief、r、q_hat[a]、v、u、eta、old/new memory 和 pass/accuracy

在各自的稳定校准集上运行同一的预测校准与阈值程序；每个 branch 独立拟合
在同一 evaluation world seeds 上生成两支；校验 episode ID 和 world seed 一一相同
按 episode 计算 EXPECTED_PASS - CORRECTNESS 差值，并进行预定分层 bootstrap
```

伪代码中检查的 episode 批次形状是 `[E,4,4]` 和 `[E]`。代码仍可用数值稳定的批量 HMM 矩阵运算实现；posterior 对 (k) 求和，target 逐 episode 查 (\hat q[a_i])，更新仅索引到 (m_i[s_i,a_i])。若后验归一化项为零、belief 非有限、q 索引越界、target 超出 ([-1,1]) 或 stage seed 不在预注册表，运行器必须报错停止，不可静默填值。

## 文献基线与方法边界

这轮候选不是新的 POMDP 解法；它是已有 belief-state 框架里的**单步期望效用目标**候选。文献用来解释数学建模依据和避免过度声称新颖性：

1. Smallwood & Sondik (1973), “The Optimal Control of Partially Observable Markov Processes over a Finite Horizon,” *Operations Research*, 21(5), 1071–1088. DOI [10.1287/opre.21.5.1071](https://doi.org/10.1287/opre.21.5.1071)。belief-state 与 POMDP 控制的经典来源；本环境只用有限状态过滤后验形成任务效用，不求解完整有限期 POMDP。
2. Kaelbling, Littman, & Cassandra (1998), “Planning and Acting in Partially Observable Stochastic Domains,” *Artificial Intelligence*, 101(1–2), 99–134. DOI [10.1016/S0004-3702(98)00023-X](https://doi.org/10.1016/S0004-3702(98)00023-X)。部分可观测决策与信念更新综述/框架，支持用 belief 表示可见历史对隐藏状态的后验。
3. Ghavamzadeh, Mannor, Pineau, & Tamar (2015), “Bayesian Reinforcement Learning: A Survey,” *Foundations and Trends in Machine Learning*, 8(5–6), 359–483. DOI [10.1561/2200000049](https://doi.org/10.1561/2200000049)。讨论不确定模型/参数下的 Bayesian RL；本轮冻结 Round-18 参数，因此不属于完整 Bayes-adaptive RL。
4. Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed. 是 raw reward/TD 更新的标准教科书基线；Round 19/20 复用既有门控记忆，不把候选称为新 RL 理论。

## 实验合同、指标与判定

- 分支：`posterior_correctness` 对 `posterior_expected_pass`；4 个基础 world × ideal/proxy feedback 共 8 个固定情景。
- 每情景 forecast calibration、threshold calibration、rate calibration 各 512 episodes；dev 2,048；evaluation 4,096；bootstrap 1,000 次。每分支各阶段独立校准，但两分支使用相同 stage seed 规则和同一 evaluation 世界种子。
- 新的 stage seeds 为 2026-12-01 预注册的一组不与 Round 19 重叠的值；冒烟运行另加共同非零 offset，且不纳入结果。
- 主要结果：所有 8 情景逐一报告 pass rate 配对差及区间；重点查看 `mid_episode_shift_noisy__historical_sft_proxy`。次要结果为动作准确率、切换后早/晚段通过率和 Brier。保留各自 mean-rate matched-fixed 相对比较，用于判断收益是否只来自更新频率。
- 统计单位是同世界配对 episode。先在每个场景内重采样 episode；宏结果再按四个基础 world 等权、同一 world 的 ideal/proxy 模式联合重采样。报告百分点差值、95% percentile bootstrap CI。窗口/步数不得当作独立样本。
- 支持该目标的证据要求：重点 noisy-proxy shift 的通过率不再为负，同时其余 profiles 不出现相当量级的新伤害；如果仅宏平均改善而关键情景仍负，判为 trade-off，不判为解决。动作准确率下降可以接受与否由 pass 这一预先指定主 outcome 决定，但必须并列表报。
- 若两者差异接近 0，停止继续枚举 target 变体，先检查 action-category exposure、各 (q_a) 的误差/覆盖，以及 memory cell 的复访次数。若重点 shift 改善但稳定 proxy 退化，失败类型记为“效用重加权导致 profile 迁移”，下一轮只针对该机制提出一个受控修改。

## 解释范围

仿真器中的类别通过率来自旧 SFT proxy 的汇总转化假设，四类操作评分尺度并非真实可比的人类效用。本轮只检验当前合成环境中 posterior correctness 与 posterior expected pass 两种更新目标的差异；不能推出真实 TAFFC 用户效果、模型情感或通用 RL 改善。自动报告必须同时给出逐情景数据，不能只给宏平均结论。
