# Round 22：后验效用对 q 校准样本量的敏感性

## 研究问题

Round 21 在同一批 evaluation worlds 中确认，posterior expected-pass 相对 raw feedback 的宏通过率提高 +0.828 pp、相对 posterior correctness 提高 +0.277 pp；但 proxy (q_a) 来自不同功能的旧评分合同，概率质量是否可信仍是主要风险。

Round 22 保持后验 expected-pass 方法不变，仅改变用于估计反馈通过率向量 (q=(q_0,q_1,q_2,q_3)) 的稳定校准 episode 数。比较每个 profile (n\in\{8,32,128,512\})，并使用 3 个独立、嵌套随机子样本重复 (8/32/128)，完整 512 episode 数据只运行一次。HMM 形式、cue 可靠度 (hat\rho)、目标转移率 (hat\nu)、memory gate、行为/奖励生成、训练与 evaluation seeds 均保持相同。q 的估计样本量同时影响 HMM feedback likelihood 和 expected-pass target，因为两者在方法中都使用同一个 q 估计。

该敏感性分析检验方法是否依赖大量且非常精确的 q 校准。合成状态仍是数学变量，不代表 AI 有真实情绪。

## 观测、参数与索引

- profile (p\in\{1,2,3,4\})：stable clean/noisy × ideal/proxy 四种稳定校准环境；其 mapping shift evaluation 使用相应 stable profile 的 q 估计。
- 每个 profile 有 512 条独立 calibration episode；第 (i) 条有 (T=120) 个观测，包含 cue (s_{it}\in\{0,1,2,3\})、动作 (a_{it}\in\{0,1,2,3\})、二元 feedback (b_{it}\in\{0,1\})。Estimator 不读隐藏目标 (z_{it}) 或 drift 标签。
- 固定 (\hat\rho_p,\hat\nu_p) 来自 Round 18 stable-only 参数文件；Round 22 仅重新估计 q。潜在状态 (z_t\in\{0,1,2,3\})，有限 HMM 转移 (T_{zz'}=(1-\nu)\mathbf1[z=z']+\nu/4)。
- (q_a=P(b=1\mid z=a_{t}=a)) 是环境中选中正确目标后通过的概率。
- 每个重复 (r\in\{1,2,3\}) 按 profile 与固定 hash seed 对 512 个 episode 进行确定性排序；取前 8、32、128 个构成嵌套子集。512 分支用全部数据，不重复。

## 固定 ρ/ν 的 q-only MAP-EM

对某 profile 的 (n) 个选中 episode 和当前 (q^{(j)})，定义 emissions：

\[
e_{it}(z;q)=O(s_{it}\mid z,\hat\rho_p)F(b_{it}\mid a_{it},z,q),
\]
\[
O(s\mid z,\rho)=\begin{cases}\rho,&s=z,\\(1-\rho)/3,&s\ne z,\end{cases}
\quad
F(b\mid a,z,q)=\begin{cases}
q_z^b(1-q_z)^{1-b},&a=z,\\
\mathbf1[b=0],&a\ne z.
\end{cases}
\tag{1}
\]

使用平稳初始状态 (P(z_0)=1/4)，通过 forward–backward 计算 smoothed posterior：

\[
\alpha_{i0}(z)=\frac{e_{i0}(z)}{\sum_u e_{i0}(u)},\qquad
\alpha_{it}(z')=\frac{e_{it}(z')\sum_z\alpha_{i,t-1}(z)T_{zz'}}{c_{it}},
\quad c_{it}=\sum_{z'}e_{it}(z')\sum_z\alpha_{i,t-1}(z)T_{zz'},
\tag{2}
\]
\[
\beta_{i,T-1}(z)=1,\qquad
\beta_{it}(z)=\frac{\sum_{z'}T_{zz'}e_{i,t+1}(z')\beta_{i,t+1}(z')}{c_{i,t+1}},
\qquad
\gamma_{it}(z)=\frac{\alpha_{it}(z)\beta_{it}(z)}{\sum_u\alpha_{it}(u)\beta_{it}(u)}.
\tag{3}
\]

对应期望完全数据统计量：

\[
N_{pa}=\sum_{i=1}^{n}\sum_{t=0}^{T-1}\mathbf1[a_{it}=a]\gamma_{it}(a),\qquad
S_{pa}=\sum_{i=1}^{n}\sum_{t=0}^{T-1}\mathbf1[a_{it}=a]\gamma_{it}(a)b_{it}.
\tag{4}
\]

每次 M 步使用 (q_a\) 的 independent Beta(2,2) prior，目标 MAP 更新为：

\[
q_{pa}^{(j+1)}=\operatorname{clip}\left(\frac{S_{pa}^{(j)}+1}{N_{pa}^{(j)}+2},10^{-5},1-10^{-5}\right).
\tag{5}
\]

初始化 (q^{(0)}=(0.75,0.75,0.75,0.75))；若 μm (\max_a|q_a^{(j+1)}-q_a^{(j)}|<10^{-6})，停止；最多 200 次。每个公式中 profile 内对 episode 与时间求和，不跨 profile 池化。若 (N_{pa}=0)，式 (5) 回到先验众数 0.5（clip 不改变）；若任一 forward/backward normalizer 非有限或不大于 0，则停止报错。

q 估计结果作为 branch 的环境反馈似然参数及 memory target 系数：

\[
r_t=\sum_k W_t(k,a_t),\qquad
u_t=2\hat q_{p,a_t}^{(n,r)}r_t-1,
\qquad
m_{t+1}[s_t,a_t]=(1-\eta_t)m_t[s_t,a_t]+\eta_tu_t.
\tag{6}
\]

这里 (W_t) 是同一 branch 用 ((\hat\rho_p,\hat\nu_p,\hat q_p^{(n,r)})) 算出的 mapping-HMM posterior；alarm evidence 与 η gate 仍用原算法。输入 evaluation 时运行器不读取隐藏 (z)，隐藏目标只用于模拟器生成 (b) 及事后计算任务指标。

## 与公式逐一对应的伪代码

```text
输入：4 个 stable profile 的 [episode,120] cue/action/feedback；冻结 rho_hat、nu_hat；
      sample sizes {8,32,128,512}；3 个子样本 hash seed；Beta(2,2)
输出：每个 (profile, n, repeat) 的 q_hat[4]、有效 expected counts、收敛轨迹

for 每个 profile p:
  按 SHA256(repeat_seed || profile_id || episode_id) 升序排 512 个 episode
  对 repeat r=1,2,3:
    对 n=8,32,128:
      C = 排序后的前 n 个完整 episode                         # 数据定义
      q = [0.75,0.75,0.75,0.75]
      for iteration j=0,...,199:
        对每个 episode i 初始化 alpha[0,z]=1/4 * emission(cue,action,feedback;q) # (1),(2)
        若任一 alpha normalizer <=0 或非有限，立即停止
        对 t=1,...,119 按 (2) 前向递推并保存 c[i,t]
        令 beta[i,119,z]=1；按 t=118,...,0 反向递推                 # (3)
        gamma[i,t,z]=alpha*beta / sum_z(alpha*beta)                 # (3)
        对 a=0,...,3:
          N[a]=sum_i,t 1[action[i,t]=a]*gamma[i,t,a]               # (4)
          S[a]=sum_i,t 1[action[i,t]=a]*gamma[i,t,a]*feedback[i,t]  # (4)
          q_new[a]=clip((S[a]+1)/(N[a]+2), 1e-5,1-1e-5)             # (5)
        若 max_abs(q_new-q)<1e-6: q=q_new; 标记 converged; break
        q=q_new
      保存 n、repeat、profile、q、N、S、iteration_count、converged
  对 n=512，用 512 条完整 episode 同样拟合一次，不依赖 repeat

for 每个 q 估计分支:
  对每个 world 运行固定 HMM/gate 和 expected-pass memory update           # (6)
  所有分支共享 evaluation world seeds；配对 episode 指标并保存完整配置
```

该伪代码中的 `emission`、forward、backward、normalization 和 expected counts 均由式 (1)–(5) 定义；实现可用向量化计算，但必须保持对 (z) 的 4 状态求和轴。估计结果只读观测稳定 calibration 序列；每个 evaluation branch 用自己 q 的 Posterior 和同一个 (q) target，不把 calibration truth 输入控制器。

## 实验设置和文献基线

- q 校准数据：Round-18 `parameter_calibration_sequences.csv`，每 profile 512 × 120，共 245,760 条 step-level 观测。该文件只含 cue/action/feedback，不含隐藏目标；用其 SHA-256 记录来源。
- Subset seed：3 个不同 hash seed；n=8/32/128 在每个 seed 内嵌套；n=512 使用完整序列。
- 10 个策略分支：3×3 个小样本校准支路 + 1 个 full-512 分支。每支 forecast/threshold/rate calibration 各 512 episodes，dev 2,048，evaluation 4,096，1,000 bootstrap replicates；相同 stage seeds 生成共同 worlds。
- 主指标：q_n 小样本 expected-pass 减 q_512 full-data expected-pass 的分情景 pass rate 配对差；对 3 个独立子样本 seed 分别报告估计与区间，再报告三次效果的均值和范围。主要统计单位仍为 episode；子样本 seed 是 q 估计层级的重复单位。
- 次要指标：action accuracy、Brier、stable any-alarm、shift detection、q 参数误差。仅在参数拟合完成后，允许把 Round-18 JSON 的 `validation_only_truth.q` 用于 q 误差诊断；真值不会进入 q 更新、belief、target 或动作。
- 文献定位：Dempster, Laird, & Rubin (1977), “Maximum Likelihood from Incomplete Data Via the EM Algorithm,” *JRSS B*, 39(1), 1–22, DOI [10.1111/j.2517-6161.1977.tb01600.x]，支撑潜在正确状态的 forward–backward expected sufficient counts；Ghavamzadeh et al. (2015), Bayesian RL survey, DOI [10.1561/2200000049]，讨论模型/回报不确定性怎样影响决策；Beta(2,2) 为透明的弱对称先验，本轮不声称它是普适最佳先验。

解释规则：如果 n 变小时 q MAE 增大且 pass 收益衰减/反转，说明方法依赖可靠 q 校准；如果 q error 增大但行为仍稳定，支持相对鲁棒；如果 q estimate 有明显方差、但三个子样本 repeat 效果方向不一致，本轮结论应标为校准样本不确定，不能凭三次均值宣称稳健。单次 q 校准子样本的 episode-level CI 是条件于该估计的 Monte Carlo 误差，不代替 calibration-split 变异。
