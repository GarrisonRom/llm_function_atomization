# Round 24：q 在 HMM feedback likelihood 与 expected-pass utility 中的因子分解

## 研究问题与失败线索

Round 23 的 q32 分支把同一个 \(\hat q\) 同时用于 HMM feedback likelihood（影响隐藏状态后验和检测信号）及 expected-pass memory target（把正确后验转成预期通过效用）。在 mid_episode_shift_noisy__historical_sft_proxy 条件下 q32 相对 full-q 的通过率提高，但联合改变两个位置，无法判断来源。总体 action share 变化很小，也不能排除 belief、alarm gate、cue-action memory 更新和反馈的闭环作用。

本轮以 2×2 因子设计分别操纵：Likelihood factor \(L\)（HMM likelihood、belief、posterior correctness 和 log Bayes factor 使用 full-q 或一个 q32 split）以及 Utility factor \(U\)（expected-pass 目标的通过率乘数使用 full-q 或相同 q32 split）。每个 split 保留自己的 q32 向量，不把它们先平均。环境、\(\hat\rho,\hat\nu\)、奖励、状态转移、算法与同世界随机数固定。每臂都执行相同校准流程；实现中 full/full 基线只运行一次，其余臂分别重估 forecast calibrator、alarm threshold 和 rate calibration。因此结果是“通道干预加既有重校准”的系统级总效应，不是阈值固定时的局部偏导。

## 变量与张量

- \(r=1,\ldots,10\)：Round 23 q32 split 编号，seed 为 2026120411–2026120420。
- \(l,u\in\{0,1\}\)：likelihood / utility 因子；0=full-q，1=本 split 的 q32。
- \(p\)：稳定参数 profile。只替换 stationary_noisy__historical_sft_proxy；其他 profile 固定 full-q。
- \(q^F_p,q^{32,r}_p\in(0,1)^4\)：Round 23 的 full 512-episode 与第 r 个 32-episode q-only MAP-EM 向量。
- \(e=1,\ldots,E\)，\(t=0,\ldots,T-1\)：episode 和时间步；正式评估 \(E=4096,T=120\)。
- \(z,m,s,a\in\{0,1,2,3\}\)：隐藏目标、映射状态、cue 和动作；\(b\in\{0,1\}\)：通过反馈。联合潜在状态 \(x=(m,z)\) 有 16 个状态。
- \(H^L_t\in[0,1]^{E\times4\times4}\) 与 \(N^L_t\in[0,1]^{E\times4}\)：分别是 alternative 与 null HMM 的归一化后验；\(p^L_t=\sum_h H^L_t(h,a_t)\) 是所选动作正确的 alternative 后验概率。
- \(M_t\in\mathbb R^{E\times4\times4}\)：cue-action 记忆表；\(\eta_t\in[0.02,0.95]\)：既有报警门控产生的学习率。

环境使用真实情景 \(q^{env}\) 生成反馈；控制器只读 cue、action、feedback。真实目标不进入控制计算。

## 数学定义

### 1. 因子分配

令受影响 profile 为 \(p^*\)。对该 profile：

\[
q^L_{p^*,r,l}=\begin{cases}q^F_{p^*},&l=0\\q^{32,r}_{p^*},&l=1,\end{cases}\quad
q^U_{p^*,r,u}=\begin{cases}q^F_{p^*},&u=0\\q^{32,r}_{p^*},&u=1.\end{cases}\tag{1}
\]

其他 profile 在两个通道均使用 full-q。每个 split 的四格为 (0,0)、(1,0)、(0,1)、(1,1)。full/full 只运行一次；其余三格每 split 一次，共 31 臂。

### 2. Likelihood 通道：现有两模型 structured HMM

实现不是把 \((m,z)\) 合成一个单一 16 状态后验，而是同时维护一个 alternative posterior \(H_t^L(h,z)\in\mathbb R^{4\times4}\) 和一个 null posterior \(N_t^L(z)\in\mathbb R^4\)。\(h\in\{0,1,2,3\}\) 是 cue 映射偏移；\(h=0\) 也存在于 alternative，但 null 模型固定使用 \(h=0\) 的 cue likelihood。这个区别必须保留，因为代码分别计算 \(L_1\) 和 \(L_0\)。

两条转移分别为：

\[
T_H(h,h')=(1-H)\mathbf1[h=h']+\frac H3\mathbf1[h\ne h'],\quad
T_Z(z,z')=(1-\nu)\mathbf1[z=z']+\frac\nu4.
\tag{2}
\]

cue 似然和 feedback 似然为：

\[
O(s\mid h,z,\rho)=\begin{cases}\rho,&s=(h+z)\bmod4\\(1-\rho)/3,&\text{否则},\end{cases}
\]
\[
F_L(b\mid a,z,q^L)=\begin{cases}(q_z^L)^b(1-q_z^L)^{1-b},&a=z\\\mathbf1[b=0],&a\ne z.\end{cases}
\tag{3}
\]

第一个时间步的先验为 \(H^-_0(0,z)=1/4\)、其余 \(H^-_0(h,z)=0\)，以及 \(N^-_0(z)=1/4\)。后续时间步：

\[
H^-_t(h,z)=\sum_{h',z'}H^L_{t-1}(h',z')T_H(h',h)T_Z(z',z),\quad
N^-_t(z)=\sum_{z'}N^L_{t-1}(z')T_Z(z',z).
\]

令 \(e_t^L(h,z)=O(s_t\mid h,z,\hat\rho)F_L(b_t\mid a_t,z,q^L)\)，则实际代码对应的两个边际似然和归一化后验为：

\[
L_{1,t}^L=\sum_{h,z}H^-_t(h,z)e_t^L(h,z),\quad
L_{0,t}^L=\sum_zN^-_t(z)O(s_t\mid0,z,\hat\rho)F_L(b_t\mid a_t,z,q^L),
\]
\[
H_t^L(h,z)=\frac{H^-_t(h,z)e_t^L(h,z)}{L_{1,t}^L},\quad
N_t^L(z)=\frac{N^-_t(z)O(s_t\mid0,z,\hat\rho)F_L(b_t\mid a_t,z,q^L)}{L_{0,t}^L}.
\tag{4}
\]

任一 \(L_{1,t}^L,L_{0,t}^L\) 非正或非有限时停止该臂。选择动作的 alternative posterior correctness 为
\[
p_t^L=\sum_h H_t^L(h,a_t).
\]
q_L 还用于 forecast pass probability、\(\lambda_t^L=\log L_{1,t}^L-\log L_{0,t}^L\)、累计信号 \(S_t^L=\max(0,S_{t-1}^L+\lambda_t^L)\) 和门控
\[
\eta_t=\operatorname{clip}(\eta_0+g\max(S_t^L-c,0),0.02,0.95).
\tag{5}
\]

其中阈值 \(c\) 按现有 pooled stationary calibration 流程逐臂估计；这使估计包含 q_L 通道的下游重校准。

### 3. Utility 通道

\[
v_t^{L,U}=q^U_{a_t}p_t^L,\quad y_t^{L,U}=2v_t^{L,U}-1,\quad
M_{t+1}(s_t,a_t)=(1-\eta_t)M_t(s_t,a_t)+\eta_t y_t^{L,U}.
\tag{6}
\]

其余 memory 项保持不变。动作从 \(\operatorname{softmax}(M_t(s_t,\cdot)/\tau)\) 抽取，并沿用配对臂共享的随机数。q_U 不进入 belief 或 \(\eta_t\)；q_L 通过 posterior correctness 和 gate 影响记忆更新。

### 4. 因子对比和不确定性

令 \(Y_{r,lu,e,s}\) 表示 split r、因子臂 (l,u)、episode e、情景 s 的全程通过比例；full/full 的 \(Y_{00,e,s}\) 对所有 split 共用。定义每 split 的因子均值效应：

\[
\Delta_{L,r,s}=\tfrac12[(\bar Y_{r,10,s}-\bar Y_{00,s})+(\bar Y_{r,11,s}-\bar Y_{r,01,s})],
\]
\[
\Delta_{U,r,s}=\tfrac12[(\bar Y_{r,01,s}-\bar Y_{00,s})+(\bar Y_{r,11,s}-\bar Y_{r,10,s})],
\quad
\Delta_{LU,r,s}=\bar Y_{r,11,s}-\bar Y_{r,10,s}-\bar Y_{r,01,s}+\bar Y_{00,s}.
\tag{7}
\]

每个臂内按同世界 episode 配对差，进行 1,000 次 episode 有放回 bootstrap，报告均值的 2.5/97.5 百分位 CI。先报告每个 split 的效应，再报告 10 split 的均值、样本 SD 和范围。两层不确定性分开。10 个 hash split 是同一有限校准池的不同子集，不应称为独立原始数据来源。

## 逐步伪代码

~~~text
输入：Round23 full-q 与 q32_r01...r10；Round18 rho_hat、nu_hat；场景表；阶段 seeds
输出：31 因子臂、逐 episode/step trace、配对 CI、L/U/L×U 因子效应

读取 Round23 q estimates 与 Round18 参数快照，校验 SHA-256
令 p* = stationary_noisy__historical_sft_proxy
建 full/full 臂一次
对 r=1,...,10:
    取 q32_r[p*] 原向量
    建 q32/full、full/q32、q32/q32 三个臂                 # 式(1)
对每臂:
    以同阶段 seeds 生成 calibration/dev/evaluation worlds
    完整执行相同校准流程；仅 q_L 进入 feedback likelihood
    对每情景、episode 初始化 H[-1,0,z]=1/4、其余 H=0、N[-1,z]=1/4、M=0、S[-1]=0
    对 t=0,...,119:
        用共享动作随机数按 softmax(M[s,:]/temperature) 采样 action
        环境依据 z_t、q_env 和共享结果随机数生成 b_t
        以式(2)(3)计算 H/N 转移及发射，以式(4)分别递推 H_L、N_L
        检查 normalizer；失败则记 status=failed 并终止此臂
        用 q_L 计算两模型 likelihood、log-BF、S_t 与 eta_t           # 式(5)
        p_t=sum_h H_L[h,action]
        v_t=q_U[action]*p_t；target=2*v_t-1                         # 式(6)
        只按式(6)更新 M[s,action]；保存 q_L、q_U、p、eta、target
    保存 episode pass=mean_t(b_t)、accuracy=mean_t(action_t==z_t) 等
对每个 q32 臂:
    同 scenario、episode 与 full/full 做配对差；episode bootstrap 1000 次
对每 split 按式(7)计算 L、U、交互；汇总 split mean/SD/range
验证 31 臂、8 情景、episode 数、world seeds、动作/反馈计数及缺失记录
~~~

伪代码对应式 (1)–(7)。任何 NaN、空分母、越界状态都必须报错或按既定 NA 规则记录，不能当 0 补齐。

## 文献 baseline 与数学定位

1. **潜变量参数估计：** Dempster, Laird, & Rubin (1977), EM, [DOI](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)。本实验沿用固定 \(\rho,\nu\) 下的 q-only MAP-EM；点估计不等于保存参数后验。
2. **Belief-state 控制：** Smallwood & Sondik (1973), [DOI](https://doi.org/10.1287/opre.21.5.1071)；Kaelbling, Littman, & Cassandra (1998), [DOI](https://doi.org/10.1016/S0004-3702(98)00023-X)。
3. **参数不确定性：** Ghavamzadeh et al. (2015), Bayesian RL survey, [DOI](https://doi.org/10.1561/2200000049)，讨论模型/回报不确定性进入价值与策略的方式。本轮不声称实现完整 Bayesian-adaptive POMDP，而是做可控的组件因子干预。

Round 23 只改变 \((q^L,q^U)=(q,q)\)，相当于沿对角线联合干预。Round 24 加入横向/纵向对照，按式 (7)估计 likelihood 主效应、utility 主效应和交互。如果 L 主效应大，后续查 belief/log-BF 校准；U 主效应大，则查 plug-in q 对 utility 的影响及其不确定性；交互大，则检查 \(q^L\to p_t,\eta_t\) 与 \(q^U\to y_t\) 的反馈链。实验前不预设原因。

## 固定种子、预算和运行

- q32 split seeds 沿用 Round 23：2026120411–2026120420。
- Round 24 新阶段 base seeds：forecast=2026120501，threshold=2026120502，rate=2026120503，dev=2026120504，evaluation=2026120505；所有因子臂共用情景 world seeds。
- 每臂 calibration stages 各 512 episodes，dev 2,048，evaluation 4,096；8 个场景；episode bootstrap 1,000。
- 主情景：mid_episode_shift_noisy__historical_sft_proxy；另报告其他七情景和等权宏值。pass 是合成环境指标，不代表语言任务表现或人的体验。
- 正式运行拒绝覆盖已有输出目录；smoke run 使用独立输出目录和非零 seed offset。

~~~powershell
python simulations/taffc_cognitive_affect_v0_1/round24_q_pathway_factorial.py
~~~

输出：run_20261129_round24_q_pathway_factorial/。
