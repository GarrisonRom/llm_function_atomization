# Round 17：潜在任务映射 HMM 的序贯证据诊断

## 研究问题与边界

Round 16 发现，Bernoulli 成功率 CUSUM 的 stable/shift episode-max score AUC 约为 0.50–0.54。映射切换后，独立 Beta cell 的 null forecast 同步回落到约 0.50，观测通过率约 0.47；该误差太小、持续太短，无法越过 pooled 稳定阈值。

Round 17 只替换**变化证据模型**：从单元级成功率预测改为潜在目标—cue 映射—动作反馈联合似然。系统动作策略、反馈记忆更新式、世界随机数、任务和效用保持不变。

本轮是有界的 oracle-parameter diagnostic：检测器可读仿真配置中实际生成用的 cue reliability rho、goal transition noise nu 和 feedback rate q_z；运行期不能读取隐藏 goal z_t、映射切换标签、drift 标志或切换时刻，只读取 cue s_t、已选动作 a_t 和本步二元 feedback b_t。它回答“正确结构似然下，这些可观测量是否含有足够映射证据”，不是公平部署比较或最终候选。如果这个诊断上界有信号，下一轮再只研究从稳定校准数据估计 rho、nu、q_z。

## 变量与维度

- episode i=1,...,E；时间 t=0,...,119；切换场景的真实切换时刻仍由仿真器设为 60，但算法不知道。
- z_t∈{0,1,2,3}：隐藏任务目标，不提供给 detector。
- s_t∈{0,1,2,3}：可观测 cue。
- a_t∈{0,1,2,3}：在反馈前由现有记忆策略选定。
- b_t∈{0,1}：反馈；detector 只收到该反馈。
- k_t∈{0,1,2,3}：假设的 cyclic cue/goal mapping offset；关系 s≈(z+k) mod 4。
- W^0_t(z)：static-map null 的目标过滤分布，shape [E,4]。
- W^1_t(k,z)：switching-map alternative 的联合过滤分布，shape [E,4,4]。
- rho：观测 cue reliability；nu：目标保持/转移噪声率。
- q_z：目标为 z 时，动作正确后模拟通过的概率向量。

alternative map hazard H=.01；从一个 offset 变到其余 3 个时均分 hazard。target 转移使用场景中的 nu。H、rho、nu、q 作为参数已知只用于本诊断上界；任何部署主张必须把它们改为可估量。

## 两个竞争生成模型

### 目标动态

对任意上一目标 z'：

\[
T_\nu(z',z)=(1-\nu)\mathbf1[z=z']+\nu/4.
\tag{1}
\]

第一个目标均匀：P(z_0=z)=1/4。

### Cue 发射

mapping offset k 下：

\[
O_\rho(s\mid z,k)=
\begin{cases}
\rho,&s=(z+k)\bmod4,\\
(1-\rho)/3,&\text{otherwise}.
\end{cases}
\tag{2}
\]

### 反馈发射

\[
F(b\mid a,z;q)=
\begin{cases}
q_z^b(1-q_z)^{1-b},&a=z,\\
\mathbf1[b=0],&a\ne z.
\end{cases}
\tag{3}
\]

这忠实表示仿真器：只有 action==goal 时才有非零通过率；错误动作必定给 b=0。

### Null：映射始终为初始 offset 0

W^0 的下一步预测：
\[
\bar W^0_t(z)=\sum_{z'}W^0_{t-1}(z')T_\nu(z',z).
\tag{4}
\]
在 t=0 时 \(\bar W^0_0(z)=1/4\)。

在看到 cue 和 action、但未见 feedback 时，null 预测通过率：
\[
\hat p^0_t=
\frac{\sum_z\bar W^0_t(z)O_\rho(s_t\mid z,0)\mathbf1[a_t=z]q_z}
{\sum_z\bar W^0_t(z)O_\rho(s_t\mid z,0)}.
\tag{5}
\]

null 下当前联合观测 (s_t,b_t) 的条件似然：
\[
L^0_t=\sum_z\bar W^0_t(z)O_\rho(s_t\mid z,0)F(b_t\mid a_t,z;q).
\tag{6}
\]
更新：
\[
W^0_t(z)=
\frac{\bar W^0_t(z)O_\rho(s_t\mid z,0)F(b_t\mid a_t,z;q)}
{L^0_t}.
\tag{7}
\]

### Alternative：映射 offset 可按 hazard 切换

mapping transition：
\[
P_H(k\mid k')=
\begin{cases}
1-H,&k=k',\\
H/3,&k\ne k'.
\end{cases}
\tag{8}
\]

alternative 的一步预测联合状态：
\[
\bar W^1_t(k,z)=\sum_{k',z'}W^1_{t-1}(k',z')P_H(k\mid k')T_\nu(z',z).
\tag{9}
\]
t=0 初始 offset k=0 且目标均匀：\(\bar W^1_0(k,z)=\mathbf1[k=0]/4\)。

Cue/action 条件下 alternative forecast：
\[
\hat p^1_t=
\frac{\sum_{k,z}\bar W^1_t(k,z)O_\rho(s_t\mid z,k)\mathbf1[a_t=z]q_z}
{\sum_{k,z}\bar W^1_t(k,z)O_\rho(s_t\mid z,k)}.
\tag{10}
\]

alternative 的当前联合观测似然：
\[
L^1_t=\sum_{k,z}\bar W^1_t(k,z)O_\rho(s_t\mid z,k)F(b_t\mid a_t,z;q).
\tag{11}
\]
更新：
\[
W^1_t(k,z)=
\frac{\bar W^1_t(k,z)O_\rho(s_t\mid z,k)F(b_t\mid a_t,z;q)}
{L^1_t}.
\tag{12}
\]

双方都条件化在实际 action a_t 上。action 在观察 b_t 前已经按相同 controller 决定，因此 action 策略概率在这两个世界模型的条件 likelihood ratio 中不进入。

## 变化证据、触发与动作干预

每步两模型的 prequential log Bayes factor increment：
\[
\ell_t=\log L^1_t-\log L^0_t.
\tag{13}
\]
\[
B_t=B_{t-1}+\ell_t,\quad B_{-1}=0,\qquad
S_t=\max(0,B_t).
\tag{14}
\]

B_t 是 switching-map HMM 相对于 static-map HMM 的累计 log predictive Bayes factor；alternative 对 map offset 的不确定性通过 W^1 的 Markov 转移积分，而不是取 max 或使用固定通过率下降量。S_t 只把负 log BF 截为 0，以避免负证据驱动增强更新。

独立 stationary threshold-calibration episodes 固定 eta=.5，记录 \(M_i=\max_{0\le t<120}S_{it}\)。设
\[
\tau=\widehat Q^{higher}_{.95}(M_i),\quad A_t=\mathbf1[S_t>\tau].
\tag{15}
\]
gate 与记忆保持冻结：
\[
\eta_t=\operatorname{clip}\{0.5+0.45\max(S_t-\tau,0),0.02,0.95\},
\tag{16}
\]
\[
m_{t+1}[s_t,a_t]=(1-\eta_t)m_t[s_t,a_t]+\eta_t(2b_t-1).
\tag{17}
\]

alternative forecast 分开保存原始值与校准值：
\[
p^{1,raw}_t=\hat p^1_t,\qquad
p^{1,cal}_t=\operatorname{clip}\{\sigma(c_0+c_1\operatorname{logit}(p^{1,raw}_t)),10^{-6},1-10^{-6}\}.
\tag{18}
\]
\(c_0,c_1\) 只用独立 stable-only forecast-calibration episodes 拟合，且 \(c_1\ge0\)。主 forecast Brier 为 \(\frac1{ET}\sum_{i,t}(b_{it}-p^{1,cal}_{it})^2\)；原始 Brier 使用 \(p^{1,raw}\) 单独报告。检测 log-BF 使用原始联合生成似然 \(L^0_t,L^1_t\)，不经过 Platt 变换。null forecast \(p^0_t\) 另存用于生成机制诊断。三个预测字段不可互相覆盖。

## 先验信息范围与公平性

本诊断 exact-access 参数为：
- 由环境配置读取 rho 与 nu；
- 由当前反馈模式读取生成器的 q_z；
- 不读取隐藏 z、drift 标签、map-change true time；
- mapping 候选集合总是四种 cyclic offsets，不删掉未发生的候选。

因此结果只能作为“给定正确观测/反馈参数和正确 mapping family 时的结构信息上界”。它和 Round 15/16 detector 的信息预算不相同；需要并列标识 diagnostic-oracle，不作为候选击败既有方法的公平证明。下一轮估计 rho、nu、q_z 后才可检查非 oracle 泛化。

实现中用固定、显式的 scenario 调用序列给 HMM 提供生成参数：校准阶段为 `stationary_clean__ideal_correct`、`stationary_clean__historical_sft_proxy`、`stationary_noisy__ideal_correct`、`stationary_noisy__historical_sft_proxy`；其余阶段按 scenario registry 的八项顺序调用。参数读取只从基础场景中取 \(\rho,\nu\)，不读取 `drift` 字段；函数按 stage 调用计数检查顺序。隐藏 goal 只被仿真环境用来产生反馈及计算任务指标，过滤与 likelihood 公式仅用 cue、action、feedback。

## 阶段与基线

| 阶段 | 条件 | 每条件 episodes | 用途 |
|---|---:|---:|---|
| HMM forecast calibration | 4 stable | 512 | 收集 alternative raw forecast 并拟合 Platt |
| threshold calibration | 4 stable、新 seed | 512 | episode FWER |
| rate calibration | 8 | 512 | HMM detector 自己的 matched-fixed eta |
| dev | 8 | 2,048 | 诊断 |
| evaluation | 8 | 4,096 | 独立确认 |

新阶段基础 seeds：forecast 2026112981、threshold 2026112982、rate 2026112983、dev 2026112984、evaluation 2026112985。正式 run 使用 seed offset 0；冒烟 run 使用统一的非零 seed offset，以确保 pilot 与正式确认集不共享随机 episode。stage world seeds 按 base scenario 派生；跨 stage 不重复。三个运行分支在相同 stage/episode 使用共同外部 world 与随机数，运行器会比较各分支的 world-seed 字典并在不一致时中止：
1. HMM structural-BF diagnostic（本轮唯一被研究的方法变化）；
2. Round 16 finite-grid generalized CUSUM；
3. 单一备择 \(D=\{0.40\}\) 的 fixed d=0.40 Page CUSUM。该分支必须只维护一条 CUSUM 轨迹；不能误跑成四幅度网格。
每个 detector 有自己的 threshold 和 mean-rate matched-fixed 控制；Round 8 anchor 作为行为锚点。

## 指标

episode task pass、action accuracy、四个时间窗口、校准/原始 forecast Brier、episode-any-alarm FWER、条件误报、switch detection given no pre-alarm、first alarm location、mean eta。另保存每步 L0、L1、ell、B、S、两模型原始 forecast 与 HMM alternative 的校准 forecast、map posterior P(k|history)、active action/cue 和 threshold crossing，用以定位模型如何获得证据。episode 是唯一 bootstrap 单位。

## 公式对应伪代码

~~~
初始化：W0_null[z]=1/4；W0_alt[k,z]=1[k=0]/4；B=0；memory=0

for t=0,...,119:
  观察 cue s；用旧 memory 和共同动作随机数选 action a
  环境根据隐藏 goal 和 q_z 生成反馈 b；detector 只读取 s,a,b
  用式(1)构造目标 transition T_nu
  用式(4),(9)从旧 W 生成 null / alternative prior
  对 null 使用固定 k=0，按式(2),(3),(6)求 L0、p0；按式(7)归一更新 W0
  对 alternative 遍历所有 k,z，按式(2),(3),(11)求 L1、p1；按式(12)归一更新 W1
  ell=log(L1)-log(L0); B=B+ell; S=max(0,B)                 # 式(13)-(14)
  保存 p1_raw；对其应用已冻结的 stable-only Platt 参数得到 p1_cal # 式(18)
  threshold calibration 取每 episode max_t S 的 higher 95% 分位 # 式(15)
  eta=clip(.5+.45*max(S-tau,0),.02,.95)                    # 式(16)
  用本步 b 更新选中 memory cell                         # 式(17)
  保存 likelihood、filter、forecast、trigger 与 task trace

dev/evaluation:
  HMM、D=[.05,.10,.20,.40]、D=[.40] 三个 detector 与各自 matched fixed、Round8 anchor 用共同随机世界重放
  以 episode 配对构造逐条件区间和四 world equal-weight 宏区间
~~~

归一化似然若非有限/非正、belief 总量为零或任一输入参数越界立即报错。目标类别循环 mod 4；offset k 的语义固定为 s=(z+k) mod 4。所有状态均在处理当步 feedback 后更新；action 先于 feedback 产生。

## 文献依据

- Fan & Lu (2020), “An online Bayesian approach to change-point detection for categorical data,” Knowledge-Based Systems 196:105792. DOI [10.1016/j.knosys.2020.105792](https://doi.org/10.1016/j.knosys.2020.105792)：在线类别型数据变化检测。
- Ko, Chong & Ghosh (2015), “Dirichlet Process Hidden Markov Multiple Change-point Model,” Bayesian Analysis 10(2):275–296. DOI [10.1214/14-BA910](https://doi.org/10.1214/14-ba910)：HMM 状态表示多变点的贝叶斯建模。
- Kohlmorgen (1999), “Fast change point detection in switching dynamics using a hidden Markov model of prediction experts,” ICANN '99, pp. 204–209. DOI [10.1049/cp:19991109](https://doi.org/10.1049/cp:19991109)：switching dynamics 与 HMM 预测专家。
- Adams & MacKay (2007), “Bayesian Online Changepoint Detection,” arXiv:0710.3742：run-length posterior 背景；Round 17 使用的是有限状态 HMM Bayes factor，不等同于其原算法。
- Page (1954) CUSUM 与 Round 13–16 作为固定对照路线，不是 Round 17 结构模型的来源声明。

## 判读规则

- HMM oracle detector 在 shift/stable episode-max score 的 AUC 与 detection 提升：当前反馈轨迹含映射结构信息，Round 13–16 的瓶颈在 success-rate likelihood factorization；后续仅改参数估计，移除 oracle。
- HMM score 仍近随机且不触发：即使给出正确 simulator parameters，现有 policy 轨迹也没有足够映射证据，先考虑策略适应/信号可观测性，不再加检测模型。
- HMM AUC/报警改善但 pass utility 无提升：证据检测可行，gate-to-memory update 是下一轮唯一研究模块。
- 任何结论醒目标注 oracle 参数访问，不能将上界诊断写成部署方法结果。

