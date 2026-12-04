# Round 12：跨 cue–action 单元共享的全局 BOCPD

## 为什么改这一层

Round 10/11 为 16 个 cue–action 单元各自维护一条 run-length posterior；hazard 只在该单元被访问时推进。Round 11 稳定 episode-any-alarm 的总体评价比例约 5.22%，但 clean/ideal 条件约 14.4%，而 noisy 条件为 0%。四个切换条件的检测功效也低；全局通过率相对固定率几乎无差别，平均更新率几乎正好为 0.5。

本轮只修改**变化点后验的共享结构和时钟**。每条 episode 改为一个共享全局变化点后验；该后验每个全局时间步更新。每个 run-length 假设内仍为 16 个 cue–action 单元分别维护 Beta 成功率。其余动作策略、反馈定义、记忆更新映射及对照保持不变。

待检验假设：模拟中的映射切换是全局共同事件，因此不同 cue–action 单元的反馈变化可通过共享一个变点后验累积。它是对多序列变化点文献的简化在线适配，不是新的 BOCPD 通用理论。

## Round 11 结果给出的数学线索

Round 11 阈值校准把 pooled 稳定 episode-any-alarm 控制在约 5.22%，但不同噪声层差异明显；切换 noisy 条件几乎不触发。阈值松紧因此不能单独解释问题。Round 10/11 的每个单元独立模型把一次全局 regime change 拆成许多低访问子序列，各自积累证据、各自估计误报；这降低了全局共享变化证据的有效样本量。

更根本的困难仍在：反馈 b=0 可能表示动作选错，也可能是 proxy 随机失败；检测器看不到目标 z，也看不到未选动作的反事实反馈。因此，单个失败观测并不能直接说明映射改变。共享后验只可能更有效地累积多单元证据，并不保证环境变化可识别。

## 仿真设定与符号

- i=1,...,E：episode，唯一主要统计独立单位。
- t=0,...,119：全局时间步；映射变化环境在 t=60 改变 cue-target 关系。
- s_it∈{0,1,2,3}：观测 cue；a_it∈{0,1,2,3}：选择动作；b_it∈{0,1}：通过反馈。
- z_it：隐藏目标，检测器不可见。反馈为 b_it=1[a_it=z_it]1[U^b_it<q_zit]。
- j=(s,a) 表示 16 个 cue-action 单元。
- R_it(r)：episode i 在全局步 t 后的运行长度 r 后验，r∈{0,...,120}。Tensor shape [E,121]，初始 R_i0(0)=1。
- α_it r s a、β_it r s a：若当前 regime 已持续 r 步，各 cue-action 单元的 Beta 充分统计量。Tensor shape [E,121,4,4]，所有新 regime 分支用 Beta(1,1)。
- m_it∈[-1,1]^(4×4)：策略记忆，初值 0。
- H=0.01：每个全局时间步作用一次的 hazard。
- η0=0.5，κ=0.45，softmax 温度 Ts=0.003125。
- ideal 模式使用 q_k=1；historical proxy 模式使用旧摘要中四个操作的代理成功率。Proxy 仍只是模拟参数，不是语义真值。
- 四个基础世界沿用 Round 10/11：stationary_clean、stationary_noisy、mid_episode_mapping_shift、mid_episode_shift_noisy，每个分别配 ideal_correct 和 historical_sft_proxy，共八个固定条件。

候选方法只观察当前 cue、动作和二元反馈。动作策略、hidden target、实际噪声、proxy 结果生成规则不向检测器暴露。所有比较方法共享外部世界及动作/结果随机数。

## 数学定义与逐时顺序

### 动作与反馈

先用更新前的 memory 选动作：

\[
\pi_{it}(a\mid s_{it})=
\frac{\exp(m_{it}[s_{it},a]/T_s)}
{\sum_{a'=0}^{3}\exp(m_{it}[s_{it},a']/T_s)},\qquad
a_{it}=F^{-1}_{\pi_{it}}(U^a_{it}). \tag{1}
\]

环境随后产生反馈：

\[
b_{it}=\mathbf1[a_{it}=z_{it}]\mathbf1[U^b_{it}<q_{z_{it}}]. \tag{2}
\]

### 共享 run-length posterior 的预测分支

当前观察单元 j=(s_it,a_it)。在旧运行段 r 下，该 cell 的 Beta 后验均值为

\[
\mu_{it,r}=
\frac{\alpha_{i,t-1,r,s_{it},a_{it}}}
{\alpha_{i,t-1,r,s_{it},a_{it}}+
 \beta_{i,t-1,r,s_{it},a_{it}}}. \tag{3}
\]

观测反馈前的预测概率为

\[
\widehat p^-_{it}=
\frac H2 +(1-H)\sum_{r=0}^{t-1}R_{i,t-1}(r)\mu_{it,r}. \tag{4}
\]

其中新 regime 的 Beta(1,1) 预测均值为 1/2。此预测仅用于 Brier 诊断，不是任务得分。

Bernoulli 似然为

\[
L_{it,r}=\mu_{it,r}^{b_{it}}(1-\mu_{it,r})^{1-b_{it}}. \tag{5}
\]

### 全局变点递推

一个全局时间步有一个新 regime 分支和所有旧 regime 延续分支：

\[
\widetilde R_{it}(0)=H/2,\qquad
\widetilde R_{it}(r+1)=(1-H)R_{i,t-1}(r)L_{it,r}. \tag{6}
\]

\[
Z_{it}=\sum_{r=0}^{t}\widetilde R_{it}(r),\quad
R_{it}(r)=\widetilde R_{it}(r)/Z_{it},\quad
\gamma_{it}=R_{it}(0). \tag{7}
\]

若 Z 非有限或非正，程序停止报错。容量为 121；最高合法 run length 到达 120 时不能继续右移，因此没有溢出。未激活的长 run-length 后验质量为 0。

每个 run-length 分支有自己的 16-cell 充分统计量。新 regime 分支将所有单元重置到先验，再只把当前观测加入当前 cell：

\[
\alpha_{it,0,s',a'}=
\begin{cases}1+b_{it},&(s',a')=(s_{it},a_{it}),\\1,&\text{otherwise},\end{cases}
\]
\[
\beta_{it,0,s',a'}=
\begin{cases}1+(1-b_{it}),&(s',a')=(s_{it},a_{it}),\\1,&\text{otherwise}.\end{cases} \tag{8}
\]

旧 regime 的增长分支继承全部 cell 计数，只更新被观察 cell：

\[
\alpha_{it,r+1,s',a'}=\alpha_{i,t-1,r,s',a'}
+b_{it}\mathbf1[(s',a')=(s_{it},a_{it})], \tag{9}
\]
\[
\beta_{it,r+1,s',a'}=\beta_{i,t-1,r,s',a'}
+(1-b_{it})\mathbf1[(s',a')=(s_{it},a_{it})]. \tag{10}
\]

这样，变化点后验在每个全局步只更新一次；该步似然使用本步被选 cell 在每个 regime 分支中的预测值。其他 cell 的历史通过它们对各 run-length 分支所保留的 Beta 统计量进入后续检测。

### 5% episode 误报目标的重新校准

Round 11 的数值阈值约 0.1832 来自独立 per-cell posterior，不能直接应用到 global posterior。报警校准流程不变，但新模型必须重新拟合阈值。

只在无 mapping shift 的四个稳定条件上，以固定 η=0.5 运行 monitor。每条 episode 的极值统计量为

\[
M_i=\max_{0\le t<120}\gamma_{it}. \tag{11}
\]

将 4 个稳定条件等量合并，取 higher empirical 95% quantile：

\[
\tau=\widehat Q^{higher}_{0.95}(\{M_i:i\text{ 为稳定校准 episode}\}). \tag{12}
\]

严格超过阈值才报警：

\[
A_{it}=\mathbf1[\gamma_{it}>\tau]. \tag{13}
\]

校准集 episode-any-alarm 经验比例不超过目标 5%；evaluation 在独立种子上报告实际误报率。经验校准不构成跨分布误报保证。

### 记忆更新

\[
\eta_{it}=\operatorname{clip}\left(
0.5+0.45\max(\gamma_{it}-\tau,0),0.02,0.95
\right), \tag{14}
\]
\[
m_{i,t+1}[s_{it},a_{it}]
=(1-\eta_{it})m_{it}[s_{it},a_{it}]
+\eta_{it}(2b_{it}-1). \tag{15}
\]

其他 memory 单元不变。动作在反馈之前产生，因此当前反馈不会泄漏到当前动作。

## 三个比较方法

1. **Global BOCPD FWER**：全局共享 run-length posterior；threshold 由独立稳定 calibration 阶段决定。
2. **Matched fixed**：在新 seed 的独立更新率 calibration 上，先对每个固定条件求 episode 平均 η，再八条件等权平均；使用所得单一固定 η。该组匹配平均更新量，不匹配时点。
3. **Round 8 anchor**：冻结原参数 eta0=0.5、kappa=0.5、tau=0.1、temperature=0.003125，依照旧实现原样回放。

参数冻结：H=.01、Beta(1,1)、η0=.5、κ=.45、T=.003125；不对切换结果挑参数。

## 阶段、种子和样本量

| 阶段 | 条件 | Episodes/条件 | 用途 |
|---|---:|---:|---|
| threshold calibration | 四种稳定条件 | 512 | 仅拟合 global posterior 的阈值 τ |
| rate calibration | 全部八条件 | 512 | 仅拟合匹配固定更新率 |
| dev | 全部八条件 | 2,048 | 诊断 |
| evaluation | 全部八条件 | 4,096 | 独立评估 |

基础种子依次为 2026112931、2026112932、2026112933、2026112934。每个场景的实际 world seed 由原 world_seed 函数对 base scenario 名派生；同一基础世界的 ideal/proxy 两种模式共享 world seed。阶段间 seed 集合不重合，脚本检查。发生 mapping shift 的时刻只用于最终离线诊断，不输入算法。

历史 proxy 哈希、依赖代码哈希、全部实际 world seeds、配置和状态写入 run_20261129_round12_global_bocpd 目录。

## 指标与统计合同

- 主结果：episode 全程通过率，candidate−matched-fixed 的配对差；八个固定条件等权宏平均及 95% percentile paired bootstrap 区间。
- 辅助行为：动作准确率，全程与 [30,60)、[60,70)、[70,90)、[90,120) 的通过率/准确率。
- 稳定误报：每个 stationary 条件中，至少出现一次 γ>τ 的 episode 比例；另报四稳定条件 pooled 误报。
- 切换检测：dynamic 条件的 t<60 报警比例、t≥60 报警比例，以及“切换前无报警 episode 中，切换后至少一次报警”的比例和首次后半段报警步偏移。
- 更新影响：episode 平均 η、触发步比例、episode-any-alarm；若 η 均值与 0.5 几乎相同，必须注明行为接近 fixed。
- 概率预测：逐 episode Brier 为 120^{-1}Σ_t(b_it−p_hat^-_it)^2；另报预测均值减实际通过率。Brier 不等于任务质量。
- 统计单位：完整 episode。先在 episode 内计算比例，再跨 episode bootstrap；不把 120 个时间步当作独立样本。
- Bootstrap 配对：同方法共享外部随机数，按 episode 对齐做差后重采样。宏区间按四个预先固定 base world 内联合重采样 ideal/proxy episodes，再四世界等权平均；不把四个 world 当随机总体。

## 与公式一一对应的伪代码

~~~text
输入：world[E,120]，四类 proxy rate，H=.01，阈值 τ
状态：memory[E,4,4]=0
      R[E,121]=0，R[:,0]=1
      alpha,beta[E,121,4,4]=1

for global time t=0,...,119:
  s=obs[:,t]；按式(1)与共同 U_action 选择 a
  按式(2)产生反馈 b
  对每条 episode 和旧全局 run length r：
    读取当前 cell 的 Beta 均值 μ[r,s,a]                      # 式(3)
  依据旧 R 与 μ 得到观测前 p_hat_minus                   # 式(4)
  对每个 r 计算当前 b 的 Bernoulli likelihood               # 式(5)
  设置新变点分支质量 H/2；旧分支乘 (1-H)*R*likelihood 后右移 # 式(6)
  归一化新 posterior，gamma=R_new[0]                         # 式(7)
  新段分支：重置所有 16 个 Beta cell；当前 cell 累加 b       # 式(8)
  每个增长分支：复制所有旧 cell 计数，只更新当前 cell         # 式(9),(10)
  若 gamma>tau 则触发                                     # 式(13)
  用式(14)计算 eta，仅更新当前 memory cell                 # 式(15)
  保存预测、gamma、报警、eta、动作、反馈

threshold calibration:
  只在 stationary 条件以 eta=.5 monitor 收集每 episode gamma
  M_i=max_t gamma_i,t；tau=pooled higher-quantile(M,.95)     # 式(11),(12)

rate calibration:
  在独立新种子、八条件运行冻结 tau 的 candidate
  每条件先算 episode mean(eta)，再跨八条件等权，作为固定 eta

dev/evaluation:
  在共享 world 下运行 global candidate、matched fixed、anchor
  episode 内计算主/辅指标并存完整逐 episode 记录
  对配对 episode differences 做 bootstrap；按预设 macro 规则汇总
~~~

若运行长度增长索引越界、窗口为空或 normalization 异常，报告错误并中止该次 run；不静默修剪后验。

## 文献定位

- Ryan Prescott Adams and David MacKay. “Bayesian Online Changepoint Detection.” arXiv:0710.3742, 2007. https://arxiv.org/abs/0710.3742。给出单序列 run-length posterior 框架；本实验保留递推但在每个 run-length branch 内携带多 cell Beta 统计量。
- Zhou Fan and Lester W. Mackey. “Empirical Bayesian Analysis of Simultaneous Changepoints in Multiple Data Sequences.” The Annals of Applied Statistics, 11(4):2200–2221, 2017. https://doi.org/10.1214/17-AOAS1075。多条序列的同时变化点建模背景；本文不是复现其 empirical Bayes 模型。
- Petter Arnesen, Tracy Holsclaw, and Padhraic Smyth. “Bayesian Detection of Changepoints in Finite-State Markov Chains for Multiple Sequences.” Technometrics, 58(2):205–213, 2016. https://doi.org/10.1080/00401706.2015.1044118。多序列共享结构变化检测背景；本实验仍用简化 Bernoulli likelihood，并未实现文章的 Markov-chain likelihood。
- J. Kuhn, Michel Mandjes, and Thomas Taimre. “Practical Aspects of False Alarm Control for Change Point Detection: Beyond Average Run Length.” Methodology and Computing in Applied Probability, 20, 2018. https://doi.org/10.1007/s11009-018-9636-1。提醒变化检测应明确定义误报；此处采用 episode 内至少一次报警的有限时域 FWER 目标。

## 结果解释边界与下一轮

- 若 global gamma 在切换后升高、episode 检测概率增加且 matched-fixed 下任务效用不降，再用新种子确认；检测变点不等于通过率提高。
- 若稳定误报高于目标，说明阈值不迁移；下一轮单独研究分层 calibration 或序贯误报控制。
- 若阈值受控但切换条件无 gamma 变化，说明现有动作条件化二元反馈不提供足够辨别信息。下一轮应先比较联合模型预测与观测的残差/似然比，或改观测假设；不能把隐藏目标喂给在线算法。
- 如果平均 eta 几乎为 0.5，必须如实报告动态信号对行为的影响微弱。
- Evaluation 被用来决定下一个设计后即属于开发证据；最终确认要用新种子。
- 该简化仿真只能说明在给定环境与历史 proxy 假设下的算法表现，不能据此声称真实 LLM、人类或情感机制已被证明。
