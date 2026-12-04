# 本地认知—情感仿真：文献模型、数学定义和对照（2026-11-27）

本文档记录本轮**实际运行**的文献基线和本地适配；效价、唤醒及情绪是模型中的数值变量。四功能概率来自旧任务 proxy，不能作为情感状态的测量值。

先说结果：在目前设定的八类合成环境里，我们的候选机制没有稳定地优于强对照；在旧 proxy 的四个情景，经过独立 pilot 选温度的 Kuremoto 适配版均高于我们的固定参数候选。与平均探索率相匹配的固定策略相比，候选也没有显示清晰优势。**这是当前方程在这套合成环境中的结果，不是对整个研究方向的判决。**

## 1. 为什么需要两类对照

不同论文的“输出”不同，不能把数字直接并排充当同一个成绩：

| 文献 | 原研究输入与输出 | 本次运行 | 可以回答的问题 |
|---|---|---|---|
| [Zhang, Broekens & Jokinen (2023)](https://arxiv.org/abs/2309.06367)，[作者代码](https://github.com/Eurus-J-Zhang/Appraisal_RL) | 情景 MDP → Q-learning → 四维 appraisal → 七类情绪分布 | 本地运行原作者七个 MDP 和 SVM 推断，种子由本地包装器固定；另在功能选择环境做只读出适配 | 论文程序能怎样由任务状态计算情绪；只读出的状态是否改变动作 |
| [Kuremoto 等 (2013)](https://doi.org/10.3390/robotics2030149) | 机器人追逐中，按空间情境计算唤醒、愉悦，组合为动作动机再 softmax 选动作 | 保留动机和 softmax 的数学形式；用任务反馈替代机器人距离信号 | 在这个新环境内，动作相关的状态是否有助于选择；**这是适配，不是论文实验重现** |
| [Auer, Cesa-Bianchi & Fischer (2002), UCB1](https://doi.org/10.1023/A:1013689704352) | 多臂老虎机里，用平均收益与不确定度上界选择动作 | 每个观测提示各维护一套 UCB1 | 不使用情感变量、但能有策略地探索时的对照 |
| [Marsella & Gratch (2009), EMA](https://doi.org/10.1016/j.cogsys.2008.03.005) | 对事件、目标和应对能力持续评价 | 仅文献调研，未运行 | 情境随时间重评价的设计依据 |
| [Barthet 等 (2022), Affect-Driven RL](https://doi.org/10.1109/ACII55700.2022.9953887) | 在赛车游戏中使用示范唤醒度、Go-Blend 奖励和状态选择 | 仅文献调研，未运行 | 情感信号参与状态选择，但需要对应游戏和唤醒数据 |
| [FAtiMA Toolkit](https://doi.org/10.1145/3510822) | 社会情感代理工具包 | 仅文献调研，未运行 | 更丰富的社会状态、信念和决策系统 |

代码版本固定到作者仓库 commit `a6700855281be20e7e4f2bcbc23eb0b098f2e59b`。查阅时该仓库未标明许可证：运行时只在临时目录取得和执行原始公开文件；本项目保留输入来源、哈希、派生结果和日志，不复制作者源代码及人类逐条数据。具体条款仍需以作者仓库为准。

## 2. 我们当前的候选：认知如何影响情感，再反过来影响动作

详细环境见 [README](README.md)。下面复述最关键的更新。每条 episode 有自己的状态，`s` 是观测到的任务提示，`a` 是功能选择，`r` 是模拟反馈；它们不是自然语言或 LLM 激活。

Q-learning 的一步更新量：

\[
\delta_t=0.15\left[r_t+0.9\max_a Q_t(s_{t+1},a)-Q_t(s_t,a_t)\right],\quad
Q_{t+1}(s_t,a_t)=Q_t(s_t,a_t)+\delta_t. \tag{1}
\]

终止步省略下一状态价值。候选把 \(\delta_t\) 及转移信息变成四个 appraisal，其中用到的两个为：

\[
A_{gc,t}=\frac{\operatorname{clip}(\delta_t,-1,1)+1}{2},\quad
A_{gr,t}=\min(1,|\delta_t|/0.2),\quad
A_{s,t}=1-\frac{N_t(s_t,a_t,s_{t+1})+1}{\sum_jN_t(s_t,a_t,j)+4}. \tag{2}
\]

这里 \(N_t\) 是**更新前**转移次数，+1 和 +4 是平滑。初始 \(v_0=u_0=0\)，更新效价和唤醒：

\[
v_{t+1}=0.8v_t+0.2(2A_{gc,t}-1),\quad
u_{t+1}=0.8u_t+0.2\operatorname{clip}(A_{s,t}A_{gr,t},0,1). \tag{3}
\]

下一步使用该状态控制随机探索概率：

\[
\epsilon_t=\operatorname{clip}\left(0.12+0.8\max(0,-v_t)+0.2u_t,0.02,0.65\right). \tag{4}
\]

这些系数是**待检验的候选假设**；旧 proxy 没有提供估计它们的数据。式 (2) 中的尺度和突发性与 Zhang 作者代码不完全相同。我们这里不是在训练真实 LLM，也没有测量模型神经激活。

### 对应步骤

```text
对每条独立 episode，将 Q、转移计数、v、u 初始化为 0
对 t=0,...,119:
    用当前 v、u 算探索概率 epsilon                         # (4)
    按 epsilon-greedy 和事先生成的随机数选择功能
    接收模拟反馈 r；根据终止状态计算 delta 并更新 Q         # (1)
    用更新前转移计数和 delta 算 appraisal                 # (2)
    用当前 appraisal 更新 v、u，供下一步使用                # (3)
    更新转移计数；记录动作、反馈与状态
```

## 3. Kuremoto 文献适配基线：动作相关的状态影响决策

### 3.1 论文原本怎么做

原论文把唤醒 \(A(e)\) 与愉悦 \(P(e)\) 相乘得到情感值，再与动作价值结合：

\[
E(e)=A(e)P(e),\quad M(s,a)=\lambda Q(s,a)+(1-\lambda)E(e_a),\quad
\pi(a\mid s)=\frac{\exp(M(s,a)/T)}{\sum_b\exp(M(s,b)/T)}. \tag{5}
\]

论文中，愉悦与机器人到目标的距离、其他机器人的状态有关，唤醒与场景持续性有关；原文还设定网格、多个机器人、视野限制与温度计划。我们的功能路由环境没有这些空间观测，因此不能直接代入原来的空间公式。

### 3.2 本地如何适配

我们保留式 (5) 的**乘积和动机混合形式**，将具体状态改为每条 episode、每对观测和动作的一张表。设 \(P_t(s,a),A_t(s,a)\in\mathbb R^{4\times4}\)，初值均为 0；\(b_t\in\{0,1\}\) 为式 (9) 的模拟通过结果：

\[
P_{t+1}(s_t,a_t)=0.8P_t(s_t,a_t)+0.2(2b_t-1),\quad
A_{t+1}(s_t,a_t)=0.8A_t(s_t,a_t)+0.2\min(1,|\delta_t|/0.2). \tag{6}
\]

其他 15 对状态不变。下一次遇到状态 \(s\) 时，四个动作各有自己的 \(P_t(s,a)A_t(s,a)\)，代入式 (5)，取 \(\lambda=0.5\)。计算 softmax 之前先减去当前四个分数的最大值以避免溢出。这里 \(T\) 是算法参数，无量纲；并不把机器人参数当成经过验证的文本任务参数。

**公平的去除状态对照**为 \(M_0(s,a)=0.5Q(s,a)\)，其他模型、奖励、温度网格、数据和 pilot 预算相同。状态取值带有特定状态—动作的历史反馈，所以改善也可能来自多出来的动作记忆；不能把收益直接归因于人类意义的情绪。

### 3.3 独立 pilot 的温度选择

每个情景、每种策略各用独立的 512 条 pilot episode，计算：

\[
T^*=\arg\max_{T\in\{0.05,0.1,0.2,0.4,0.8\}}
\frac1{512}\sum_{i=1}^{512}\frac1{120}\sum_{t=0}^{119}b_{i,t}(T). \tag{7}
\]

若并列，取网格中较小的温度。然后固定 \(T^*\)，在另一批 2,048 条 episode 上运行；pilot 不用于计算表格中的最终通过率。两种 softmax 策略分别选择温度，但使用相同网格和 pilot 随机环境。我们的候选系数本轮**固定未调优**，因此两侧调参预算不一致，当前是探索比较而非方法定型后的最终排名。很多情景的最优值落在网格下边界 `0.05`，更低温度是否更好尚未测试。

```text
对每种情景，先用 seed+20000 生成 512 条 pilot 轨迹
for policy in [Q-only, Kuremoto 适配]:
    for T in [0.05, 0.1, 0.2, 0.4, 0.8]:
        每条轨迹初始化 Q、P、A 为零
        对每个时刻 t：
            由 Q-only 或 Q、P、A 计算 4 个动作动机           # (5)
            按 softmax 分布和共同随机数选动作               # (5)
            按目标、动作及 q 采样 b，计算 r、delta           # (9),(1)
            更新 Q；若有情感项，再更新本状态动作的 P、A      # (1),(6)
        计算 pilot 通过率；记录该 T 的结果                   # (7)
    在 pilot 结果中选通过率最高的 T，并列取较小 T           # (7)
用另一批 2048 条轨迹，在固定 T* 下重新执行上述动作与更新
对每条轨迹先求 120 步通过比例，再对轨迹等权平均             # (10)
```

## 4. UCB1 适配：不加情感状态，也能主动探索

对每个观测 \(s\)，分别计数此前选择 \(a\) 的次数 \(n_t(s,a)\) 和通过次数 \(k_t(s,a)\)。若存在未选过的动作，在未选动作中用给定随机数均匀选择；否则，令 \(n_t(s)=\sum_a n_t(s,a)\)，选择：

\[
a_t=\arg\max_a\left[\frac{k_t(s_t,a)}{n_t(s_t,a)}+
\sqrt{\frac{2\log n_t(s_t)}{n_t(s_t,a)}}\right]. \tag{8}
\]

数值相等时，对误差不超过 \(10^{-12}\) 的最大值用共同随机数均匀抽取。选完后只对所选格子更新 \(n\leftarrow n+1,k\leftarrow k+b_t\)。这是按离散观测分开的 UCB1 适配，并非使用文本特征的完整 contextual bandit。

```text
初始化每条 episode 的 n[4,4]、k[4,4] 为 0
for t=0,...,119:
    若当前观测 s 的某动作 n[s,a]=0：从未尝试动作均匀选
    否则按式 (8) 求 4 个分数；从并列最高者均匀选             # (8)
    得到模拟通过 b；n[s,a] 加 1，k[s,a] 加 b               # (9)
    记录动作和结果
```

## 5. 仿真共同合同和统计

隐藏功能目标 \(z_t\) 与带噪提示 \(s_t\) 事先生成，所有方法在同一 episode 使用相同的目标、提示、探索、动作和结果随机数；方法各自拥有独立 Q 与内部状态。每条轨迹 120 步，切换情景在第 60 步改变提示和目标的对应关系。低噪声提示正确概率 0.82，高噪声 0.58；完整生成规则见 [README](README.md)。

从旧项目 SFT 汇总中读取四项通过数和样本数，得到 \(q=(0.4995,0.9877,0.9717,0.9957)\)；另一套敏感性场景用 \(q=(1,1,1,1)\)。对共用 \(U_t\sim U[0,1)\)：

\[
b_t=\mathbf 1[a_t=z_t]\mathbf 1[U_t<q_{z_t}],\qquad
r_t=\begin{cases}1,&b_t=1\\-0.25,&b_t=0.\end{cases} \tag{9}
\]

**重点：**原项目的总通过率并未识别“选对功能后的条件通过率”，式 (9) 是新加的模拟假设；旧数据质量和来源/评分合同差异也限制它。式 (9) 的通过不是实际文本正确率。

对情景内每种方法，定义模拟通过率和候选对基线的配对差：

\[
Y_i=\frac1{120}\sum_{t=0}^{119}b_{i,t},\quad
\bar Y=\frac1{2048}\sum_{i=1}^{2048}Y_i,\quad
\widehat\Delta=\frac1{2048}\sum_i(Y_i^{candidate}-Y_i^{baseline}). \tag{10}
\]

以 episode 而非步为统计单位，配对 bootstrap 1,000 次，取差值分位数 2.5% 和 97.5%。同一条 episode 的时间点不是独立样本。这些区间只表示**固定仿真假设下**随机轨迹的波动，不包括真实数据误差、pilot 选参不确定性及模型设定误差。

### 5.1 按旧 proxy 情景，独立 pilot 选温度后的结果

单位：模拟通过率 %。每行 2,048 条测试 episode。温度分别在 512 条独立 pilot 上从相同网格选择；这四行两种 softmax 都选到 0.05。

| 情景 | 我们的固定候选 | Q-only softmax（调温度） | Kuremoto 适配（调温度） | 每提示 UCB1 |
|---|---:|---:|---:|---:|
| 稳定、低噪声 | 54.88 | 60.73 | 63.12 | 54.11 |
| 稳定、高噪声 | 37.30 | 40.64 | 42.46 | 42.01 |
| 中途切换、低噪声 | 46.34 | 50.18 | 54.65 | 53.48 |
| 中途切换、高噪声 | 32.40 | 34.73 | 37.86 | 41.70 |

数据来自 [metrics.csv](run_20261127_temperature/metrics.csv)，筛选 `scenario` 以 `historical_sft_proxy` 结尾、`metric=proxy_pass_rate`；选择依据来自 [pilot_grid.csv](run_20261127_temperature/pilot_grid.csv)。

候选减 Kuremoto 适配的配对差分别为 **-8.24、-5.16、-8.32、-5.45 个百分点**；95% 配对区间依次为 `[-8.56,-7.96]`、`[-5.44,-4.87]`、`[-8.69,-7.93]`、`[-5.75,-5.18]`。完整数据和其他指标见 [effects.csv](run_20261127_temperature/effects.csv)。

比较原始固定温度 0.4 会得到相反印象：候选高于 Kuremoto 适配；因此不能用某一个未考察的温度作方法结论。各组 `ideal_correct` 的结果也在同一 CSV 中：候选分别为 `62.71% / 42.10% / 51.59% / 35.72%`，Kuremoto 适配为 `72.65% / 48.63% / 61.96% / 41.82%`。

候选和其平均探索率匹配基线的旧 proxy 通过率差分别为 `+0.029、-0.017、+0.055、-0.007` 个百分点；四个区间均覆盖零。完整对照与恢复时间见 [paired_effects.csv](run_20261127_literature/paired_effects.csv)。

## 6. Zhang 原始模型：从决策信号到情绪预测

原作者代码将 TD 更新量用于目标相关性和促进性；\(\widehat p(s'|s,a)\) 取观察转移频率：

\[
S=\begin{cases}1-\widehat p(s'|s,a),&\text{该对已有转移记录}\\0,&\text{没有记录},\end{cases}\quad
R=\min(1,|\delta|),\quad C=\frac{\operatorname{clip}(\delta,-1,1)+1}{2}. \tag{11}
\]

\(\delta\) 是代码中带学习率的 Q 更新量，原作者 \(\alpha=0.3,\gamma=0.9,\epsilon=0.3\)。原代码 power 使用其选定状态下 \(\bar Q, Q_{min},Q_{max}\)：

\[
P=\begin{cases}
|(Q_{max}-\bar Q)/Q_{max}|,&|Q_{min}|<Q_{max}\\
|(Q_{min}-\bar Q)/Q_{min}|,&\text{否则}.
\end{cases} \tag{12}
\]

原脚本在各故事运行条件下计算式 (11)–(12)；具体选定状态、转移计数的时点和特殊终点处理以固定版本 `agent.py` 与各 MDP 源码为准。[完整运行日志](run_20261127_zhang_full_idcluster/execution_log.json)和源码哈希可核对。功能环境中的 `zhang_readout_adapt` 改为该环境内的下一观测状态，并在零分母时令 \(P=0\)；由于只记录 appraisal 而不改 Q 决策，它与同参数 Q 的动作逐步相同。这是实验定义导致的等价，不是关于情绪普遍无用的发现。

原作者用 2,800 条基于 appraisal 规则生成的四维数据训练线性 SVM，并将七个故事的四维向量作为输入。对每一对情绪类别 \(c,d\)，线性 SVM 的二分类形式是：

\[
\min_{w,b}\frac12\|w\|_2^2 + C_{svm}\sum_{j:y_j\in\{c,d\}}
\max(0,1-y_j(w^\top x_j+b)). \tag{13}
\]

其中 \(x_j=(S,R,C,P)\in\mathbb R^4\)、\(y_j\in\{-1,1\}\)。实际按原脚本调用 `sklearn.svm.SVC(kernel="linear", probability=True)`：LIBSVM 内部做一对一分类和概率标定。论文已有的合成训练数据和 SVM 参数选择方式不等于把七个人类故事当作独立分类训练集。作者为匹配人类数据选择了不同 \(C_{svm}\) 分布，所以**这些人类数据不能视为独立最终测试**。

### 本地原样程序运行流程

```text
从固定 commit 的公开源码包读原作者 7 个故事 MDP、agent、训练数据、SVM 脚本
在临时目录建立 data/model_result.csv 表头
for story in [Boredom, Fear, Happiness, Joy, Pride, Sadness, Shame]:
    固定 random 与 NumPy 种子为 20261127 + 故事下标
    执行作者未改动的故事脚本：各自训练 20000 episode
    按原 agent 实现计算 appraisal 并追加一行                   # (11),(12)
固定 NumPy 种子 20261127
执行作者未改动的 SVM 推断脚本：不同 C 分布训练线性 SVM        # (13)
汇总各 C 抽样对 7 故事 × 7 情绪的预测概率
按 (ID, Group) 将人类评分归组，计算每故事 7 情绪的均值
计算每个故事的概率距离，再在 7 个故事上等权平均              # (15)
按人类参与者 ID 重采样计算区间；同一 ID 的不同组和故事整体抽取
```

运行使用独立包装器设置随机种子及调用当前 Python，作者的 MDP、agent 和 SVM 源文件本身没有改写。作者原总控脚本调用 `python3`，本地包装器逐个调用相同的七个文件以适配 Windows。结果会受随机种子和 Python/库版本影响，不能保证数值与作者预生成文件完全相同。

### 6.1 如何临时给候选模型接上共同输出

当前候选只定义 \(v,u\)，没有七类情绪头。为了做有限的共同输入输出探索，我们对作者故事的单步 appraisal、从零状态算候选的状态方向，按共同 \(\rho=0.2\) 缩放：

\[
\phi(S,R,C,P)=\left(\frac{v_1}{0.2},\frac{u_1}{0.2}\right)=
\left(2C-1, S\min(1,R/0.2)\right)\in\mathbb R^2. \tag{14}
\]

训练数据也做同样映射，再用相同类型的 SVM、相同 C 抽样及同样人类目标比较。原作者用完整四维输入，候选投影保留两维；这检验的是**信息被这种单步压缩后还能否拟合人类分布**，不是完整 TAFFC 动态模型的最终情绪能力。

令每故事的人类平均分布为 \(h_j\in\mathbb R^7\)，预测分布 \(p_j\in\mathbb R^7\)：

\[
TV_j=\tfrac12\sum_{k=1}^7|p_{jk}-h_{jk}|,\quad
TV_{macro}=\tfrac17\sum_{j=1}^7TV_j. \tag{15}
\]

TV 越低表示预测的七类分布越接近该样本中的人类平均；它不是情绪识别准确率。人类 `free` 为 42 个 `(ID,Group)` 组、41 个不同 ID；`limit` 为 30 个组、30 个不同 ID；每组均包含七故事。对每种模型的差值按 ID 整组重采样 2,000 次，保留该 ID 的全部组和故事；七个故事是固定情景，不当作 2,000×7 个独立人。

```text
对每个训练和故事 appraisal x：按式 (14) 算候选二维表示          # (14)
for 原作者抽取的每个 C：
    用二维合成训练样本拟合线性 SVM；对 7 个故事输出 7 类概率   # (13),(14)
对 C 抽样得到的预测取平均；与人类平均分布按式 (15) 比较        # (15)
```

### 6.2 原作者程序和候选单步投影的结果

作者七个 MDP 各训练 20,000 个 episode，重新生成四维 appraisal；然后运行作者的原始 SVM 推断。候选单步投影使用**同一份本轮生成的 appraisal**，按式 (14) 压缩成二维，并重新训练相同类别的 SVM。下表中 TV 距离越小，表示七类情绪的平均预测分布越接近相应人类样本的平均分布。

| 人类评分条件 | 评分组 / ID 数 | 作者 MDP + SVM，宏平均 TV | 候选单步投影 + SVM，宏平均 TV | 候选减作者 | 配对 bootstrap 95% 区间 |
|---|---:|---:|---:|---:|---:|
| free：分别给各情绪评分后标准化 | 42 / 41 | 0.2261 | 0.2526 | +0.0265 | +0.0104 至 +0.0349 |
| limit：从情绪选项中选择 | 30 / 30 | 0.1750 | 0.2795 | +0.1046 | +0.0785 至 +0.1322 |

分子、分母和宏平均见式 (15)，读取 [metrics.csv](run_20261127_zhang_full_idcluster/metrics.csv)。七故事 × 七情绪的完整预测分布和人类平均见 [per_story_emotion.csv](run_20261127_zhang_full_idcluster/per_story_emotion.csv)；七个模型输入向量见 [reproduced_appraisal.csv](run_20261127_zhang_full_idcluster/reproduced_appraisal.csv)。由于原作者已使用这批人类数据确定 SVM 参数分布，区间描述现有参与者的抽样波动，**不是对独立人群的最终泛化检验**。

这轮的结论是：在固定作者情景、单步从零开始、只保留二维状态并使用本轮 SVM 设置的比较中，候选投影与该样本的人类情绪分布距离更大；究竟是压缩、SVM 设置还是其他因素造成差异，尚未分离。不能将它扩大解释成“完整动态 TAFFC 模型的情绪预测能力较差”，因为完整的候选序列、专门训练的情绪头与独立情绪测试集都还没有建立。作者故事原文见 [论文附录 A](https://ar5iv.labs.arxiv.org/html/2309.06367#A1)。

随机重跑所得 appraisal 并非全部与作者提供的预生成文件完全相同：本轮 Shame 的 power 约为 `0.3155`，原文件约为 `0.4354`；逐项差异见 [appraisal_minus_published.csv](run_20261127_zhang_full_idcluster/appraisal_minus_published.csv)。所以“作者预生成输入”的 SVM 结果和“本轮重跑 MDP 输入”的结果应分开看。

## 7. 重现命令与输出

在项目根目录先创建本地虚拟环境并安装依赖；`--system-site-packages` 复用本机 NumPy、SciPy、pandas，仅将 scikit-learn 安装进仿真目录，**不是完全隔离的锁定环境**：

```powershell
python -m venv --system-site-packages simulations/taffc_cognitive_affect_v0_1/.venv
simulations/taffc_cognitive_affect_v0_1/.venv/Scripts/python.exe -m pip install scikit-learn
simulations/taffc_cognitive_affect_v0_1/.venv/Scripts/python.exe simulations/taffc_cognitive_affect_v0_1/compare_literature.py --episodes 2048 --horizon 120 --seed 20261127
simulations/taffc_cognitive_affect_v0_1/.venv/Scripts/python.exe simulations/taffc_cognitive_affect_v0_1/temperature_sensitivity.py --episodes 2048 --pilot 512 --seed 20261127
simulations/taffc_cognitive_affect_v0_1/.venv/Scripts/python.exe simulations/taffc_cognitive_affect_v0_1/reproduce_zhang_endtoend.py --seed 20261127 --bootstrap 2000
```

默认输出目录若非空，脚本会拒绝覆盖；复跑请使用 `--out` 指定新目录。`compare_literature.py` 和 `temperature_sensitivity.py` 不联网；原作者复现脚本只下载固定版本公开论文源码和数据到临时目录，不上传项目数据。

- [共同环境输出](run_20261127_literature/)：各策略指标、配对比较、每情景每策略的一条完整 120 步轨迹和配置。
- [独立 pilot 温度输出](run_20261127_temperature/)：每个温度的 pilot 结果、选择后的评估结果、配对差和参数。
- [作者预生成 appraisal 的 SVM 运行](run_20261127_zhang_inference/)：原作者推断脚本与二维候选映射输出。作者脚本未重新运行其 MDP，不能叫端到端复现；该早期结果按 `(ID,Group)` 重采样，未处理一个 ID 跨组重复，因此以本节按 ID 聚类重采样的结果为准。
- [作者七个 MDP 加 SVM 的复现](run_20261127_zhang_full_idcluster/)：从七个作者情景脚本重新得到 appraisal，运行原 SVM，按 ID 重采样，并记录参数、源码哈希及日志。先前 [按组重采样版本](run_20261127_zhang_full/)保留以追溯，不作为最终区间。

## 8. 下一步该观察什么

1. 考察候选系数的同预算独立 pilot 调参，并比较保持平均探索率相近的不同状态反馈，判断候选机制是否真的有额外作用。
2. 将 Kuremoto 适配中的动作记忆、Q 值、乘积项分别去除或打乱，考察收益来自哪里；原论文机器人信号不可在路由环境中凭空视作可观测。
3. 对环境转移、噪声、旧 proxy 等进行范围敏感性分析；当前四个旧 proxy 的条件解释是额外假设。
4. 如果目标是评估语言模型内部的认知—情感机制，还需要模型内部测量、可核验任务以及与目标机制对应的数据。
