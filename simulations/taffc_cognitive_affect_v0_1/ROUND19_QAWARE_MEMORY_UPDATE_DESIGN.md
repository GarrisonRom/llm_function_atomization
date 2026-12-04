# Round 19：用后验动作正确概率更新反馈记忆

## 研究问题

Round 18 已经把 HMM 参数来源从仿真真值改成稳定校准序列上的 MAP-EM 估计。估计 HMM 与同世界 oracle HMM 的总通过率宏差为 −0.000003，95% CI [−0.000024,+0.000016]；参数估计不是当前可观察到的瓶颈。结构 HMM 对 abrupt mapping shift 的 episode-max AUC 为 1.00，切换后 episode 检测率约 95.7%–96.3%。然而，clean / historical-proxy shift 的总通过率差为 −0.328 pp，切换后早、晚窗口都负。

Round 19 只改控制器写入记忆的目标。原式把反馈 \(b=1\) 当作“正确”、\(b=0\) 当作“错误”。新式使用结构 HMM 根据 cue、所选 action 和反馈算出的动作正确后验概率。HMM 参数、mapping likelihood、累计证据和 gate 形式不变。要回答：clean-proxy 的负收益是否来自把随机未通过反馈误当作确定的动作错误？

这里的 \(z_t\) 是合成环境中的潜在任务目标；实验不表示模型有真实情绪。

## 可见量、参数与张量

episode \(i=1,\ldots,E\)，时间步 \(t=0,\ldots,T-1\)（默认 \(T=120\)）。每一步 detector/controller 能观察 cue \(s_{it}\in\{0,1,2,3\}\)、自己选的 action \(a_{it}\in\{0,1,2,3\}\)、二元反馈 \(b_{it}\in\{0,1\}\)，以及之前的可观察历史 \(\mathcal H_{i,t-1}\)。HMM belief 张量 \(W^1_{it}\in[0,1]^{4\times4}\)，轴为 mapping offset \(k\) 与目标 \(z\)，总和为 1。

两支使用 Round 18 完成后冻结的四组 stable-only MAP-EM 参数 \((\hat\rho,\hat\nu,\hat q_0,\ldots,\hat q_3)\)。运行器读取只含这些估计值的参数快照，不读取 Round 18 JSON 中的 validation-only 仿真真值。两支都不读当前 episode 的隐藏目标 \(z_{it}\) 或 drift 标签。

## HMM 过滤后验

用 Round 17/18 固定的 switching-map alternative。更新前 belief 经目标转移矩阵 \(T_{\hat\nu}\) 和 offset hazard 矩阵 \(P_H\) 得到预测状态：

\[
\bar W_{it}(k,z)=\sum_{k',z'}W^1_{i,t-1}(k',z')P_H(k\mid k')T_{\hat\nu}(z',z),\quad H=.01.
\tag{1}
\]

cue likelihood 为：

\[
O_{\hat\rho}(s\mid z,k)=
\begin{cases}
\hat\rho,&s=(z+k)\bmod4,\\
(1-\hat\rho)/3,&\text{otherwise}.
\end{cases}
\tag{2}
\]

action-conditioned feedback likelihood 为：

\[
F_{\hat q}(b\mid a,z)=
\begin{cases}
\hat q_z^b(1-\hat q_z)^{1-b},&a=z,\\
\mathbf1[b=0],&a\ne z.
\end{cases}
\tag{3}
\]

观察到 \(s_{it},a_{it},b_{it}\) 后的 filtered posterior：

\[
W^1_{it}(k,z)=
\frac{\bar W_{it}(k,z)O_{\hat\rho}(s_{it}\mid z,k)
F_{\hat q}(b_{it}\mid a_{it},z)}
{\sum_{\tilde k,\tilde z}
\bar W_{it}(\tilde k,\tilde z)O_{\hat\rho}(s_{it}\mid\tilde z,\tilde k)
F_{\hat q}(b_{it}\mid a_{it},\tilde z)}.
\tag{4}
\]

这与 HMM log-Bayes-factor 所用的 alternative filter 是同一个更新；不另外引入第二套 latent-state 模型。

选中动作正确的后验概率为：

\[
r_{it}=P(z_{it}=a_{it}\mid s_{i,0:t},a_{i,0:t},b_{i,0:t})
=\sum_{k=0}^3W^1_{it}(k,a_{it}).
\tag{5}
\]

等价地，令反馈前 \(\pi_{it}=P(z_{it}=a_{it}\mid s_{i,0:t},a_{i,0:t},b_{i,0:t-1})\)，则

\[
r_{it}=
\begin{cases}
1,&b_{it}=1,\\[2mm]
\dfrac{\pi_{it}(1-\hat q_{a_{it}})}
{\pi_{it}(1-\hat q_{a_{it}})+(1-\pi_{it})},&b_{it}=0.
\end{cases}
\tag{6}
\]

式 (6) 说明失败反馈不是“动作必然错误”：若正确动作也可能以概率 \(1-\hat q_a\) 未通过，后验会保留它仍正确的概率。

## 只改变 memory target

Round 18 原始目标和 memory 更新：

\[
u^{raw}_{it}=2b_{it}-1,\qquad
m_{i,t+1}[s_{it},a_{it}]
=(1-\eta_{it})m_{it}[s_{it},a_{it}]+\eta_{it}u^{raw}_{it}.
\tag{7}
\]

Round 19 候选目标和 memory 更新：

\[
u^{post}_{it}=2r_{it}-1,\qquad
m_{i,t+1}[s_{it},a_{it}]
=(1-\eta_{it})m_{it}[s_{it},a_{it}]+\eta_{it}u^{post}_{it}.
\tag{8}
\]

对没有选中的 cue-action cell，记忆保持不变。两个 target 都在 \([-1,1]\) 内，避免未经论证的 \(b/\hat q\) 放大产生大于 1 的极端 memory target。

固定不变的检测与门控为：

\[
\ell_{it}=\log L^1_{it}-\log L^0_{it},\quad
B_{it}=B_{i,t-1}+\ell_{it},\quad S_{it}=\max(0,B_{it}),
\tag{9}
\]
\[
\eta_{it}=\operatorname{clip}\{.5+.45\max(S_{it}-\tau,0),.02,.95\}.
\tag{10}
\]

因此两支只改变式 (7)/(8) 的目标值。两支在独立 stable forecast/threshold calibration 中都使用自己的更新目标，并以同 seed 世界分别校准 forecast Platt、5% episode-FWER 阈值和 mean-rate matched-fixed；这是为了让相同的“更新规则”贯穿校准与测试。HMM MAP-EM 参数本身两支完全共用。

## 对应伪代码

~~~
输入：冻结的 Round-18 参数估计；新 stage seeds 的外部 world；
      每步仅用 cue s、controller action a、binary feedback b
分支：RAW 或 POST；两支使用相同候选 action 随机数和 world 随机数
输出：episode 任务结果、alarm、log-BF、eta、后验正确率与 memory 轨迹

每个 episode 初始化 W1[k,z]=1[k=0]/4、memory=0、B=0
for t=0,...,T-1:
  根据旧 memory 和共同随机数选 action a
  环境产生 cue s、feedback b；controller 不读取隐藏目标 z
  用式(1)-(3)求 cue/action 前的联合 HMM state prior 与 emission
  用式(4)按全体 k,z 归一化更新 W1
  r ← 对 k 轴求和 W1[k,z=a]                              # (5)
  ell ← log L1 - log L0；B ← B+ell；S ← max(0,B)       # (9)
  eta ← clip(.5+.45*max(S-tau,0),.02,.95)               # (10)
  若分支 RAW：u ← 2b-1                                   # (7)
  若分支 POST：u ← 2r-1                                  # (8)
  仅将当前 memory[s,a] 更新为 (1-eta)*memory[s,a]+eta*u
  保存 s,a,b,r,u,ell,B,S,eta 和任务指标
end

每支独立稳定校准自己的 forecast/threshold/matched-fixed
先校验两支各 stage world-seed 字典相同，再做 episode 配对差和分层汇总
~~~

零或非有限 HMM emission normalizer、belief 非有限、\(r\notin[0,1]\)、索引越界时立即报错。概率求和轴始终是隐状态的 \(k,z\) 轴；统计置信区间以 episode 而非时间步为重采样单位。

## 实验比较、规模和种子

| 阶段 | 每条件 episodes | 基础 seed | 用途 |
|---|---:|---:|---|
| forecast calibration | 512 | 2026113001 | 每支独立拟合 Platt forecast |
| threshold calibration | 512 | 2026113002 | 每支 stable episode FWER 5% |
| rate calibration | 512 | 2026113003 | 每支 matched-fixed 更新率 |
| dev | 2,048 | 2026113004 | 诊断 |
| evaluation | 4,096 | 2026113005 | 独立确认 |

冒烟运行给全部 seeds 加相同非零 offset；正式运行使用 offset 0。每支 evaluation 都跑 8 个条件（4 base worlds × ideal/proxy feedback modes）。运行器要求 raw/post 两支在每个 stage 的 world-seed 字典完全一致，不同就停止。

主要比较按 posterior target 减 raw-feedback target 配对，报告全程通过率、动作正确率、\([60,70)\)、\([70,90)\)、\([90,120)\) 窗口、预测 Brier、any-alarm、post-alarm delay 与 mean eta。还报告每个条件，不只报八条件宏平均。宏统计先在每个固定 base world 内联合重采样两个 feedback mode，再对四个 base world 等权；episode 为唯一统计单位。

## 失败类型与后续规则

- 如果 posterior target 改善 clean-proxy shift，且没有损害 stable 与其余三种 shift：支持“pass/fail 与 action-correctness 混淆”是本仿真控制误差来源之一。
- 如果 posterior target 改善 clean-proxy 但伤害 ideal 或其他 proxy：反馈质量分层带来 trade-off，需研究按 q/profile 置信度收缩 \(r\) 向默认目标，而不是宣称普遍改善。
- 如果两支几乎相同：Round 18 的负差并非这一个 target 造成；检查 action 重访分布、阈值后 eta 饱和和每类 cue-action coverage，再只提出一个后续干预。
- 如果 q-aware 出现不稳定或早期误导：逐步检查 \(r\) 校准、首次检测延迟及 \(W^1\) 的映射后验；不能加大 gate 去掩盖 posterior 错误。

任何只在最终宏平均获益、却让 clean-proxy 负效应或某个稳定误报明显恶化的候选，都必须作为条件异质结果报告。

## 方法定位

- Rabiner (1989), “A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition,” *Proceedings of the IEEE*, 77(2), 257–286. DOI [10.1109/5.18626](https://doi.org/10.1109/5.18626)：forward-backward filtering 是后验状态估计的经典基线；Round 19 的 \(r\) 是把 filtered belief 聚合到“当前选择是否正确”的任务事件。
- Smallwood & Sondik (1973), “The Optimal Control of Partially Observable Markov Processes over a Finite Horizon,” *Operations Research*, 21(5), 1071–1088. DOI [10.1287/opre.21.5.1071](https://doi.org/10.1287/opre.21.5.1071)：belief state 作为部分可观测控制的充分状态背景；本轮不求解完整 POMDP 最优控制。
- Baum et al. (1970) 与 Cappé (2011) 支撑 HMM 状态/参数估计路线；估计参数在 Round 18 冻结，本轮不重新调参。

本轮是仿真内对反馈 target 的算法消融，不是已证明的普遍强化学习方法，也不是心理学上的认知/情感验证。

