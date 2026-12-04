# Round 18：从稳定校准序列估计结构 HMM 参数

## 研究问题

Round 17 exact-parameter 诊断中，稳定与切换的 episode-max 分数在四组对照上 AUC 均为 1.00，切换 episode 均越过检测阈值。但检测器使用了仿真器准确的 cue reliability \(\rho\)、目标转移率 \(\nu\) 和反馈可靠度 \(q_z\)。这证明当前轨迹在正确模型下含有映射变化信息，尚未证明这些参数可以在实际系统中获得。

Round 18 只改变参数来源：主要检测器用独立稳定校准序列估计 \((\rho,\nu,q_0,\ldots,q_3)\)；同 seed exact-parameter HMM 保留为诊断上界；Round 16 多幅度和固定 \(d=.40\) CUSUM 为外部方法参照。要回答：稳定期无标签的 cue、action、feedback 是否足以估计 HMM 参数，并在独立切换 episode 中保留检出力？

本研究是数学仿真，不表示模型有真实情感。

## 统计单位、输入与分层

- 独立单位是 episode \(n=1,\ldots,N\)，时间 \(t=0,\ldots,T-1\)，默认 \(T=120\)。episode 内时间步不是独立样本。
- 隐藏目标 \(z_{nt}\in\{0,1,2,3\}\) 仅用于环境生成反馈和计算任务指标，不输入 EM。
- EM 仅输入 cue \(s\)、动作 \(a\)、反馈 \(b\)，各张量形状为 \([N,T]\)。
- 按稳定校准流元数据分为 clean/noisy × ideal/proxy 四个设备/反馈 profile，各自拟合一组参数。漂移标签不作为拟合特征，也不用于检测器路由。
- 参数拟合、forecast calibration、阈值校准、更新率校准、dev、evaluation 使用不同 stage seeds。参数拟合轨迹与拟合 Platt forecast 的样本不重用。
- 仿真真值只在估计完成后用于参数误差核验，不传入 EM 或 estimated detector。

结果的适用边界是：测试流具有与某一稳定校准 profile 匹配的传感/反馈来源。若不能匹配 profile，需要另做跨 profile 迁移实验。

## HMM 参数化与似然

稳定校准假定初始映射 \(k=0\)，目标状态满足

\[
T_\nu(z',z)=(1-\nu)\mathbf1[z=z']+\nu/4,\qquad P(z_0=z)=1/4.
\tag{1}
\]

cue 与反馈发射为

\[
O_\rho(s\mid z)=
\begin{cases}\rho,&s=z,\\(1-\rho)/3,&s\ne z,\end{cases}
\tag{2}
\]

\[
F_q(b\mid a,z)=
\begin{cases}
q_z^b(1-q_z)^{1-b},&a=z,\\
\mathbf1[b=0],&a\ne z.
\end{cases}
\tag{3}
\]

给定观测动作路径，单步发射 \(E_{nt}(z)=O_\rho(s_{nt}\mid z)F_q(b_{nt}\mid a_{nt},z)\)，episode 条件似然为

\[
\mathcal L_n(\theta)=
\sum_{z_{n,0:T-1}}\frac14
\prod_{t=1}^{T-1}T_\nu(z_{n,t-1},z_{nt})
\prod_{t=0}^{T-1}E_{nt}(z_{nt}),\quad
\theta=(\rho,\nu,q).
\tag{4}
\]

四个参数 profile 分别最大化总 episode log-likelihood 加独立 Beta(2,2) 先验：

\[
J(\theta)=\sum_n\log\mathcal L_n(\theta)
+\log\rho+\log(1-\rho)+\log\nu+\log(1-\nu)
+\sum_{z=0}^3[\log q_z+\log(1-q_z)].
\tag{5}
\]

先验用于稳定有限样本下的概率估计；隐状态求和用 scaled forward-backward 完成，不枚举 \(4^T\) 条路径。

## MAP-EM 的充分统计量与更新

E 步计算完整 episode 条件下的单状态与相邻状态后验：

\[
\gamma_{ntz}=P(z_{nt}=z\mid s_n,a_n,b_n;\theta),\qquad
\xi_{ntzz'}=P(z_{n,t-1}=z,z_{nt}=z'\mid s_n,a_n,b_n;\theta).
\tag{6}
\]

cue 匹配后验计数、正确动作反馈暴露和成功数为

\[
C_s=\sum_{n,t,z}\gamma_{ntz}\mathbf1[s_{nt}=z],\quad N_s=NT,
\tag{7}
\]
\[
N_z=\sum_{n,t}\gamma_{ntz}\mathbf1[a_{nt}=z],\quad
S_z=\sum_{n,t}\gamma_{ntz}\mathbf1[a_{nt}=z]b_{nt}.
\tag{8}
\]

令 \(D=\sum_{n,t,z}\xi_{ntzz}\) 为同状态转移期望数，\(O=\sum_{n,t,z\ne z'}\xi_{ntzz'}\) 为异状态转移期望数。因为 \(\nu\) 是“重新均匀抽取目标”的概率，同状态观测也可能来自重抽后碰巧相同：

\[
P(\mathrm{redraw}\mid z_t=z_{t-1})=
\frac{\nu/4}{1-3\nu/4}=\frac{\nu}{4-3\nu}.
\tag{9}
\]

因此期望重抽数 \(R=O+D\nu_{old}/(4-3\nu_{old})\)，转移总数 \(N_{tr}=N(T-1)\)。Beta(2,2) 先验下的 MAP 更新为

\[
\rho_{new}=\frac{C_s+1}{N_s+2},\quad
q_{z,new}=\frac{S_z+1}{N_z+2},\quad
\nu_{new}=\frac{R+1}{N_{tr}+2}.
\tag{10}
\]

若 \(N_z\) 较小，\(q_z\) 估计会受先验影响，必须报告每类有效暴露数，不能把先验支撑说成数据证据。

固定四个起点为 \((\rho_0,\nu_0,q_0)\in\{(.62,.05,.60),(.82,.10,.80),(.55,.18,.55),(.92,.03,.92)\}\)，起点的四个 \(q_z\) 均等于 \(q_0\)。每个起点最多迭代 100 次；最大参数变化低于 \(10^{-6}\)，或 log-posterior 变化绝对值低于 \(10^{-7}\) 时停止。选最终 log-posterior 最大者；并列时选编号最小者。

## 对应伪代码

~~~
输入：每个稳定 profile 的 S,A,B，形状均为 [N,T]
输出：rho、nu、q[4]、起点比较、逐轮拟合轨迹、各 q 类暴露数

for 每个 profile:
  for 四个固定起点:
    初始化 rho,nu,q
    for 最多 100 轮:
      用式(1)-(3)构造转移和发射概率
      scaled forward-backward 得到 log likelihood、gamma、xi      # 式(4),(6)
      对 episode、时间、潜在状态后验求和得到 Cs,Ns,Nz,Sz,D,O # 式(7),(8)
      R ← O + D*nu/(4-3*nu)                                      # 式(9)
      rho_new ← (Cs+1)/(Ns+2)
      q_new[z] ← (Sz+1)/(Nz+2)，对每个 z 独立计算
      nu_new ← (R+1)/(N*(T-1)+2)                                 # 式(10)
      计算新 log likelihood + Beta(2,2) log prior               # 式(5)
      保存参数、目标值、步长；若任一停止条件满足则结束此起点
      否则更新参数并继续
  选目标值最大起点；并列取 start_id 最小者
  拟合完成后才读取仿真真值并记录估计误差，不回写估计结果
~~~

归一化常数非有限或非正、输入数组形状不一致、状态索引越界、反馈非二元值、空 profile、序列长度小于 2，均报错停止。所有统计量先在潜在状态上取后验期望，再对时间和 episode 求和。

## 检测器、对照与随机化

估计的 \((\hat\rho,\hat\nu,\hat q)\) 代入 Round 17 的 static-map null 与 hazard-switching mapping alternative；mapping hazard \(H=.01\) 不变。逐步观测似然比为

\[
\ell_t=\log L^1_t-\log L^0_t,\quad
B_t=B_{t-1}+\ell_t,\quad S_t=\max(0,B_t).
\tag{11}
\]

独立稳定阈值集上取 \(M_i=\max_t S_{it}\)，以 pooled higher 95% 分位设置 \(\tau\)。控制律保持冻结：

\[
\eta_t=\operatorname{clip}(.5+.45\max(S_t-\tau,0),.02,.95),\quad
m_{t+1}[s_t,a_t]=(1-\eta_t)m_t[s_t,a_t]+\eta_t(2b_t-1).
\tag{12}
\]

这轮不改报警到记忆更新的映射。

| 分支 | 用途 |
|---|---|
| estimated HMM | 主方法，独立稳定校准 MAP-EM 参数 |
| oracle HMM | 同 seed exact-parameter 诊断上界 |
| multi-delta | Round 16 的 \(D=\{.05,.10,.20,.40\}\) CUSUM |
| fixed .40 | 单一 \(d=.40\) CUSUM 消融 |

正式 episode 数和基础 stage seeds：parameter calibration 每 profile 512 / 2026112991；forecast calibration 512 / 2026112992；threshold calibration 512 / 2026112993；rate calibration 512 / 2026112994；dev 2,048 / 2026112995；evaluation 4,096 / 2026112996。冒烟试验对所有 seed 加统一非零 offset，正式 run offset 为 0。三个基线/候选在每个测试 stage 使用完全相同 world seeds；运行器检查后若不一致就终止。每个检测器独立重拟合阈值和自己的 matched-fixed 更新率。

主要指标为：参数绝对误差/MAE；episode-max 分数区分 stable 与 shift 的 AUC；stable episode-any-alarm 与分层误报；shift episode 未提前报警时的检出率和首次报警延迟；all-pass、action accuracy、切换窗口表现、forecast Brier、mean eta。统计单位为 episode。宏区间在四个固定 base worlds 内配对重采样，并联合重采样两个 feedback modes，再对四个 world 等权平均；时间步不作为独立样本。

## 失败判别与后续循环

- 参数估计误差大且估计 HMM 弱于 oracle：先看有效暴露数、起点差异和 profile 校准量，只改参数估计或校准样本预算。
- 参数误差小但检测弱：检查 plug-in 参数不确定性和似然对参数扰动的敏感性，下一轮可测试参数集成。
- 检测保留但任务效用有分层：检测与控制是不同模块；后续固定检测信号，只改反馈记忆更新函数。
- oracle 同 seed 也不能复现 Round 17：先查随机世界与运行器，不增加新检测器。

Round 17 的 clean historical-proxy shift 条件已有“报警强、任务通过率反而下降”的失败类型。本轮先隔离参数来源这一因素，不预先断言损失一定由更新函数造成。

## 方法文献定位

- Baum, Petrie, Soules & Weiss (1970), “A Maximization Technique Occurring in the Statistical Analysis of Probabilistic Functions of Markov Chains,” *The Annals of Mathematical Statistics*, 41(1), 164–171. DOI [10.1214/aoms/1177697196](https://doi.org/10.1214/aoms/1177697196)：HMM 隐状态最大似然与 EM 递推经典来源；本轮按 redraw 参数重新推导充分统计量，不声称照搬原文应用。
- Rabiner (1989), “A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition,” *Proceedings of the IEEE*, 77(2), 257–286. DOI [10.1109/5.18626](https://doi.org/10.1109/5.18626)：forward-backward 与 HMM 参数学习教程基线。
- Cappé (2011), “Online EM Algorithm for Hidden Markov Models,” *Journal of Computational and Graphical Statistics*, 20(3), 728–749. DOI [10.1198/jcgs.2011.09109](https://doi.org/10.1198/jcgs.2011.09109)：在线 HMM 参数估计相邻路线；本轮使用稳定 burn-in 的 batch MAP-EM，不称为 online EM。
- Fan & Lu (2020), “An online Bayesian approach to change-point detection for categorical data,” *Knowledge-Based Systems*, 196, 105792. DOI [10.1016/j.knosys.2020.105792](https://doi.org/10.1016/j.knosys.2020.105792)：类别观测变点检测背景。
- Kohlmorgen (1999), “Fast change point detection in switching dynamics using a hidden Markov model of prediction experts,” ICANN '99, 204–209. DOI [10.1049/cp:19991109](https://doi.org/10.1049/cp:19991109)：switching dynamics 与 HMM prediction experts 的相关方法。
- Page (1954), “Continuous Inspection Schemes,” *Biometrika*, 41(1/2), 100–115. DOI [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100)：单一变化备择 CUSUM 对照；多幅度方案见 Round 16。

以上文献支撑估计/检测方法定位，不表示 Round 18 完整复现了这些文献算法，也不代表对真实人类认知或情感做了实证验证。

