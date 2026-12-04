# Round 25：冻结校准参数后的 q 通道局部机制实验

## 目的

Round 24 把 q 放进 HMM feedback likelihood（L）或 expected-pass utility target（U），但每个臂都重新估计了 forecast calibrator、alarm threshold 和 rate calibration。Round 25 冻结 full/full 臂的校准参数，只改变 q 的使用位置，检验 Round 24 的效应是否来自通道本身，还是来自重校准。

## 固定量与干预量

- 固定：Round 24 full/full 的 Platt calibrator、alarm threshold、gate gain、temperature、HMM \(\hat\rho,\hat\nu\)、环境真实参数、所有 evaluation world seeds。
- 干预：同一 10 个 q32 split 的 noisy historical-proxy q，只在 L 通道、U 通道或两者同时替换。
- 四格：\(L_\text{full}U_\text{full}\)、\(L_\text{q32}U_\text{full}\)、\(L_\text{full}U_\text{q32}\)、\(L_\text{q32}U_\text{q32}\)。共 31 个 branch；full/full 只保存一次。

## 数学定义

对每个 evaluation episode \(e\) 和时间步 \(t\)，控制器先用固定的 L q 计算 feedback likelihood 和 posterior：

\[
F_L(b_t\mid a_t,z_t,q^L)=
\begin{cases}
(q^L_{z_t})^{b_t}(1-q^L_{z_t})^{1-b_t},&a_t=z_t,\\
\mathbf1[b_t=0],&a_t\ne z_t.
\end{cases}
\]

固定阈值 \(\tau^F\) 下：

\[
S_t^L=\max(0,S_{t-1}^L+\log L_{1,t}^L-\log L_{0,t}^L),\qquad
\eta_t=\operatorname{clip}(\eta_0+g\max(S_t^L-\tau^F,0),0.02,0.95).
\]

令 \(p_t^L=P(z_t=a_t\mid h_t;q^L)\)。U 通道使用：

\[
y_t^{L,U}=2q^U_{a_t}p_t^L-1,\qquad
M_{t+1}(s_t,a_t)=(1-\eta_t)M_t(s_t,a_t)+\eta_t y_t^{L,U}.
\]

固定校准意味着 \(q^L\) 不会重新改变 \(\tau^F\)、Platt 参数或 \(g\)。因此本轮比较的是同一决策器下的局部 q 通道干预。

令 \(Y_{r,lu,e,s}\) 是 q split \(r\)、四格 \(lu\)、episode \(e\)、情景 \(s\) 的通过率，因子效应仍为：

\[
\Delta_{L,r,s}=\tfrac12[(\bar Y_{r,10,s}-\bar Y_{r,00,s})+
(\bar Y_{r,11,s}-\bar Y_{r,01,s})],
\]
\[
\Delta_{U,r,s}=\tfrac12[(\bar Y_{r,01,s}-\bar Y_{r,00,s})+
(\bar Y_{r,11,s}-\bar Y_{r,10,s})],
\]
\[
\Delta_{LU,r,s}=\bar Y_{r,11,s}-\bar Y_{r,10,s}-\bar Y_{r,01,s}+\bar Y_{r,00,s}.
\]

置信区间按同世界 episode 配对差 bootstrap 1,000 次；10 个 q split 的均值、SD、范围仍单独报告。

## 伪代码

~~~text
读取 Round-24 full/full selected_parameters.json
读取 Round-23 q maps；建立 31 个 L/U 因子 branch
固定 eval world seed = Round-24 full/full metadata.world_seeds.evaluation

对每个 branch:
    设置 q_L、q_U、fixed threshold、fixed calibrator、fixed gate gain、fixed temperature
    对 8 个情景:
        用同一个 evaluation world 生成器得到 E=4096 条 episode
        每条 episode 初始化 HMM posterior、16 格记忆表、CUSUM signal
        对 t=0,...,119:
            用记忆表 softmax 选 action
            用隐藏环境生成 feedback；控制器不读取隐藏目标
            q_L 计算 feedback likelihood、posterior、log-BF 和 eta
            q_U * posterior 计算 utility target
            更新当前 cue-action memory cell
            保存 q_L、q_U、posterior、signal、eta、target、action、feedback
        保存 all_pass、all_accuracy、Brier 和逐 episode trace
    校验 8 个情景的 action/pass 计数

以 full/full 为配对基线：
    对每个 q split 和每个情景计算 L、U、L×U 对比
    episode bootstrap 1000 次
    先输出每个 split，再输出 split 均值/SD/范围
~~~

## 机制判读

- 若 Round 24 的 U 正效应在 Round 25 仍存在，说明主要效应来自 utility target 的直接更新，而不是重校准。
- 若 Round 24 的 L 近零、Round 25 的 L 仍近零，说明 q likelihood 在当前 HMM/gate 下没有稳定收益。
- 若 Round 25 的效应明显变小或消失，Round 24 的差异主要由 threshold/calibrator/rate 的重估传导。
- 若 L×U 在固定校准下增大，说明重校准在 Round 24 抵消了交互；若减小，则交互主要由重校准造成。

