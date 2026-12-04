# Round 21：三种反馈记忆目标的同世界复核

## 为什么做这一轮

Round 20 在新世界 seeds 上比较 posterior-correctness 与 posterior-expected-pass，发现后者相对前者提高宏通过率 +0.255 pp，noisy-proxy mapping-shift 提高 +1.007 pp；ideal profiles 接近不变。Round 20 没有在同一 evaluation worlds 里包含最初的 raw binary-feedback baseline，因此不能判断新目标相对原始机制是否也稳定获益。本轮只补这个基线缺口：在新的同一批 world seeds 上同步比较三种目标。

这是一轮复核，不新增第四种机制、不调 q、不改 detector 或门控，不根据本轮 evaluation 调参数。数学仿真里的状态是机制变量，不表示 AI 存在真实情绪。

## 三种处理及共有更新

对第 (i) 条 episode、第 (t) 步，控制器观察 cue (s_{it}\in\{0,1,2,3\})、选择动作 (a_{it}\in\{0,1,2,3\})，收到二元反馈 (b_{it}\in\{0,1\})。HMM belief (W^1_{it}(k,z)) 已用相同的 cue、动作和本步反馈更新，形状为 `[E,4,4]`，对 mapping offset (k) 和 latent target (z) 求和为 1。

动作正确后验概率及冻结的 action-profile 可靠度：

\[
r_{it}=\sum_{k=0}^{3}W^1_{it}(k,a_{it}),\qquad
\hat q_{a_{it}}\in(0,1].
\tag{1}
\]

三种分支只改变写进当前 cue-action cell 的目标：

\[
u^R_{it}=2b_{it}-1,\tag{2}
\]
\[
u^C_{it}=2r_{it}-1,\tag{3}
\]
\[
u^P_{it}=2\hat q_{a_{it}}r_{it}-1.\tag{4}
\]

对任一分支 (j\in\{R,C,P\})：

\[
m_{i,t+1}[s_{it},a_{it}]
=(1-\eta_{it})m_{it}[s_{it},a_{it}]+\eta_{it}u^j_{it};
\quad
m_{i,t+1}[s,a]=m_{it}[s,a]\text{ for }(s,a)\ne(s_{it},a_{it}).
\tag{5}
\]

其中 (m\in[-1,1]^{4\times4})，(\eta=\operatorname{clip}(\eta_0+\kappa\max(S_t-\tau,0),0.02,0.95)) 采用 Round 19/20 原式；HMM 转移/发射概率和 (S_t) 的计算也完全冻结。四个 HMM profile 参数、含 (q_a) 的稳定期估计都来自 Round 18 独立校准，不读取 evaluation 隐藏目标或 drift 标签。

环境中的单步通过期望为 (P(z_t=a_t\mid\text{动作前信息})q_{a_t})。式 (3) 单独对齐 correctness；式 (4) 将 posterior probability 乘 profile-specific reward reliability，作为仿真 pass utility 的后验读出。式 (4) 用的是本步反馈过滤后的 (r_t)，所以它描述“在更新后的 belief 下重复当前动作的期望通过率”，不是本步已观察 (b_t) 的条件概率。

## 完整复现伪代码

```text
输入：冻结的 Round-18 参数；三种分支 R/C/P；每阶段 episode 数和 seeds
输出：逐步 trace、episode 指标、三组配对差和 bootstrap CI

for 每个分支 j in {R,C,P}:
    在 j 独立的 stable forecast-calibration stage 拟合相同形式的 Platt 校准器
    在 j 独立的 stable threshold-calibration stage 求 pooled 5% episode-FWER 阈值
    在 j 独立的 rate-calibration stage 求 mean-rate matched-fixed 更新率
    # 校准算法和样本数一致；这里只允许拟合数值随分支轨迹改变

for 每个 evaluation world seed、每个 episode i:
    对三个分支加载相同目标、cue、结果随机数、动作采样随机数
    for t = 0,...,119:
        每个分支按各自旧记忆选动作 a[i,t]
        环境仅用隐藏 z 和预生成外部结果随机数产生 b[i,t]
        每个分支用完全相同的 Round-18 HMM 转移、cue likelihood、
            action/feedback likelihood 更新 W[i,:,:]
        r[i] = sum_k W[i,k,a[i]]                                      # (1)
        按分支取 u[i] = 2*b[i]-1、2*r[i]-1 或 2*q_hat[a[i]]*r[i]-1 # (2)-(4)
        eta[i] = clip(eta0 + gain*max(S[i]-tau,0), .02,.95)            # (5)
        仅更新 m[i,s[i],a[i]] = (1-eta[i])*old + eta[i]*u[i]          # (5)
        保存 action、b、accuracy、r、q_hat[a]、u、eta、S、old/new memory
    计算每条 episode 的 all_pass、all_accuracy、窗口 pass、Brier、alarm

校验三分支 world-seed 与 episode ID 完全一致、belief 非负且和为 1、
    q 索引范围合法、u 属于 [-1,1]；任一检查失败即终止
分别计算 P-R、P-C、C-R 的 episode 配对差
按 scene 对 episode 有放回抽样 1000 次；按预定规则构造宏区间
```

HMM belief 每步归一化项非有限或不大于 0 时立即报错。belief 中出现非有限值、概率越界、seed/world 不一致、空情景或 episode ID 重复均停止分析；不得跳过后继续汇总。统计单位始终是 episode，120 个时间步不能当成 120 个独立观测。

## 文献基线与理论边界

这三种更新是三种不同的反馈统计量：观察到的 reward (b_t)、过滤后 latent correctness (r_t)、以及过滤后 expected task utility (\hat q_a r_t)。belief state 上计算期望效用是标准 POMDP / Bayesian decision 思路，不主张新理论。核心方法背景：

- Smallwood & Sondik (1973), “The Optimal Control of Partially Observable Markov Processes over a Finite Horizon,” *Operations Research*, 21(5), 1071–1088. DOI [10.1287/opre.21.5.1071](https://doi.org/10.1287/opre.21.5.1071)。
- Kaelbling, Littman, & Cassandra (1998), “Planning and Acting in Partially Observable Stochastic Domains,” *Artificial Intelligence*, 101(1–2), 99–134. DOI [10.1016/S0004-3702(98)00023-X](https://doi.org/10.1016/S0004-3702(98)00023-X)。
- Ghavamzadeh et al. (2015), “Bayesian Reinforcement Learning: A Survey,” *Foundations and Trends in Machine Learning*, 8(5–6), 359–483. DOI [10.1561/2200000049](https://doi.org/10.1561/2200000049)。
- Sutton & Barto (2018), *Reinforcement Learning: An Introduction*, 2nd ed. 为 raw reward / TD 更新提供通用基线背景。

完整 POMDP 还会对长期 future value 规划；本项目只把单步 target 写入 cue-action memory，再由软最大策略闭环运行。因此文献用于定位“belief 后验乘任务收益”这个数学来源，不能把本实现称作最优 POMDP 或完整 Bayesian RL。

## 实验合同

- 8 个固定情景：四类基础 world × ideal/historical-proxy outcome。
- 每臂 forecast、threshold、rate calibration 各 512 episodes；dev 2,048；evaluation 4,096；1,000 次 bootstrap。
- 三臂在每个 stage 使用相同 seed 规则，evaluation 同一 world 中共享 z、cue 及外部随机数；动作策略可不同，因此后续 feedback 自然形成各自闭环轨迹。
- Stage seeds：forecast 2026-12-02-01、threshold 2026-12-02-02、rate 2026-12-02-03、dev 2026-12-02-04、evaluation 2026-12-02-05；冒烟运行另加共同非零 offset 且不纳入正式结果。
- 主对比 (P-R)：posterior expected-pass 是否优于 original raw feedback；机制对比 (P-C)；复核 (C-R)。三组均报告 8 个情景和 equal-weight macro、配对 95% percentile bootstrap CI。
- 主要 outcome 为全程通过率；次要 outcome 为动作准确率、切换前/后窗口通过率、通过预测 Brier、stable any-alarm、shift detection、mean eta 和 matched-fixed 对照。成功标准不以单宏平均判定：noisy-proxy shift 的 (P-R) 需要为正且区间不跨 0，同时不能掩盖其他 profile 的实质退化。

## 分析后分流

- 若 (P-R>0)、(P-C>0)，ideal profiles 近零且 proxy profiles 按 (q) 异质方向变化：支持“正确率/任务效用错位”在这个合成环境中的机制解释；进入新 (q) 校准误差压力测试，而非继续堆 target 公式。
- 若 (P-C>0) 但 (P-R\le0)：新目标修复了 R19 的局部失败，却没有优于原始 feedback；接下来分解 reward 噪声方差、后验误差和 memory saturation。
- 若 (P-R\approx0)：Round 20 的改善可能被 seed 变化或 calibration 浮动解释；停止把候选当改善，先查看 action exposure、q 估计和各分支 threshold/gate 轨迹。
- 若通过率上升但只有某些 proxy profile、并牺牲其他 proxy profile：报告效用权衡；检查 (q_a) 排序是否真实来自输入 proxy，而非评分制度的类别尺度偏差。

所有结论仅适用于本仿真定义与旧 proxy 率转化出的 profile，不能当作实际 LLM、人类用户或 TAFFC 应用收益。
