# Round 23：noisy-proxy q 校准切分与动作暴露诊断

## 问题来源

Round 22 显示 noisy-proxy profile 的 q 估计误差随 calibration episodes 增加而降低，但 expected-pass 的控制收益在三次子样本间波动。Round 22 的 n=8/32/128 都使用 120-step episode，且所有四个 profile 的 q 同时从子样本估计；这使 action 轨迹、两个 noisy-proxy 条件及其它 profile 变化混在一起。

Round 23 聚焦 **stationary_noisy__historical_sft_proxy** 这一 q profile：构造 10 个独立的 32-episode q-only MAP-EM 子样本；其他三个 profile 固定使用 Round-18 完整 512-episode q。比较每个 noisy-q 子样本分支与四 profile 全量 q expected-pass baseline，evaluation world seeds 共享。增加 action-category 和 cue-action visitation diagnostics，以检验参数 q 偏差是否通过行为选择和对不同 cell 的重复更新传导到 pass。

## 变量与处理

- calibration 序列为 Round-18 noisy-proxy stable profile 中 (512\times120) 个完整 episode；单 episode (i) 含观测 (s_{it}\in\{0,1,2,3\})、动作 (a_{it}\in\{0,1,2,3\})、二元反馈 (b_{it}\in\{0,1\})。
- 对 (r=1,\ldots,10)，按 SHA256(seed || profile_id || episode_id) 的固定升序取前 32 个 episode，形成 10 个独立、非嵌套 q calibration 子集。10 个 seed 预先列为 2026120411–2026120420。
- 使用 Round-18 noisy q profile 对应的冻结 (\hat\rho,\hat\nu)，只重新估计四维 q。另一三个 profile 使用 Round-18 512-episode full-q。所有分支同用 posterior expected-pass target；只有 noisy-proxy q vector 来源改变。
- 相同 q-only MAP-EM、Beta(2,2)、q 初值 0.75、最大 200 次迭代、(10^{-6}) 最大坐标收敛阈值。
- 1 个 full-q baseline + 10 个 q32 分支；每臂原正式 calibration/dev/evaluation episodes 与 1,000 bootstrap，evaluation 世界 seeds 全部相同。

## q 估计

对 noisy-proxy profile 使用 Round-22 设计公式 (1)–(5)：forward–backward 从 可见 cue/action/feedback 求 smoothed goal posterior (\gamma_{it}(z))，按

\[
N_a=\sum_{i,t}\mathbf1[a_{it}=a]\gamma_{it}(a),\quad
S_a=\sum_{i,t}\mathbf1[a_{it}=a]\gamma_{it}(a)b_{it},\quad
\hat q_a\leftarrow\mathrm{clip}\big((S_a+1)/(N_a+2),10^{-5},1-10^{-5}\big)
\tag{1}
\]

进行 q-only MAP-EM；ρ、ν 不变。每个拟合都保存迭代轨迹、(N_a,S_a) 及 post-fit validation-only 绝对误差。q 真值不得输入滤波器、动作策略或 q update。

## 运行中的机制日志

令 (C_{s,a}) 表示一个 evaluation scenario 中对 cue (s)、动作 (a) 的总访问次数，(K_a) 表示正确动作次数，(P_a) 表示模拟通过次数。记录：

\[
C_{s,a}=\sum_{i,t}\mathbf1[s_{it}=s,a_{it}=a],\quad
K_a=\sum_{i,t}\mathbf1[a_{it}=a,z_{it}=a],\quad
P_a=\sum_{i,t}\mathbf1[a_{it}=a,b_{it}=1].
\tag{2}
\]

另记录 action-specific 的平均正确率 (K_a/\max(C_a,1))、通过率 (P_a/\max(C_a,1))、选中动作 q 参数、mean posterior correctness、mean predicted expected pass、mean eta。对空 action exposure 分母记 NA，不写成 0；(z) 只用于事后 diagnostic count，不能进入控制器。

cue-action table 总和须与 (E\times120) 相等；四 action count 和、correct count 和、pass count 和分别须等于全局动作/正确/通过步数，校验失败即停止。

## 逐步伪代码

```text
输入：Round-18 全量 q map；noisy-proxy [512,120] calibration 序列；10 个 split seed
输出：一个 full-q baseline 和 10 个 noisy-q32 expected-pass 分支及中间暴露日志

对 full-q baseline:
  每个 profile 都读 Round-18 q；运行原有 forecast/threshold/rate calibration、dev、evaluation
  每个 evaluation scenario 汇总 action counts / correctness / pass / cue-action counts # (2)

对 r=1,...,10:
  按 SHA256(seed_r || noisy_profile || episode_id) 对 512 个 calibration episode 升序排序
  取前 32 条完整 120-step episode
  固定该 profile 的 Round-18 rho_hat, nu_hat
  依式 (1) 运行 q-only MAP-EM；保存逐轮 q,N,S 和收敛状态
  令 noisy profile q 用 q_hat_r；另外三个 profile 继续用 Round-18 full q
  运行相同 expected-pass 策略与独立 calibration/dev/evaluation stages
  evaluation world seed 与 full baseline 必须一致
  按式 (2) 汇总 action、feedback 和 cue-action visitation diagnostics

对每个 r 与 full baseline 做同世界 episode 配对差；报告每个 r 的估计和 CI
再把 split r 作为外层重复单位报告均值、标准差、范围，不把 10 个 split
  的 episode bootstrap CI 混成一个区间
```

## 判读和后续决策

- 若 q0 偏差与 (C_{s,a})/action share 变化、再与 pass 差保持重复方向关系，说明有可追踪的估计→动作暴露→结果传导线索；不能只凭相关日志称作中介因果。
- 若 q MAE / signed q0 error 变化而 action exposure 和 pass 仍无稳定规律，推翻“单一 q0 偏差足以解释 R22”的简单说法；下轮检查 cue-action memory 的复访和 alarm 后 gate 饱和。
- 若 10 个 split 里效应方向显著异质，即使平均正，也报告校准 split 敏感性，不能宣称小样本 q 校准已可靠。
- R23 不重新估 ρ/ν、不改 q prior、不改目标公式、不挑 best split，也不使用 evaluation 真值调参。

## 文献定位

q-only MAP-EM 的期望充分统计量和迭代按 Dempster, Laird, & Rubin (1977) 的 EM 框架；belief-state decision 仍定位于 Smallwood & Sondik (1973)、Kaelbling et al. (1998) 与 Ghavamzadeh et al. (2015)。R23 的新增内容是针对本模拟器闭环路径的受控敏感性和 action-exposure 诊断，不宣称新 EM、POMDP 或普适 RL 算法。
