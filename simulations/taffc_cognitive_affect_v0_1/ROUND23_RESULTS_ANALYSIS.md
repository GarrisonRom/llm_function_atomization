# Round 23 结果：q32 小样本重复与动作暴露

## 本轮回答的问题

Round 22 发现，q 校准误差会随样本量总体下降，但策略收益不随 q MAE 单调变化。Round 23 固定 Round 18 的 \(\hat\rho,\hat\nu\)，只对 `stationary_noisy__historical_sft_proxy` 的 q 用 10 组不同 hash seed 的 32-episode 子集重估；其他 profile 的 q 使用完整 512-episode 拟合。每个 q32 分支都同时把该向量用于 HMM feedback likelihood 和 expected-pass memory target，因此本轮只能衡量两条通道合在一起的结果，不能区分各自作用。

程序与完整输出： [设计](ROUND23_NOISY_Q_SPLIT_REPLICATION_DESIGN.md)、[runner](round23_noisy_q_split_replication.py)、`run_20261129_round23_noisy_q_split_replication/`。正式运行状态为 complete；每支 evaluation 有 4,096 条 episode，8 个情景，episode 配对 bootstrap 1,000 次。统计 episode 是条件于当前 q 拟合的 Monte Carlo 单位；10 组 q 子集来自同一个 512-episode 校准池，是外层校准切分重复，不能与 episode bootstrap 混成一个置信区间。

## q 参数结果

完整 512-episode noisy-proxy q 为 \((0.492464,0.984998,0.972068,0.995041)\)。10 个 q32 估计的逐维平均为 \((0.486692,0.981194,0.966191,0.991204)\)，跨切分标准差为 \((0.025235,0.005979,0.012012,0.005563)\)。四个分量平均绝对偏离 full-q 为 0.01003。四个 profile × 四个 action 的验证真值只在拟合完成后用于诊断；q32 noisy-proxy profile 的逐切分 MAE 均值为 0.01051，切分间 SD 为 0.00519。q0 的切分方差最大。

## 主要结果：噪声条件下的目标映射切换

主要诊断情景是 `mid_episode_shift_noisy__historical_sft_proxy`。下表每行给出完整 q32 向量、相对 full-q expected-pass 分支的全程通过率配对差，以及条件于该 q fit 的 episode-bootstrap 95% CI。通过率差以百分点（pp）表示。

| q32 split | \((q_0,q_1,q_2,q_3)\) | 通过率差（pp） | 95% CI（pp） |
|---:|---|---:|---:|
| 1 | (0.5137, 0.9843, 0.9483, 0.9925) | +0.288 | [+0.195, +0.382] |
| 2 | (0.4658, 0.9873, 0.9713, 0.9920) | +0.104 | [+0.034, +0.174] |
| 3 | (0.5090, 0.9853, 0.9849, 0.9940) | +0.169 | [+0.086, +0.250] |
| 4 | (0.4782, 0.9756, 0.9513, 0.9956) | +0.127 | [+0.041, +0.219] |
| 5 | (0.5039, 0.9842, 0.9675, 0.9942) | +0.164 | [+0.094, +0.236] |
| 6 | (0.4789, 0.9889, 0.9697, 0.9968) | +0.082 | [+0.014, +0.160] |
| 7 | (0.5000, 0.9712, 0.9731, 0.9894) | +0.154 | [+0.067, +0.239] |
| 8 | (0.4461, 0.9801, 0.9715, 0.9807) | +0.154 | [+0.063, +0.255] |
| 9 | (0.4555, 0.9737, 0.9734, 0.9821) | +0.202 | [+0.111, +0.307] |
| 10 | (0.5158, 0.9813, 0.9508, 0.9947) | +0.282 | [+0.196, +0.373] |

该情景的 split 均值为 **+0.173 pp**，split 间 SD **0.068 pp**，范围 **+0.082 至 +0.288 pp**；10 个条件 episode-bootstrap CI 的下限都大于 0。八情景等权宏通过率差均值为 **+0.028 pp**，split 间范围 **+0.009 至 +0.052 pp**。因此改善集中在一个特定噪声/切换情景，不能据此说 q32 对所有情景普遍更好。

作为对照，`stationary_noisy__historical_sft_proxy` 的均值差是 **+0.054 pp**，范围 **−0.013 至 +0.134 pp**；10 个条件 CI 中只有 3 个下限大于 0，其余跨零。`mid_episode_mapping_shift__historical_sft_proxy` 使用的是 `stationary_clean` profile 的 q，而本轮只改变 `stationary_noisy` profile；这 10 个 q32 分支在该条件理论上与 full-q 完全相同，实测差值在约 \(10^{-5}\) 以内，属于管线负对照，不是 q32 效果证据。

## 失败类型与数学解释

1. **估计不确定性：** 32 条 episode 对 q0 的估计仍有明显切分波动。q 向量在本轮是 MAP 点估计；EM 的标准 E/M 更新得到的是参数点估计，不会自动把 \(p(q\mid D)\) 的不确定性传播到在线决策。
2. **通道混合：** q 同时进入 HMM feedback likelihood \(P(b_t\mid z_t,a_t;q)\)，也进入 utility target \(q_{a_t}P(z_t=a_t\mid h_t;q)\)。因此一次 q 改动同时改变状态信念、检测证据、报警门控和记忆目标；Round 23 的联合干预无法指认是哪条路径造成了 pass 差。
3. **闭环与动作暴露：** noisy shift 情景的动作类别占比分布总变差均值为 **0.00471**（范围 0.00111–0.00808），full-q 的 action-0 占比为 0.2640；宏观动作暴露变化很小。它没有揭示稳定的单一“动作分布变化 → 通过率”解释，但统计量只看总体 action share，未概括每个 cue-action memory cell 的更新顺序和门控轨迹。
4. **条件异质：** noisy shift 下十个 split 同向改善，稳定 noisy 条件的方向却不稳定。结果更符合“策略收益由切换/噪声条件与 q 估计共同决定”的解释，仍不能区分模型似然、效用权重或二者交互。

`q0` 相对 full-q 的有符号变化与 noisy-shift pass 差的样本相关为约 0.53，`q2` 的约为 −0.52；只有 10 个 split，且多个 q 分量、暴露量和结局同时相关。这是探索性相关，不能称为中介、因果或数学机制证据。

## 文献依据与下一步

q 的 MAP-EM 属于 Dempster, Laird, & Rubin (1977) 的潜变量期望最大化框架（[DOI](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)）。HMM belief 更新和部分可观测控制基于 Smallwood & Sondik (1973)（[DOI](https://doi.org/10.1287/opre.21.5.1071)）与 Kaelbling, Littman, & Cassandra (1998)（[DOI](https://doi.org/10.1016/S0004-3702(98)00023-X)）；参数不确定性影响策略的背景见 Ghavamzadeh et al. (2015)（[DOI](https://doi.org/10.1561/2200000049)）。这些工作支撑标准估计和 belief-state 决策的数学框架，不表示当前模拟器已实现完整 Bayes-adaptive POMDP。

### Round 24 的机制区分实验

下一轮只回答一个尚未识别的问题：q32 的变化主要经由**解释 feedback 的 HMM likelihood**，还是经由**expected-pass utility target**影响结果？使用 2×2 因子对照，每个 q32 split 同时跑四格：full-likelihood/full-utility、q32-likelihood/full-utility、full-likelihood/q32-utility、q32-likelihood/q32-utility。10 个 q32 split 都保留，不将其先平均成一个人为参数向量。所有格使用共同模拟世界；环境真实参数、\(\hat\rho,\hat\nu\)、状态转移、policy、门控和训练/评测预算不变。若 likelihood 主效应占优，下一轮检查 belief/检测校准；若 utility 主效应占优，检查可靠度目标与点估计不确定性；若交互项占优，进一步定位 feedback—belief—memory—action 的反馈链。

因子实验的效应定义、输入张量、完整伪代码、种子和结果见 [Round 24 设计](ROUND24_Q_PATHWAY_FACTORIAL_DESIGN.md)、[Round 24 runner](round24_q_pathway_factorial.py) 与运行目录 `run_20261129_round24_q_pathway_factorial/`。解释只根据运行结果更新，不预设哪一条路径“应当”有效。
