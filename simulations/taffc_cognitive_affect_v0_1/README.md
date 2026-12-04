# TAFFC 认知—情感内部状态仿真环境 v0.1

本目录是本地、独立的合成仿真，研究认知决策与情感状态变量如何相互影响。这个环境没有接入云端、实际语言模型或用户研究。

当前的耦合方程只是**候选假设**，不是已被确认的论文方法；仿真结果只能描述该假设在这里规定的环境中会发生什么。

**2026-11-27 文献基线更新：** 后续已在本地运行 Zhang 等的原作者七个 MDP 和 SVM，以及 Kuremoto 方法在本环境中的明确适配版，并增加独立 pilot 的温度选择和 UCB 对照。具体公式、伪代码、结果与限制请看 [文献模型与对照](LITERATURE_MODELS_20261127.md)。下文保留本目录第一轮仿真的原始定义，不应据此认为后续对照未运行。

**后续调优记录：** 八轮方法、各 baseline 的结果和随机种子集中见 [基线与迭代日志](BASELINES_AND_RESULTS_20261127.md)；具体实验合同、公式、伪代码与诊断方法见 [调优设计](ITERATIVE_TUNING_DESIGN.md)。

**第八轮：** 逐情景重放、单步更新率干预及门槛式记忆率的对照结果见 [第八轮报告](ROUND8_RESULTS_20261127.md)，方法和伪代码见 [第八轮设计](ROUND8_MECHANISM_AND_DESIGN.md)。

**Round 9–18 的仿真迭代：** Round 9–14 分别检验 EWMA/CUSUM、Beta–Bernoulli BOCPD、全局变点、预测似然比 CUSUM 和 Platt 概率校准。Round 15/16 显示，校准器可降低预测 Brier，但成功率下降 CUSUM 的效用仍低于 matched-fixed，ideal mapping-shift detection 近零。Round 17 的结构化 HMM oracle 诊断在四组 stable/shift 配对上 AUC=1.00，切换后报警，但 oracle 参数不能作为部署结果。Round 18 进一步用稳定期 MAP-EM 估计 ρ/ν/q：估计 HMM 与 oracle 的总通过率宏差 −0.000003（95% CI [−0.000024,+0.000016]），AUC 仍为 1.00；相对 matched-fixed 的总通过率 +0.216 pp，但 clean proxy shift 条件为 −0.328 pp。当前失败线索指向报警后的二元反馈记忆目标，不是参数估计；详细数学、配对结果与文献定位见 [Round 18 设计](ROUND18_ESTIMATED_PARAMETER_HMM_DESIGN.md) 和 [Round 18 结果分析](ROUND18_RESULTS_ANALYSIS.md)。代码和逐 episode/逐步输出保留在 `round17_structured_mapping_hmm.py`、`round18_estimated_parameter_hmm.py` 及对应 `run_20261129_round17_structured_mapping_hmm/`、`run_20261129_round18_estimated_parameter_hmm/`。

**Round 19–21：** Round 19 的动作正确后验目标提升了路由准确率，但 noisy-proxy mapping shift 的通过率下降，暴露“选对目标”与“通过任务”之间的目标错位。Round 20 将类别可靠度 (\hat q_a) 乘入正确后验，形成 (\hat q_a r_t) 的后验期望通过目标；相对 correctness baseline，proxy 四个 profile 的通过率均提高，noisy mapping-shift 提高 +1.007 pp [+0.879,+1.138]，ideal profile 变化接近零；全情景宏通过率 +0.255 pp，但动作准确率 −0.065 pp。Round 21 用新 seeds 把 raw-feedback、correctness 和 expected-pass 三臂放在同一批世界中复核：expected-pass 相对 raw-feedback 宏通过率 +0.828 pp [+0.794,+0.864]，相对 correctness +0.277 pp [+0.253,+0.302]；proxy 四个 profile 均为正，ideal 条件接近零或有很小负差。新发现的关键限制是类别可靠度来自不可比的旧 proxy 评分，下一轮转向检查 q 校准数据量与估计误差。三轮公式、逐步伪代码、种子、配对指标及文献定位见 [Round 19 设计](ROUND19_QAWARE_MEMORY_UPDATE_DESIGN.md)、[Round 19 结果](ROUND19_RESULTS_ANALYSIS.md)、[Round 20 设计](ROUND20_POSTERIOR_EXPECTED_PASS_DESIGN.md)、[Round 20 结果](ROUND20_RESULTS_ANALYSIS.md)、[Round 21 设计](ROUND21_THREE_TARGET_REPLICATION_DESIGN.md) 与 [Round 21 结果](ROUND21_RESULTS_ANALYSIS.md)；完整 trace 和配置在 `run_20261130_round19_qaware_memory_update/`、`run_20261129_round20_posterior_expected_pass/`、`run_20261129_round21_three_target_replication/`。

**Round 22：** 只改变 q 校准 episode 数，在每 profile n=8/32/128 上用三组嵌套子样本，并与完整 n=512 估计比较。q MAE 随 episode 增加而下降（平均 0.01258 → 0.00583 → 0.00228 → 0.00113），但通过率收益并不随 MAE 单调变化：noisy-proxy mapping shift 的 n=8/32/128 三次子样本相对 full-q 的 pass 差均值分别 +0.154/+0.104/+0.005 pp，重复间范围很宽。这里每个 episode 含 120 步，q 的后验有效动作类别暴露远大于 episode 数；此外 ρ/ν 固定为 Round 18 全量估计，所以实验只测 q 的校准量。新失败线索是 q 参数误差下降并不直接等于闭环策略收益稳定；q 同时影响 HMM 反馈解释和效用记忆目标，误差经过 belief→memory→action→feedback 反馈循环传播。完整分析见 [Round 22 设计](ROUND22_Q_CALIBRATION_SAMPLE_SIZE_DESIGN.md) 与 [Round 22 结果](ROUND22_RESULTS_ANALYSIS.md)，运行脚本和输出在 `round22_q_calibration_sample_size.py`、`run_20261129_round22_q_calibration_sample_size/`。

**Round 23：** 对 noisy-proxy q32 做 10 个 hash-seeded 32-episode 重复并记录动作暴露。q32 相对 full-q 的通过率在 `mid_episode_shift_noisy__historical_sft_proxy` 平均 +0.173 pp（跨切分 SD 0.068 pp；10 个条件 episode-bootstrap 区间均为正），但全情景宏差只有 +0.028 pp；稳定 noisy 条件方向不稳定。总体动作占比变化很小，而 q 同时进入 HMM feedback likelihood 和 expected-pass target，故这轮没有识别提升来自哪一条路径。详细数值、每个 split 的 q 与 CI、失败类型及文献定位见 [Round 23 结果](ROUND23_RESULTS_ANALYSIS.md)。

**Round 24：** 将 noisy-proxy q32 在 HMM feedback likelihood（L）和 expected-pass utility target（U）中的作用拆成 2×2 因子实验。31 个臂、10 个 q split、共同 world seeds、每臂 evaluation 4,096 episodes 全部完成。主情景的 L 主效应平均 −0.015 pp（split 间方向不稳定），U 主效应平均 +0.065 pp（10/10 split 为正），L×U 交互平均 +0.016 pp；八情景等权宏的对应值为 −0.001、+0.016、+0.003 pp。由于每个臂重跑 forecast/threshold/rate calibration，这些是“通道干预加既有重校准”的系统效应；下一轮冻结校准参数，分离局部通道效应与重校准效应。公式、逐步伪代码、每个 split 的 CI 和失败类型见 [Round 24 设计](ROUND24_Q_PATHWAY_FACTORIAL_DESIGN.md) 与 [Round 24 结果](ROUND24_RESULTS_ANALYSIS.md)，运行脚本为 `round24_q_pathway_factorial.py`，输出在 `run_20261129_round24_q_pathway_factorial/`。

**Round 25：** 冻结 Round 24 full/full 的 forecast calibrator、alarm threshold、gate 和 temperature，只改变 q 在 L/U 两个通道的位置。31 个臂全部完成。主情景的 L 主效应 −0.016 pp（方向不稳定），U 主效应 +0.068 pp（10/10 split 为正），交互 +0.016 pp；八情景等权宏为 −0.002、+0.016、+0.003 pp。与 Round 24 的方向和量级基本一致，说明 U 的小幅收益不是由每臂重校准单独造成；L 在当前 HMM/gate 下没有稳定总体收益。数学解释、固定校准伪代码、逐 split CI 和下一步 q 不确定性边际化方案见 [Round 25 设计](ROUND25_FIXED_CALIBRATION_DESIGN.md) 与 [Round 25 结果](ROUND25_RESULTS_ANALYSIS.md)，运行脚本为 `round25_fixed_calibration.py`，输出在 `run_20261129_round25_fixed_calibration/`。

**Round 26：** 将 Kuremoto-compatible 的局部 (P\times A) 项和 UCB1 的不确定性 bonus 融合到 expected-pass memory 的动作分数中；固定 Round 25 全部校准，只在独立 pilot 选择 \\(\lambda,\beta\\)，再用同一 evaluation world 比较。expected-pass 为 65.8002%，Kuremoto 融合为 65.9189%，UCB 融合为 65.9117%，两项融合为 65.9619%；两个 legacy 适配基线分别为 59.9827% 和 59.6388%。两项融合相对 expected-pass 的全程配对差为 +0.1617 pp，但 K×U 二阶交互为 −0.0684 pp，说明模块存在小幅收益但并非简单相加；UCB 的收益主要出现在切换后早段，K 的预测误差代理在 noisy 情景可能把噪声当成 arousal。完整数学、逐步伪代码、失败分类和文献定位见 [Round 26 设计](ROUND26_FUSION_DESIGN.md) 与 [Round 26 结果](run_20261130_round26_fusion_comparison/ROUND26_RESULTS_ANALYSIS.md)，执行器为 `round26_fusion_comparison.py`。

**TeX 综合报告与 PDF：** [TeX 源文件](TAFFC_SIMULATION_REPORT_20261127.tex) 经 MiKTeX `pdflatex` 编译为 [认知—情感仿真实验报告](TAFFC_SIMULATION_REPORT_20261127.pdf)。报告汇总环境定义、运行的文献 baseline、迭代记录、公式、伪代码、种子及第八轮逐情景结果。编辑 Markdown 后，在本目录运行以下命令重建正式 PDF：

```powershell
.\.venv\Scripts\python.exe .\build_simulation_report_tex.py
powershell -NoProfile -ExecutionPolicy Bypass -File "C:\Users\TilaM\.codex\skills\latex-pdflatex\scripts\compile.ps1" -ProjectDir (Get-Location).Path -MainFile "TAFFC_SIMULATION_REPORT_20261127.tex"
```

正式 PDF 由 `.tex` 编译；`build_simulation_report_pdf.py` 仅生成另名的 ReportLab 预览，避免覆盖 TeX 版本。

## 1. 文献和基线

1. Zhang, Broekens & Jokinen, [Modeling Cognitive-Affective Processes with Appraisal and Reinforcement Learning](https://arxiv.org/abs/2309.06367), 2023：把任务决策的 Q-learning 信号映射成突发性、目标相关性、促进性和能力感，再用分类器映射情绪。原文还比较了情景实验中的人类反应；作者代码：[Appraisal_RL](https://github.com/Eurus-J-Zhang/Appraisal_RL)。
2. Marsella & Gratch, [EMA: A Process Model of Appraisal Dynamics](https://doi.org/10.1016/j.cogsys.2008.03.005), 2009：过程式评价和情绪动态模型。
3. Mascarenhas 等, [FAtiMA Toolkit](https://doi.org/10.1145/3510822), 2022：将情感组件、信念和决策规则组合为社会情感代理。项目代码：[FAtiMA Toolkit](https://github.com/GAIPS/FAtiMA-Toolkit)。
4. Croissant 等, [An Appraisal-Based Chain-of-Emotion Architecture for Affective Language Model Game Agents](https://doi.org/10.1371/journal.pone.0301033), 2024：把情境评价组织到语言模型代理的情绪生成过程中，并报告用户和内容分析实验。
5. Tak 等, [Mechanistic Interpretability of Emotion Inference in Large Language Models](https://aclanthology.org/2025.findings-acl.679/), 2025：研究真实 LLM 内部的情绪推断表示和评价概念干预。本仿真还没有测量神经激活。

本环境中的 appraisal_readout **借鉴**文献 1 的评价维度与 TD 信号；它使用本项目的任务状态、截断和平滑，也没有原文情绪分类器或人类评分，不能称为 Zhang 等完整模型的复现。EMA、FAtiMA 和 Chain-of-Emotion 当前是相关工作，**没有在此环境运行**，不能报告为它们与本方法的实测胜负。

当前可运行的对照：

| 方法 | 决策 | 情感状态 | 目的 |
|---|---|---|---|
| q_fixed | 固定探索率的 Q-learning | 不更新 | 纯认知决策基线 |
| appraisal_readout | 与 q_fixed 相同 | 由 TD 评价更新，但不作用于决策 | 验证只加状态读出是否改变行为 |
| coupled_appraisal | 情感状态调节探索率 | 由 TD 评价更新 | 待研究的双向耦合候选 |
| fixed_budget_matched | 独立 pilot 估得的固定探索率 | 不更新 | 检查差异是否只来自平均探索概率 |
| random / oracle | 随机动作 / 直接使用隐藏目标 | 不更新 | 合成环境上下界诊断 |

所有方法都计算可供审计的 appraisal 中间量，只有 appraisal_readout 和 coupled_appraisal 更新效价/唤醒。oracle 能看到隐藏目标，只作为不可部署的诊断上界。

## 2. 与已有 proxy 实验的关系

从本地 outputs/experiments/scale_four_operations_v0_2/summary_final_test_v0_2.json 读取 summary.{operation}.sft.proxy_success 和 n：

| 功能 | proxy 通过数 / 样本数 | 比例 |
|---|---:|---:|
| Produce | 1037 / 2076 | 0.4995 |
| Judge | 1201 / 1216 | 0.9877 |
| Choose | 2610 / 2686 | 0.9717 |
| Change | 700 / 703 | 0.9957 |

这些是旧实验的**功能任务代理评分**，各功能的任务和评分标准不同，存在数据质量、单训练种子、来源与任务构成差异等限制；例如旧 Judge 的代理评分检查标签和格式，并非普遍检查理由质量。它们不是情绪、共情或认知—情感耦合的测量。

在 historical_sft_proxy 模式下，我们作一个**额外模拟假设**：若代理选对功能，该功能的模拟通过概率取上表比例；若选错功能，模拟通过概率为 0。对选对功能时的通过率进行条件化是本环境假设，原始汇总结果没有识别这个条件概率。ideal_correct 模式把四个选对功能时的通过概率都设为 1，作为敏感性对照。两个模式使用相同目标、观测和随机数，pilot 分别独立计算。

因此，旧 proxy 只提供一个有明显限制的任务难度情景，**没有校准情感状态或耦合强度**；即便仿真显示提升，也不能据此宣称改善了旧实验真实数据上的表现。

## 3. 环境和变量

每条独立模拟轨迹称为 episode。令 \(e=1,\ldots,E\)，步数 \(t=0,\ldots,H-1\)：

- 隐藏目标 \(z_{e,t}\in\{0,1,2,3\}\)：分别代表 Produce、Judge、Choose、Change。
- 观测提示 \(s_{e,t}\in\{0,1,2,3\}\)：代理看到的带噪声功能线索。它不是实际文本。
- 动作 \(a_{e,t}\in\{0,1,2,3\}\)：代理选择执行的功能。
- \(Q_e\in\mathbb R^{4\times4}\)：该 episode 独立持有的观测—动作价值表；初值为零。
- \(N_e\in\mathbb N^{4\times4\times4}\)：该 episode 独立持有的观测转移计数，初值为零。
- \(v_{e,t}\in[-1,1]\)：效价；\(u_{e,t}\in[0,1]\)：唤醒。初值都为零。

省略下标 \(e\) 后，目标 \(z_0\) 在四个类别均匀抽取。之后每步以概率 \(1-\eta\) 保持原目标，以概率 \(\eta\) 从四个目标均匀重抽，重抽可以得到原类别。生成 \(H+1\) 个目标和观测；最后一个观测只用于末步 appraisal。

观测以概率 \(p\) 等于映射结果，以概率 \((1-p)/3\) 等于其他任一个类别：

\[
P(s_t=\pi_t(z_t))=p,\quad P(s_t=j\ne\pi_t(z_t))=(1-p)/3. \tag{1}
\]

稳定场景中 \(\pi_t(z)=z\)。切换场景从第 \(H/2\) 步起令 \(\pi_t(z)=(z+1)\bmod4\)，代理不预先知道切换。场景分别设 \(p=0.82,\eta=0.04\) 和 \(p=0.58,\eta=0.12\)，并分别运行稳定和切换两种模式；这四组各与上述两种通过概率模式组合，共八个情景。

选对功能的概率向量 \(q=(q_0,q_1,q_2,q_3)\) 由上节指定。对各策略共享且互不依赖的均匀随机数 \(U_t^{out}\sim U[0,1)\)，定义模拟通过 \(b_t\) 和奖励 \(r_t\)：

\[
b_t=\mathbf1[a_t=z_t]\,\mathbf1[U_t^{out}<q_{z_t}],\qquad
r_t=b_t-0.25(1-b_t). \tag{2}
\]

这不是文本质量评分；\(q_f\) 不是已知的人类任务正确率。

## 4. 认知和情感状态方程

### 4.1 认知决策

给定独立均匀数 \(U_t^{explore}, U_t^{action}\)，若前者小于探索率 \(\epsilon_t\)，从四个动作均匀选一个；否则从 \(Q_t(s_t,\cdot)\) 的最大值并列动作中均匀选一个，两者均用 \(U_t^{action}\) 确定。该观察状态是部分可观测的，这里的 Q 表是简化决策器。

终止步使用 \(V_t=0\)，其余步 \(V_t=\max_{a'}Q_t(s_{t+1},a')\)。第 \(t\) 步更新之前的 TD 更新量及 Q 更新是：

\[
\delta_t=\alpha[r_t+\gamma V_t-Q_t(s_t,a_t)],\quad
Q_{t+1}(s_t,a_t)=Q_t(s_t,a_t)+\delta_t. \tag{3}
\]

其他坐标保持不变；oracle 不更新 Q。默认 \(\alpha=0.15,\gamma=0.90\)。

### 4.2 评价向量

用更新前的 \(N_t\) 和 \(Q_t\) 计算：

\[
A_s=1-\frac{N_t(s_t,a_t,s_{t+1})+1}{\sum_{j=0}^3N_t(s_t,a_t,j)+4},\tag{4}
\]
\[
A_{gr}=\min(1,|\delta_t|/d_0),\qquad
A_{gc}=\frac{\operatorname{clip}(\delta_t,-1,1)+1}{2},\tag{5}
\]
\[
A_p=\frac14\sum_{a=0}^3Q_t(s_{t+1},a)-\min_a Q_t(s_{t+1},a). \tag{6}
\]

它们依次表示模拟突发性、目标相关性、促进性和可控性；默认 \(d_0=0.20\)。式 (4) 使用 Laplace 平滑，所以分母始终为正；式 (5) 的尺度和截断是本环境的数值设定。式 (6) 使用更新前 Q，包括终止步的已生成下一观测。没有把这四个数自动命名为喜悦、悲伤等情绪。

### 4.3 情感更新及其反馈

\[
v_{t+1}=(1-\rho)v_t+\rho(2A_{gc}-1),\qquad
u_{t+1}=(1-\rho)u_t+\rho\operatorname{clip}(A_sA_{gr},0,1). \tag{7}
\]

只在 appraisal_readout 和 coupled_appraisal 中更新；默认 \(\rho=0.20\)。候选耦合策略在第 \(t\) 步使用前一状态：

\[
\epsilon_t=\operatorname{clip}\bigl(
0.12+0.80\max(0,-v_t)+0.20u_t,\;0.02,\;0.65\bigr). \tag{8}
\]

式 (7)–(8) 是本地提出的假设：状态可随目标反馈变化，并影响下一步探索；不是从现有 proxy 估计出的参数，也不是经心理实验验证的模型。q_fixed 与 appraisal_readout 固定 \(\epsilon=0.12\)。fixed_budget_matched 使用同一场景独立 pilot 的 coupled_appraisal 实际平均探索概率。它只匹配平均概率的估计，不保证每条轨迹的探索次数或时序相同。

## 5. 计算步骤与伪代码

~~~text
输入：E 条 episode、H 步、4 个基础场景、两种通过概率模式、固定总种子
输出：逐策略指标、配对差值及一条完整轨迹

读取旧 SFT 汇总的四组通过数和分母，确认 0 <= 通过数 <= 分母
记录原文件相对路径、SHA-256 和字段                                  # (2)
for 每个「基础场景 × 通过概率模式」:
    使用独立 pilot（max(256, E//8) 条轨迹）计算候选方法平均 epsilon    # (8)
    用该基础场景的固定 SHA-256 种子生成 E 条 z、s、动作和结果随机数  # (1),(2)
    每种策略共享这些外部变量；不同通过概率模式共享同一个基础场景种子
    for 每种策略:
        初始化每条 episode 的 Q[4,4]、N[4,4,4]、v、u 为 0
        for t = 0,...,H-1:
            根据策略选择固定 epsilon、pilot 平均值或式 (8)            # (8)
            用同一探索随机数决定探索/利用，用动作随机数均匀解决并列
            oracle 直接选 z；其他策略根据 Q 和 s 选动作
            按选中功能、q 和共享结果随机数计算 b、r                  # (2)
            若 t=H-1 则下一状态价值为 0，否则取下一观测的最大 Q
            用更新前 Q 算 delta 和四个 appraisal                       # (3)-(6)
            非 oracle 更新当前 Q 坐标                                # (3)
            若为 readout 或 coupled，更新 v、u                        # (7)
            增加 N[s,a,s_next]；保存动作、奖励和状态
        在每条 episode 内分别计算正确动作比例、模拟通过比例、奖励等
    强制检查 q_fixed 和 appraisal_readout 的所有动作完全相同，否则停止
    对 coupled 减 baseline 的每条 episode 差值做 bootstrap             # (9)
~~~

q_fixed 和 appraisal_readout 动作完全一致是对照设计的程序检查，不是方法有效性证据。

## 6. 指标和统计

- accuracy：每条 episode 中选择隐藏目标功能的比例，是**路由正确率**。
- proxy_pass_rate：每条 episode 中模拟通过的比例，按式 (2) 生成。
- mean_reward：每条 episode 中奖励均值。
- post_shift_accuracy：切换后半段路由正确率；稳定场景记缺失。
- recovery_steps：切换后首个连续 8 步中正确率至少 0.75 的窗口，窗口**起点**距离切换的步数；未找到记为 H - H/2。0 意味着前 8 步达标，不表示第 0 步已知道恢复。
- unrecovered_fraction：未找到上述窗口的 episode 比例。
- mean_epsilon：每条 episode 中探索概率的时间均值。
- final_valence / final_arousal：末状态；没有情感状态的策略记缺失。

对同一情景中的同一 episode，记候选指标为 \(Y_e^C\)、对照为 \(Y_e^B\)。配对差值及其估计是：

\[
d_e=Y_e^C-Y_e^B,\qquad\widehat{\Delta}=\frac1E\sum_{e=1}^E d_e. \tag{9}
\]

对 \(d_e\) 按 episode 有放回重采样 1,000 次，以重采样均值的 2.5% 和 97.5% 分位数给区间；非切换情景对应指标全部缺失，不计算区间。区间只描述固定模拟设定下的蒙特卡洛抽样波动，不包含旧 proxy 数据误差、模型设定偏差或参数不确定性。recovery_steps 是截尾描述量，必须同时看未恢复比例。

## 7. 运行与输出

在项目根目录：

~~~powershell
python simulations/taffc_cognitive_affect_v0_1/simulate.py --episodes 2048 --horizon 120 --seed 20261127
~~~

输出到本目录下 run_20261127/：metrics_long.csv、paired_effects.csv、sample_trajectory.csv、config.json 和 run_metadata.json。每条轨迹、每步的真实目标、观测、动作、模拟通过、奖励、TD 更新和情感状态均可追溯；metadata 保存旧 proxy 来源散列。

**解释边界：**模拟效果对比只检验特定状态更新和探索规则在这八种合成情景下的表现。本环境尚未测量语言模型内部激活，也没有用情感相关观测估计模型参数，因此不能将仿真收益当作模型实测收益。
