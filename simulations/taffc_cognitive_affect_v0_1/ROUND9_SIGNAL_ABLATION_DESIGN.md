# Round 9: 信号子模块受控消融

## 研究问题与当前失败证据

Round 8 的门槛候选相对全局均值匹配固定更新率的八条件宏平均差为 -0.0517 个百分点，95% episode 配对区间为 [-0.0718, -0.0316]。四个稳定条件均为负；只有“映射切换、低噪声、historical proxy”这一条件为正。Round 8 的稳定高噪声诊断中，43.2% 的步数满足 |Z| > 0.1。这说明当前触发统计量在稳定噪声下也会越过阈值，但不能单独证明这是长期成绩下降的原因。

当前信号为：

~~~text
p_hat_t = (P_t[s_t,a_t] + 1) / 2
d_t     = b_t - p_hat_t
Z_{t+1}[s_t,a_t] = 0.8 Z_t[s_t,a_t] + 0.2 d_t
h_t     = |Z_t[s_t,a_t]|
eta_t   = clip(0.5 + 0.5 max(h_t - 0.1, 0), 0.02, 0.95)
~~~

如果对固定 cue-action 的残差作简化的零均值、独立同分布假设，令其方差为 sigma^2，则 Z_{t+1}=(1-alpha)Z_t+alpha*d_t 的稳态方差为

~~~text
Var(Z) = alpha / (2-alpha) * sigma^2.
~~~

当 alpha=0.2 且 sigma^2=0.25 时，标准差约为 0.167，大于当前门槛 0.1。这只是形成假设的近似零假设：真实残差来自自适应策略、稀疏的 cue-action 访问和两个 outcome 模式，不能把解析值当作实际误报率。

## 文献启发与本轮假设

- Mackintosh (1975) 与 Pearce--Hall (1980) 给出不同的线索可学习性机制：一条强调预测关联性，一条强调结果意外程度。它们提示本研究比较“误差怎样成为更新信号”，而不是直接假定某种门控有效。
- Behrens et al. (2007) 与 Nassar et al. (2010) 将环境波动/变化和普通结果噪声区分开来，提示对照当前单一平滑残差与明确累积变化证据。
- Page (1954) 的双侧 CUSUM 将连续偏差累积为正向和负向变化证据。本轮将其作为候选信号统计量，不宣称它是本文原创。
- Sutton (1992) 的 Delta-Bar-Delta 调整参数优化步长；本文更新的是离散反馈记忆格子的 recency rate。两者只在“更新率可变化”这一宽泛层面相关。

参考文献：

1. N. J. Mackintosh. “A theory of attention: Variations in the associability of stimuli with reinforcement.” Psychological Review, 82(4):276–298, 1975. [doi:10.1037/h0076778](https://doi.org/10.1037/h0076778).
2. J. M. Pearce and G. Hall. “A model for Pavlovian learning: Variations in the effectiveness of conditioned but not of unconditioned stimuli.” Psychological Review, 87(6):532–552, 1980. [doi:10.1037/0033-295X.87.6.532](https://doi.org/10.1037/0033-295X.87.6.532).
3. T. E. J. Behrens, M. W. Woolrich, M. E. Walton, and M. F. S. Rushworth. “Learning the value of information in an uncertain world.” Nature Neuroscience, 10(9):1214–1221, 2007. [doi:10.1038/nn1954](https://doi.org/10.1038/nn1954).
4. M. R. Nassar, R. C. Wilson, B. Heasly, and J. I. Gold. “An approximately Bayesian delta-rule model explains the dynamics of belief updating in a changing environment.” The Journal of Neuroscience, 30(37):12366–12378, 2010. [doi:10.1523/JNEUROSCI.0822-10.2010](https://doi.org/10.1523/JNEUROSCI.0822-10.2010).
5. E. S. Page. “Continuous inspection schemes.” Biometrika, 41(1–2):100–115, 1954. [doi:10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100).
6. R. P. Adams and D. J. C. MacKay. “Bayesian Online Changepoint Detection.” arXiv:0710.3742, 2007. [arXiv](https://arxiv.org/abs/0710.3742).

## 本轮变量与符号

- i=0,...,E-1：episode；独立统计单位是整条 episode，不是 120 个时间步。
- t=0,...,119：时间步；映射切换在 t=60。
- s_t,a_t in {0,1,2,3}：观测 cue 与选定动作；b_t in {0,1}：模拟通过反馈。
- P_t in R^(4x4)：动作策略读取和更新的 cue-action 反馈记忆，初始为 0。
- R_t in R^(4x4)：只供慢参考候选计算预测概率的独立参考记忆，初始为 0。
- E_t,C_t^+,C_t^- in R^(4x4)：分别为 EWMA、双侧 CUSUM 正向/负向状态，初始为 0。
- p_hat、残差和标准化创新均无量纲；eta in [0.02,0.95] 是记忆指数更新率。
- 每一步只更新本步被选中的 (s_t,a_t) 单元。策略不能读取隐藏目标 z_t 或切换标记。
- 慢参考 rho in {0.02,0.05,0.1}；EWMA 残差信号固定 alpha=0.2；CUSUM 漂移常数固定 k=0.5。门控基值、增益和策略温度固定为 eta0=0.5、kappa=0.5、T=0.003125。

## 2×2 子模块设计

因素一是预测参考：快速共享参考使用当前行为记忆 P_t；慢速分离参考使用独立低速 EMA R_t。因素二是证据累积器：EWMA 或双侧 Page CUSUM。

四个格子共享方差标准化创新。令 M_t=P_t（快速）或 M_t=R_t（慢速），并定义

~~~text
p_tilde = clip((M_t[s_t,a_t]+1)/2, 0.05, 0.95)
x_t     = (b_t-p_tilde) / sqrt(p_tilde*(1-p_tilde)).
~~~

若 Bernoulli 概率预测完全校准，x_t 的条件方差为 1；当前模拟反馈由动作正确性和 outcome proxy 共同产生，校准假设并不保证成立。因此概率截断、ideal/proxy 分层和反馈校准检查都是实验的一部分，不把 x_t 叫作真实标准正态噪声。

快速/慢速参考：

~~~text
快速：M_t[s,a] = P_t[s,a]
慢速：M_t[s,a] = R_t[s,a]
R_{t+1}[s_t,a_t] = (1-rho) R_t[s_t,a_t] + rho*(2*b_t-1)
~~~

EWMA 信号：

~~~text
E_{t+1}[s_t,a_t] = (1-alpha) E_t[s_t,a_t] + alpha*x_t
h_t = abs(E_t[s_t,a_t])
~~~

双侧 CUSUM 信号：

~~~text
C+_{t+1}[s_t,a_t] = max(0, C+_t[s_t,a_t] + x_t - k)
C-_{t+1}[s_t,a_t] = max(0, C-_t[s_t,a_t] - x_t - k)
h_t = max(C+_t[s_t,a_t], C-_t[s_t,a_t])
~~~

所有动态候选使用相同门控映射：

~~~text
eta_t = clip(eta0 + kappa*max(h_t-tau,0), 0.02, 0.95)
P_{t+1}[s_t,a_t] = (1-eta_t)*P_t[s_t,a_t] + eta_t*(2*b_t-1)
~~~

动作先按 softmax(P_t[s_t,:]/T) 和预生成的共同动作随机数抽取；观察到 b_t 后，用更新前状态计算预测参考、x_t、h_t 和 eta_t；最后更新 P、累积器和（若适用）R。因而本步反馈只影响后续访问时的门控，不允许未来信息回流。

### 参数网格

四种方法各用 15 个 pilot 配置，按 8 个固定条件宏平均通过率择一：

- fast_ewma: tau in {0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.8,1,1.25,1.5,2,2.5,3,4}。
- fast_cusum: k=0.5，tau in {0.5,0.75,1,1.25,1.5,2,2.5,3,4,5,6,8,10,12,15}。
- slow_ewma: rho in {0.02,0.05,0.1} 与 tau in {0.5,1,1.5,2,3} 的笛卡尔积。
- slow_cusum: k=0.5，rho in {0.02,0.05,0.1} 与 tau in {1,2,3,4,5} 的笛卡尔积。

每格预算同为 15 个候选，但不同统计量的阈值尺度和网格覆盖不同；因此比较对象是预先明确的候选家族，不声称参数空间被等密度搜索。Round 8 门槛方法固定为 anchor，不在本轮重新选参。

## 控制组、种子与评价

- 主锚点：冻结 Round 8 参数 (eta0,kappa,tau,T)=(0.5,0.5,0.1,0.003125)。
- 每个动态候选各有独立校准的全局均值更新率固定控制，校准集跨 8 条件等权平均。固定对照使用同一策略温度。
- 每条件 episode 数为 pilot/calibration/dev/evaluation 的 512/512/2048/4096；基础阶段种子为 2026112901/02/03/04，各条件再依原程序由场景名 SHA-256 推导实际世界种子。各阶段种子不重叠；同条件下方法共享目标、观测和动作/结果随机数。
- 场景沿用 Round 8 的四个基础条件，分别配 ideal_correct 和 historical_sft_proxy，共八条件。本轮只比较信号子模块；不把 proxy 当真实语义质量标签。
- pilot 以八条件等权宏平均通过率选参；calibration 估计均值更新率；dev 用于中间分析；evaluation 使用独立世界。每条 episode 先算通过率/正确率，之后才跨 episode 平均。条件内按 episode 配对 bootstrap；宏区间在每个基础世界内联合重采样共享的两种反馈模式。
- 主指标：动态候选减自身均值匹配固定率的宏平均通过率差，配对 95% percentile bootstrap 区间。次指标：宏平均动作准确率差、切换前 [30,60) 与后段 [60,70)、[70,90)、[90,120) 结果。
- 机制诊断：门控触发率定义为 h_t>tau 的事件比例；分别报告稳定场景前后半段，以及切换场景切换前后半段。稳定场景的 [60,120) 是时间对齐的 placebo 窗口，不称为切换后结果。切换后首次触发时间只在切换场景解释。

对四个 factor cell，记其动态减自身固定对照的宏效果为 D_fast,EWMA 等。累积器主效应定义为

~~~text
Delta_accumulator = [(D_fast,CUSUM-D_fast,EWMA)
                   + (D_slow,CUSUM-D_slow,EWMA)]/2
~~~

慢参考主效应和交互分别为

~~~text
Delta_reference = [(D_slow,EWMA-D_fast,EWMA)
                 + (D_slow,CUSUM-D_fast,CUSUM)]/2
Interaction = (D_slow,CUSUM-D_slow,EWMA)
            - (D_fast,CUSUM-D_fast,EWMA)
~~~

bootstrap 以同一 episode 的配对差为基本记录；宏区间只在预先固定的四个基础世界上作等权平均，不把四个世界推断成随机总体。

## 与公式一致的伪代码

~~~text
载入并校验 Round 8 完成状态、源代码哈希、proxy 哈希；拒绝覆盖非空输出目录
创建四个方法各 15 个配置；固定 eta0、kappa、T、EWMA alpha 和 CUSUM k
for stage in [pilot, calibration, dev, evaluation]:
    用 stage seed 和场景哈希生成 8 个条件的外部目标、观测与共同随机数
    for scene in 8 条件:
        for method/config:
            对每条 episode 将 P,R,E,C+,C- 清零
            for t=0,...,119:
                从 softmax(P[s_t,:]/T) 用共同动作随机数选 a_t
                用目标及共同结果随机数产生 b_t
                由快速 P 或慢速 R 的更新前值计算 p_tilde 和 x_t
                用更新前 E 或 C+/C- 得到 h_t
                按 eta=clip(eta0+kappa*max(h-tau,0),.02,.95) 计算本步更新率
                更新 P；按所选 EWMA/CUSUM 公式更新证据状态
                慢参考格另外按 rho 更新 R
                记录 b、动作正确性、eta、h、触发标记
            保存每 episode 全段和预定时间窗口指标
    if pilot:
        每种候选家族按八条件等权宏平均通过率取最高配置，平局取网格先出现者
    if calibration:
        各动态候选跨八条件与 episode/时间步等权求平均 eta，生成固定对照
    if dev or evaluation:
        配对动态候选与各自固定对照，并与冻结 Round 8 anchor 比较
        以 episode 重采样计算每条件与四基础世界宏平均 95% 区间
evaluation 结束后计算 2x2 累积器/参考主效应和交互，输出 seed、配置、逐 episode 数据与代码哈希
~~~

## 解释边界与下一轮触发条件

- 若 CUSUM 在稳定条件下减少触发、同时切换后的触发和效果保持，证据支持“累积变化证据比单一 EWMA 偏差更具选择性”这一候选解释；仍不能称为心理因果机制。
- 若慢参考优于共享快速参考，下一轮聚焦预测参考基线；若只 CUSUM 主效应明显，下一轮固定参考只细化 CUSUM 的风险/阈值校准。
- 若四种新格子均不优于各自固定率，停止增加门控复杂度，回到固定记忆和显式变化检测器基线；这也是有效结果，不强行追求新方法胜出。
- 只要用 evaluation 结果改方法或网格，该 evaluation 就转为开发数据；最终主张必须再用未使用的新评价种子确认。
