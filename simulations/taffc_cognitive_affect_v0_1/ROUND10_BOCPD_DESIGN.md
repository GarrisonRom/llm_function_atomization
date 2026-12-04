# Round 10：Beta–Bernoulli BOCPD 更新率门控

## 本轮只改什么

Round 9 的四个候选信号都没有超过各自的均值匹配固定更新率。快速 EWMA 对通过概率有约 3.4–8.4 个百分点的高估，CUSUM 多数时间没有触发。Round 10 只替换“如何识别结果分布变化”这一子模块：以 Beta–Bernoulli Bayesian Online Change-Point Detection（BOCPD）的运行长度后验变化概率 γ 控制记忆更新率。动作策略、环境、历史 proxy、反馈记忆、主效用指标和三组对照均沿用既有设计。

本轮待检验假设：累积的变化点后验比 Round 9 中依赖预测残差阈值的信号更能区分稳定反馈噪声与映射切换。BOCPD 是文献方法的轻量适配，不是本项目提出的变化点推断理论。

## 仿真环境与统计单位

- 一个 episode 有 T=120 个全局时间步；独立统计单位是 episode。
- 每个时步观测 cue s_t∈{0,1,2,3}，策略选动作 a_t∈{0,1,2,3}，环境给出二元反馈 b_t∈{0,1}。
- 反馈定义为 b_t = 1[a_t=z_t] 1[U_t<q_{z_t}]，其中 z_t 是隐藏目标，U_t~Uniform(0,1)。ideal 条件令 q_k=1；historical proxy 条件使用既有摘要中的四个操作通过率作为 q_k。proxy 是探索性模拟参数，不是经过校准的真实质量标签。
- 四个基础环境沿用 simulate.py：stationary_clean、stationary_noisy、mid_episode_mapping_shift、mid_episode_shift_noisy；后两者在全局时间步 60 改变 cue 与目标的映射。每个基础环境分别配 ideal 与 historical proxy 模式，共八个固定条件。
- 各方法在同一条件共享目标、观测和动作/结果随机数。策略内部状态独立。

## 状态、张量与参数

每条 episode 单独运行。16 个 cue–action 单元以 j=4s+a∈{0,…,15} 表示。BOCPD 的局部时间 n 是该单元被观测的次数，不是全局 t；策略未选择某单元时，该单元不更新。

- m_{j,t}∈[-1,1]：反馈记忆，shape [E,4,4]，初值全零，供动作策略使用。
- R_{j,n}(r)：该单元第 n 次观测后运行长度 r 的后验，shape [E,4,4,T+1]。
- α_{j,n,r}, β_{j,n,r}>0：运行长度分支的 Beta 充分统计量，shape 与 R 相同。
- H∈{0.01,0.025,0.05,0.1}：每次该单元被观测时的常数 hazard；先验平均段长约为 1/H 次该单元观测。
- 新段先验为 Beta(α0=1, β0=1)。
- η0=0.5、κ=0.45、策略温度 T_softmax=0.003125；本轮不搜索这些参数。
- E 是阶段 episode 数。统计时先以 episode 汇总，再跨 episode 平均或配对 bootstrap。

## 每个全局时步的计算顺序

### 1. 先选动作

策略依据反馈记忆 softmax 选动作：

(1)  π_t(a|s_t) = exp(m_{s_t,a,t}/T_softmax) / Σ_{a'=0}^3 exp(m_{s_t,a',t}/T_softmax)，
     a_t = InverseCDF(π_t, U^a_t).

同一温度和预生成的共同 U^a_t 用于三种比较方法。动作在本步反馈之前选出。

### 2. 生成反馈并计算 BOCPD 预测

只读取当前被选单元 j_t=(s_t,a_t) 的旧状态。每个仍有后验质量的运行长度 r，其段内成功率后验均值为：

(2)  q_r = α_{j,n-1,r} / (α_{j,n-1,r}+β_{j,n-1,r}).

下一反馈的观测前预测概率为：

(3)  p_hat^-_{j,n} = H·(1/2) + (1-H) Σ_r R_{j,n-1}(r) q_r.

第一项是新段 Beta(1,1) 先验的预测均值 1/2，第二项是旧段继续的预测均值。代码将 p_hat 裁到 [0,1] 仅用于消除浮点舍入误差。Brier 使用动作发生前、反馈观察前保存的 p_hat^-。

### 3. 用反馈更新运行长度后验

对观测 b_{j,n}∈{0,1}，旧段在各运行长度下的 Bernoulli 预测似然为：

(4)  ℓ_r(b)=q_r^b (1-q_r)^(1-b).

未归一化递推为：

(5)  R_tilde_{j,n}(0) = H·(1/2) Σ_r R_{j,n-1}(r),
     R_tilde_{j,n}(r+1) = (1-H) R_{j,n-1}(r) ℓ_r(b_{j,n}).

因为上一运行长度后验之和为 1，重启项等于 H/2。归一化及更新后验：

(6)  Z_{j,n}=Σ_{r=0}^{T} R_tilde_{j,n}(r),
     R_{j,n}(r)=R_tilde_{j,n}(r)/Z_{j,n}.

观察当前反馈后的变化点概率：

(7)  γ_{j,n}=R_{j,n}(0)=R_tilde_{j,n}(0)/Z_{j,n}.

每个后验分支都按当前反馈更新 Beta 统计量：

(8)  α_{j,n,0}=1+b_{j,n},  β_{j,n,0}=1+(1-b_{j,n});
     α_{j,n,r+1}=α_{j,n-1,r}+b_{j,n},
     β_{j,n,r+1}=β_{j,n-1,r}+(1-b_{j,n}).

run length 0 表示本次反馈是新段第一条观测；新段的 Beta 先验已用当前 b 更新。数组长度 T+1=121，因为一个单元最多每个全局时步访问一次。超过单元当前观测次数的槽位质量为 0；没有窗口合并，所以没有近似截断误差。

### 4. 用变化概率调节记忆更新

只有后验变化概率高于该单元观测 hazard 时，才提高当前记忆更新率：

(9)  η_{j,n}=clip(0.5+0.45·max(γ_{j,n}-H,0), 0.02, 0.95).

这个候选不会把更新率降到 0.5 以下。按四个 hazard，理论最大更新率依次为 0.9455、0.93875、0.9275、0.905。记忆更新：

(10) m_{j,t+1}=(1-η_{j,n})m_{j,t}+η_{j,n}(2b_{j,n}-1).

其他 cue–action 单元不变。γ 在观察当前 b 后计算，因此本步反馈会影响本步记忆更新，但不会影响已经选出的动作，也不会改变过去动作。

## 对照与参数选择

1. BOCPD 候选只在 pilot 的四个 hazard 候选中选择宏平均通过率最高者。NumPy argmax 平局时取候选列表中最先者。其余参数固定。
2. 均值匹配固定率：用独立 calibration 阶段估计 BOCPD 在八个条件、episode 和时间步等权的平均实际 η，得到一个跨条件共享固定 η。它匹配平均更新率但不匹配更新时间，检验变化证据安排更新时间是否有用。
3. Round 8 锚点：冻结 (η0,κ,τ,T)=(0.5,0.5,0.1,0.003125)，不重新选参。

默认样本数为 pilot 512、calibration 512、dev 2,048、evaluation 4,096 episodes/条件。基础随机种子分别为 2026112911、2026112912、2026112913、2026112914。实际世界种子由 iterative_tune_round1.world_seed 按基础种子和 base scenario 名确定；同一 base scenario 的 ideal/proxy 两个模式共享该世界种子。阶段间种子集合必须不相交，脚本会检查。evaluation 不用于本轮调参；若之后据此改方法，evaluation 转为开发结果，正式确认需要新种子。

## 评价指标与统计

- 主结果：各条件内先对每条 episode 计算 bbar_i=(1/T)Σ_t b_it，再计算 BOCPD 减均值匹配固定率的配对差。宏结果对八个固定条件等权平均。95% percentile bootstrap 以共享随机流下的 episode 配对差为单位，并在四个固定 base world 内联合重采样两种反馈模式。四个 base world 是固定设计，不外推为随机环境总体。
- 辅助行为：动作准确率、全程及 [30,60)、[60,70)、[70,90)、[90,120) 窗口通过率和准确率；先在 episode 内汇总。
- 门控诊断：触发定义为 γ>H。报告全部时间步触发比例及全局第 60 步后的触发比例。只有发生映射切换的情景中，后半段才是切换后；稳定情景同一时间窗只是 placebo 对齐段。first_second_half_trigger 是至少一次在后半段触发 episode 中，首次触发的时间偏移均值，不代表所有 episode 的平均延迟。
- 预测诊断：每 episode Brier 为 (1/T)Σ_t(b_it-p_hat_it^-)²。BOCPD 使用式 (3) 的前馈概率；两个记忆基线使用 clip((m_{s_t,a_t,t}+1)/2,0,1)，即把更新前有符号反馈 EMA 映射为其隐含通过率。Brier 越低越好；平均预测减平均实际通过率作为校准偏差诊断，不是任务成绩。
- 所有条件区间以 episode 为独立单位。宏区间仅在四个固定 base world 内做 episode 配对重采样。情景切片区间未作多重比较校正，是解释性结果，不能单独用于强结论。

## 与公式对应的伪代码

状态按 episode 独立；未访问的 cue–action 单元保持不变。

    输入：E 条 episode 的 goals、obs、U_action、U_outcome；hazard H；rate q[4]
    初始化：m[E,4,4]=0
             R[E,4,4,121]=0，R[:,:,:,0]=1
             alpha[E,4,4,121]=1，beta[E,4,4,121]=1
             为每条 episode 分配长度 120 的结果记录

    for 全局时间 t=0,...,119:
        cue=obs[:,t]；target=goals[:,t]
        根据 softmax(m[episode,cue,:]/T) 和 U_action[:,t] 选 a       # 式 (1)
        b=(a==target) AND (U_outcome[:,t]<q[target])                 # 环境反馈
        对每条 episode 读取所选单元 j=(cue,a) 的旧 R、alpha、beta
        q_run[r]=alpha[r]/(alpha[r]+beta[r])                         # 式 (2)
        pred=H/2+(1-H)*sum_r(R[r]*q_run[r]); pred=clip(pred,0,1)      # 式 (3)
        若 b=1 则 likelihood[r]=q_run[r]，否则为 1-q_run[r]         # 式 (4)
        unnorm[0]=H/2                                                # 式 (5)
        unnorm[r+1]=(1-H)*R[r]*likelihood[r]                         # 式 (5)
        norm=sum(unnorm)；若非有限或 <=0 则停止并报错             # 式 (6)
        R_new=unnorm/norm；gamma=R_new[0]                            # 式 (6),(7)
        alpha_new[0]=1+b；beta_new[0]=1+(1-b)                       # 式 (8)
        alpha_new[r+1]=alpha[r]+b；beta_new[r+1]=beta[r]+(1-b)       # 式 (8)
        eta=clip(0.5+0.45*max(gamma-H,0),0.02,0.95)                  # 式 (9)
        m[j]=(1-eta)*m[j]+eta*(2b-1)                                # 式 (10)
        只将被选单元 j 的 R/alpha/beta 替换为新值
        记录 b、动作正确、pred、gamma、eta、gamma>H 和动作

    pilot:
        对每个 H 在 8 个固定条件计算宏平均 episode 通过率
        选择最大者；并列取 H 列表中最早者
    calibration:
        对选中 H 的独立样本先算每 episode 平均 eta，再跨 episode 与 8 条件等权平均
        以此平均值建立固定率对照
    dev/evaluation:
        同一外部世界分别运行 BOCPD、均值匹配固定率和 Round 8 锚点
        episode 内计算指标；用配对 episode 差计算置信区间

## 已知假设与失败时的诊断顺序

1. Bernoulli 段内似然假设：给定当前段后，同一 cue–action 单元的反馈以恒定成功率建模。transition noise、部分可观测目标、自适应访问可能带来时间相关；若校准差，不能只调 hazard，要检验这个似然假设。
2. 访问时钟：hazard 在该单元每次被访问时作用，不是每个全局时步。策略若长期不访问某格，对该格变化不会及时报警。结果中应结合访问次数与切换后首次访问延迟解释。
3. 自适应观测：动作由同一反馈记忆选择，观察到的 cue–action 序列不是外生抽样。须用稳定条件直接估计实际误报率，不能把独立同分布理论直接当作仿真结论。
4. 门控只会把 η 从 0.5 向上调；若没有可靠触发，均值匹配固定率可能更有效。失败时先定位变化概率、访问机会和预测误差，不通过堆参数掩盖问题。
5. 通过率与动作正确率不同：historical proxy 下选对动作也可能失败；以通过率为主效用，以动作正确率判断差异是否只来自 proxy 随机性。

## 文献依据

- Ryan P. Adams and David J. C. MacKay. “Bayesian Online Changepoint Detection.” arXiv:0710.3742, 2007. https://arxiv.org/abs/0710.3742。采用其运行长度后验递推框架；本实验选 Beta–Bernoulli 似然，并把后验变化概率映射到反馈记忆更新率。
- Paul Fearnhead. “Exact and Efficient Bayesian Inference for Multiple Changepoint Problems.” Statistics and Computing, 16:203–213, 2006. https://doi.org/10.1007/s11222-006-8450-8。用于变化点后验方法背景；本轮没有实现其离线多变化点算法。
- Ryan C. Wilson, András G. Nassar, and Joshua I. Gold. “Bayesian Online Learning of the Hazard Rate in the Change-Point Problem.” Neural Computation, 22(9):2452–2476, 2010. https://doi.org/10.1162/NECO_a_00015。说明 hazard 本身也可学习；本轮固定候选 hazard 网格，仅在 pilot 选择，未学习 hazard。

## 方法边界

若 Round 10 没有胜过均值匹配固定率，结论仅为“在本仿真、当前 hazard/门控映射和 proxy 假设下，BOCPD 门控没有带来净效益”，不等于 BOCPD 普遍无效。若它只在特定动态或噪声条件有效，应并列报告条件效应、触发时间和预测校准，并用后续新种子确认。若更换似然、观测时钟或门控映射，本轮 evaluation 转为开发依据。
