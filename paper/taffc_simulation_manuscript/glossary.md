# Manuscript glossary

> Updated 2026-11-28 | Manuscript: *When Should a Feedback Memory Adapt?*

| Standard term | Symbol / abbreviation | Definition | Use consistently; avoid |
|---|---|---|---|
| Synthetic agent | — | The simulated decision process operating on generated cues, actions, and binary outcomes. | Real AI system, human-like agent |
| Operation class | $f\in\{0,1,2,3\}$ | One of four categorical simulator targets: Produce, Judge, Choose, or Change. These are not natural-language task instances. | Function dataset, task output |
| Cue | $s_t$ | Noisy categorical observation available to the policy. | Ground-truth target |
| Hidden target | $z_t$ | The simulator's current operation category; unavailable to the policy. | Observed label |
| Feedback memory | $P_t(s,a)$ | Action-conditioned table storing recent signed outcome feedback. | Reward value, affect measurement |
| Signed discrepancy | $d_t$ | Current binary outcome minus the prior memory mapped to $[0,1]$. | Surprise, prediction error (unless qualified) |
| Smoothed discrepancy state | $Z_t(s,a)$ | Exponential trace of signed discrepancy for a cue-action cell. | Emotion, change detector |
| Memory update rate | $\eta_t$ | Scalar mixing rate used to update the selected feedback-memory cell. | Learning rate (unless distinguishing from Q-learning $\alpha$) |
| Threshold-gated policy | Gated | Candidate whose update rate increases only when $|Z|$ exceeds threshold $\tau$. | Proposed validated algorithm |
| Simulated pass rate | P | Fraction of generated simulator steps with binary outcome $b_t=1$. | Task success, answer quality |
| Action accuracy | A | Fraction of steps where chosen action equals the simulator's hidden target. | Pass rate |
| Historical-proxy outcome mode | Proxy | Simulator assumption using project summary rates as conditional pass probabilities after a correct action. | Empirical model accuracy |
| Scenario-matched control | — | Fixed-rate control using a rate calibrated separately for each known simulator condition. | Deployable unknown-scenario baseline |
| Global mean-rate-matched control | — | Fixed-rate control matched to the candidate's average update rate across the calibration conditions. | Equal-compute baseline |
| Kuremoto-form adaptation | — | Local implementation retaining an action-value-plus-factor score form, with simulator-specific signals. | Kuremoto reproduction |
| Cue-conditioned UCB1 | — | Separate UCB1 count tables for each discrete cue. | Text-contextual bandit |

## Defined temporal windows

All rates are first computed within each episode, then averaged across episodes: all steps $[0,120)$; pre-change $[30,60)$; immediate post-change $[60,70)$; early post-change $[70,90)$; and late post-change $[90,120)$. The same boundaries are retained in stationary conditions for comparable diagnostics.
