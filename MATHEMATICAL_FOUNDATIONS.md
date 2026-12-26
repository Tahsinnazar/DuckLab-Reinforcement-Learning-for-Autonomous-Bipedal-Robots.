# Mathematical foundations

Equations below are the ones used by the original trainer, plus the research
modifications that remain **disabled** on baseline A.

## Literature

### Proximal Policy Optimization — Schulman et al., arXiv:1707.06347

**Methodology.** On-policy actor-critic. Collect a batch with \(\pi_{\theta_{\mathrm{old}}}\),
then take several epochs of minibatch SGD on a clipped surrogate that
penalizes large policy ratios. Optional adaptive KL penalty is discussed;
the widely used implementation (including rsl_rl) uses the clip objective
plus a KL-based learning-rate schedule.

**Equations.** \(L^{\mathrm{CLIP}}\) and \(\rho_t\) as above. The paper also
gives the unclipped surrogate \(L^{\mathrm{CPI}} = \mathbb{E}[\rho_t A_t]\)
and a KL-penalized variant.

**Reported results.** PPO matched or exceeded A2C / TRPO-style methods on
MuJoCo continuous-control benchmarks and Atari, with simpler implementation
than TRPO.

**Limitations.** Clip \(\varepsilon\) and epoch count are hyperparameters.
PPO does not prevent reward hacking: if inactivity has higher return, PPO
will fit that return. Sample efficiency is still far below model-based
methods on some tasks.

**Microduck.** Already implemented. Clip, entropy, value loss, KL schedule,
and grad clip are active. No research change to the PPO math is proposed
for baseline A.

### Generalized Advantage Estimation — Schulman et al., arXiv:1506.02438

**Methodology.** Exponentially weighted TD residuals trade bias against
variance. \(\lambda=0\) is TD(0); \(\lambda=1\) is Monte Carlo.

**Equations.** \(\delta_t\) and \(A_t\) as above.

**Reported results.** Intermediate \(\lambda\) (often 0.9–0.97) improved
high-dimensional continuous control relative to pure Monte Carlo or pure TD.

**Limitations.** GAE assumes a value function that bootstraps correctly
across timeouts. Mis-labelled terminals bias advantages.

**Microduck.** Already implemented with \(\gamma=0.99\), \(\lambda=0.95\),
and timeout reward bootstrap. Fast-reset changes which episodes are
labelled `done`; evaluation therefore restores the original timeout.

### Learning to Walk in Minutes — Rudin et al., arXiv:2109.11978

**Methodology.** Thousands of simulated robots in parallel, short PPO
iterations, terrain curriculum, privileged critic observations.

**Reported results.** Flat-terrain walking policies trained in minutes on a
single GPU; rough-terrain policies in tens of minutes, then transferred to
ANYmal.

**Limitations.** Throughput depends on simulator and GPU memory. Reward
design still determines the learned gait. Parallel simulation does not
remove local optima such as standing still.

**Microduck.** Already implemented: Warp parallel envs, PPO, 24 steps per
env, asymmetric actor/critic observations. Laptop default in this research
module is 256 envs, not 4096, because of 6 GiB VRAM. Physics dt and 50 Hz
control stay at the original values.

### Policy Invariance Under Reward Transformations — Ng, Harada, Russell, ICML 1999

**Methodology.** Characterize reward transformations that leave the optimal
policy unchanged. Potential-based shaping \(F=\gamma\Phi(s')-\Phi(s)\) is
sufficient (and, under stated conditions, necessary).

**Equations.** \(F(s,s')=\gamma\Phi(s')-\Phi(s)\), \(\Phi(\mathrm{terminal})=0\).

**Reported results.** Shaping accelerated learning on gridworld / planning
tasks when \(\Phi\) encoded useful progress.

**Limitations.** Arbitrary extra rewards can create new optima. Omitting
\(\gamma\) or mishandling terminals breaks the invariance guarantee.
A poorly scaled potential can still slow learning even if the optimum is
unchanged.

**Microduck.** Original VelStand already uses undiscounted \(\Delta\Phi\)
progress terms. Experiment C adds a bounded Ng-form potential and is **off**
in the baseline.

## Discounted return

\[
G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}
\]

VelStand uses \(\gamma = 0.99\) (`microduck_velstand_env_cfg.py:1021`).
With `scale_by_dt=True`, each environment step contributes
\(r_t = \Delta t \sum_i w_i R_i(s_t)\) with \(\Delta t = 0.02\).

Maximizing \(G_t\) encourages whichever behavior has the highest discounted
sum. Early in from-scratch VelStand, `fallen_tax` and `recovery_success` are
weight 0 until iteration 1200 (`RECOVERY_ECON_KICKIN_ITER`). During that
window a fallen robot can collect near-zero task reward while avoiding
action-rate and torque-rate costs. The original cfg records this failure
mode: waiting for recycle was rational (`:816-818`). After the tax turns on,
lying still is charged −0.5 per step (before `dt` scaling).

Premature termination also changes \(G_t\): a true terminal zeros bootstrap,
so the remaining return is only the rewards already collected. Fast reset
shortens failed episodes; it does not by itself make recovery the argmax.

## PPO clipped objective

Schulman et al., arXiv:1707.06347:

\[
L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t\big[\min(\rho_t A_t,\ \mathrm{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon) A_t)\big]
\]

\[
\rho_t = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}
\]

Implementation (`rsl_rl/algorithms/ppo.py:297-302`):

```text
ratio = exp(logπ_new − logπ_old)
surrogate_loss = mean( max(−A·ρ, −A·clip(ρ, 1−ε, 1+ε)) )
```

VelStand / rsl_rl settings:

| Quantity | Value | Source |
|---|---|---|
| \(\varepsilon\) (`clip_param`) | 0.2 | velstand cfg `:1015`, ppo default `:42` |
| entropy coefficient | 0.01 | cfg `:1016` |
| value loss coefficient | 1.0 | cfg `:1013` |
| clipped value loss | on | cfg `:1014`, ppo `:305-309` |
| learning rate | 1e-3, adaptive | cfg `:1019-1020` |
| desired KL | 0.01 | cfg `:1023`, ppo `:269-284` |
| max grad norm | 1.0 | cfg `:1024`, ppo `:374-375` |
| epochs / minibatches | 5 / 4 | cfg `:1017-1018` |

Adaptive schedule: if mean KL \(> 2 \times 0.01\), lr \(\leftarrow \max(10^{-5}, \mathrm{lr}/1.5)\);
if KL \(< 0.005\) and KL \(> 0\), lr \(\leftarrow \min(10^{-2}, 1.5\,\mathrm{lr})\).

Total loss (`ppo.py:313`):

\[
L = L^{\mathrm{surr}} + c_v L^{V} - c_H \mathcal{H}[\pi]
\]

## Generalized Advantage Estimation

Schulman et al., arXiv:1506.02438:

\[
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
\]

\[
A_t = \sum_{k=0}^{\infty} (\gamma\lambda)^k \delta_{t+k}
\]

rsl_rl implementation (`ppo.py:187-209`), with \(\lambda = 0.95\):

\[
\delta_t = r_t + (1-d_t)\,\gamma V(s_{t+1}) - V(s_t)
\]

\[
A_t = \delta_t + (1-d_t)\,\gamma\lambda A_{t+1}
\]

**Termination vs truncation.** `d_t` is the environment `done` flag, which is
true for both `terminated` and `time_out`. Timeouts still bootstrap: before
storage, `process_env_step` adds \(\gamma V(s_t)\) to the reward when
`extras["time_outs"]` is set (`ppo.py:174-179`). That is the rsl_rl /
legged-gym convention used by Rudin et al. True failures (`fallen_too_long`,
`fell_over`, `nan_state`) do not receive that bootstrap.

Advantages are normalized over the rollout (`:208-209`).

## Reward decomposition

\[
R_{\mathrm{total}} = \sum_i w_i R_i, \qquad
r = \Delta t\, R_{\mathrm{total}}
\]

See `REWARD_SYSTEM_ANALYSIS.md` for every original term, sign, and weight.

A stationary fallen robot can outscore a recovery attempt when:

1. recovery progress terms pay only for *changes* (already true for
   `upright_progress` / `height_progress`);
2. attempt taxes (action rate, torque rate) remain negative;
3. `fallen_tax` is still 0.

That comparison is a property of the original reward schedule, not a claim
that a trained policy currently farms inactivity. Five-iteration smokes are
too short to measure the learned return of either behavior.

## Potential-based shaping

Ng, Harada, Russell, ICML 1999:

\[
F(s,s') = \gamma \Phi(s') - \Phi(s)
\]

with \(\Phi(\text{terminal}) = 0\) for episodic tasks. Under that condition the
optimal policy of the shaped MDP matches the original MDP.

Original VelStand already uses *undiscounted* differences
\(\Phi(s')-\Phi(s)\) for tilt and height. Those terms are not identical to
Ng's \(F\). Experiment C adds a bounded potential

\[
\Phi(s) = \mathrm{clip}(z/0.115, 0, 1)\cdot \mathrm{clip}(\cos\theta, 0, 1)
\]

and \(F = 0.99\,\Phi(s') - \Phi(s)\) (`research_baseline/rewards.py`).
Fresh frames after reset set \(\Phi_{\mathrm{prev}} = \Phi(s)\) so the first
post-reset step does not pay a jump from the previous episode. Timeouts still
bootstrap in PPO via `time_outs`. Arbitrary extra rewards are **not** assumed
to preserve the optimal policy.

Baseline A does not enable this term.

## Artificial Laziness Index

Observational definition used here:

\[
\mathrm{ALI} = \frac{\text{unsuccessful inactive time}}{\text{total evaluated time}}
\]

A correctly standing robot at near-zero commanded velocity is successful, so
it is not counted as lazy. The implementation also reports

\[
\mathrm{ALI}\mid\text{unsuccessful} = \frac{\text{unsuccessful inactive time}}{\text{unsuccessful time}}
\]

so shorter episodes cannot improve the ratio by disappearing.

This metric is **not** claimed to be novel. Related ideas appear in the
reward-hacking, idle-policy, and sparse-reward literature. A dedicated
literature claim of novelty would require a broader review than the four
core papers.

Inactivity is classified only when the robot is unsuccessful **and**
body linear speed \(< 0.025\) m/s **and** mean absolute servo speed
\(< 0.35\) rad/s (`research_baseline/constants.py`).
