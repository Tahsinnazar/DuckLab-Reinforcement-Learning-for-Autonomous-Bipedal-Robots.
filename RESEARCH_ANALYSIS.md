# Research analysis: The Lazy Duck Problem

This document records the Phase 1 source investigation of the original Microduck
training engine and the downloaded reference repositories. Findings are taken
from the checked-out sources. Experimental V1 (`src/mjlab_microduck/research/`),
V2 (`research_v2/`), and V3 (`research_v3/`) were left frozen.

## Scope and baseline

The research baseline is the original Microduck implementation in this
repository, not V1–V3. VelStand (`microduck_velstand_env_cfg.py`) is the
walking-plus-recovery task. StandUp (`microduck_standup_env_cfg.py`) is the
episodic sit-to-stand task. Velocity (`microduck_velocity_env_cfg.py`) is the
shared locomotion recipe.

Hardware used for the smoke tests: Ubuntu, NVIDIA RTX 4050 Laptop GPU (6 GiB),
CUDA, MuJoCo Warp, mjlab, rsl_rl, Python 3.12 via `uv`.

## Execution flow

1. **Launch.** `uv run train <TASK>` enters `mjlab.scripts.train:main`
   (`.venv/.../mjlab/scripts/train.py`). `train_cli.py` exists only to keep the
   console-script name occupied. `--hf-jobs` is intercepted in
   `tasks/__init__.py` via `train_hook.py`.
2. **Task registry.** `tasks/__init__.py` registers Microduck tasks and the
   frozen V1–V3 research tasks. Original VelStand / StandUp / Velocity factories
   are unchanged by `research_baseline`.
3. **Environment construction.** `ManagerBasedRlEnv` builds the scene, BAM
   actuators, observation/reward/termination/curriculum managers.
4. **Reset.** `ManagerBasedRlEnv.reset` (`manager_based_rl_env.py:351`) writes
   default or event-modified state, runs `sim.forward()`, and computes
   observations.
5. **Action.** The actor MLP maps the 65-D observation to 15 actions
   (`layout.py`). VelStand uses hidden dims `(512, 256, 128)`, ELU, observation
   normalization (`microduck_velstand_env_cfg.py:996-1011`).
6. **Physics.** `ManagerBasedRlEnv.step` (`:372`) applies the action, then
   runs `decimation=4` physics steps at `timestep=0.005` s
   (mjlab `velocity_env_cfg.py:446-452`). Control period is 0.02 s (50 Hz).
   These values were not changed.
7. **Reward / termination.** After the decimation loop, terminations and
   rewards are computed (`:429-433`). mjlab `RewardManager.compute` multiplies
   `raw * weight * dt` when `scale_by_dt=True` (default)
   (`reward_manager.py:34-39, 116-125`).
8. **Auto-reset.** With the default `auto_reset=True`, done environments are
   reset before `step()` returns (`:437-441`). Research metrics therefore
   disable auto-reset, record the terminal state, then reset
   (`research_baseline/stepping.py`).
9. **Rollout.** rsl_rl collects `num_steps_per_env=24` steps. VelStand PPO
   hyperparameters: clip 0.2, entropy 0.01, lr 1e-3 adaptive, γ=0.99, λ=0.95,
   5 epochs, 4 minibatches, max grad norm 1.0
   (`microduck_velstand_env_cfg.py:1012-1024`).
10. **GAE and update.** `rsl_rl/algorithms/ppo.py:187-209` computes advantages;
    `:211-376` runs the clipped PPO update.

## Observations, actions, and layout

Actor observation is 65-D (`layout.py:13-18`):

`[ang vel 3 | projected gravity 3 | joint pos 15 | joint vel 15 | last action 15 | twist 3 | head 4 | body 6 | mouth 1]`

Actions are 15 joint-position targets in actuator order, mouth at index 9.
Legacy Hub policies are 61→14. `research_baseline/eval.py` maps 65-D actor
observations onto 61-D ONNX inputs and pads 14-D actions back to 15.

## Fallen-state timeout

Active VelStand value:

- `FALLEN_TIMEOUT_S = 8.0` (`microduck_velstand_env_cfg.py:521`)
- wired as `max_duration_s` at `:901-908`
- gate: `TERM_GATE_Z = 0.08`, `TERM_GATE_TILT_DEG = 40.0` (`:279-280`)

The function default in `mdp.fallen_too_long` is 5.0 s and `gate_z_below=0.10`
(`mdp.py:1159-1164`). Those defaults are **not** the active VelStand values.
Comments in the cfg still mention the historical 5 s budget (`:187`, `:214`,
`:817`); the constant was raised to 8 s so crouch-to-stand could finish
(`:517-520`).

`fallen_too_long` (`mdp.py:1159-1183`) keeps a per-environment timer
`env._fallen_timer_s`. The timer is cleared when `episode_length_buf <= 1`,
increments by `step_dt` while fallen, and resets to 0 when upright.

No VelStand curriculum stage overrides `max_duration_s`. Curricula change
`fell_over` angle, prone-init probability, and recovery-reward weights.

StandUp has neither `fallen_too_long` nor `fell_over`
(`microduck_standup_env_cfg.py:676-677`). Episode length is 6.0 s (`:57`).

`fell_over` comes from the velocity template at 70°
(mjlab `velocity_env_cfg.py:379-382`). VelStand disables it at iteration 500
from scratch, or 100 after warm start (`FELL_OVER_DISABLE_ITER`, `:264`).

## Original recovery rewards already present

VelStand already contains potential-style progress terms that omit γ:

- `upright_progress`: `Δ cos(tilt)`, weight 5.0 (`mdp.py:672-698`, cfg `:720-726`)
- `height_progress`: `Δ min(z, 0.115)`, weight 30.0 (`mdp.py:701-727`, cfg `:733-739`)

It also has a fallen tax (`fallen_state_penalty`, cfg weight 0 until iteration
1200 from scratch, then −0.5) and a one-shot `recovery_success` bounty
(weight 0 until the same iteration, then +10). The cfg comments state that
without the tax, waiting for the fallen recycle was rational (`:816-818`).

## PPO, GAE, and timeout bootstrap

Implemented in the installed rsl_rl, not reimplemented by Microduck:

- Timeout bootstrap: `ppo.py:174-179` adds `γ V(s) * time_out` to the reward.
- TD residual: `δ_t = r_t + (1-done) γ V(s_{t+1}) − V(s_t)` (`:198-200`).
- GAE recursion: `A_t = δ_t + (1-done) γ λ A_{t+1}` (`:201-202`).
- Clipped surrogate uses `max(−A ρ, −A clip(ρ, 1−ε, 1+ε))` (`:297-302`).
- Adaptive KL schedule (`:269-294`), clipped value loss (`:305-309`),
  entropy bonus (`:313`), gradient clip (`:374-375`).

## Viewers

mjlab `NativeMujocoViewer` and `ViserPlayViewer` inherit `BaseViewer`.
`BaseViewer._execute_step` calls `env.step(actions)` (`viewer/base.py:282-292`).
They are play tools. They cannot observe a live PPO loop without independently
stepping the same environments.

The research dashboard copies snapshot `qpos`/`qvel` into a passive MuJoCo
viewer and never calls `env.step`.

## Distillation and from-scratch training

Original VelStand sets `WARM_START = True` and `ENABLE_EXPERT_BC = True`
(`:257`, `:307`). Teachers are loaded from wandb / Hub. `tasks/distill.py`
implements fallen-gated behavior cloning.

`research_baseline` from-scratch experiments temporarily set those flags
False and set `bc_cfg = None`, then restore the module flags. Optional
pretrained initialization remains a separate `--pretrained-init` path.

## Reference repositories

Inspected under `~/Desktop/FIP/TrainingReferences`:

| Repository | Role for this study |
|---|---|
| pollen-robotics/microduck_rl | Upstream of this training engine |
| pollen-robotics/microduck-challenges | Arena task wrappers around the same engine |
| Lulzx/microduck-backflip | Independent trick-training fork |
| dreamerarun/isaaclab_microduck | Isaac Lab port; different simulator stack |
| google-deepmind/mujoco_playground | General MuJoCo RL playground, not Microduck-specific |
| leggedrobotics/legged_gym | Rudin et al. massively parallel locomotion recipe |
| mujocolab/mjlab | Manager-based env, Warp sim, play viewers |
| leggedrobotics/rsl_rl | PPO / GAE implementation used here |

Training-relevant files were prioritized over unrelated framework utilities.

## What V1–V3 left unresolved

Previous experimental versions produced frequent falls, inactivity, and
apparent standing after resets. V3's dashboard launched checkpoint / play
sessions rather than observing the live PPO process. Those trees remain
untouched.

## Research module

Isolated implementation: `src/mjlab_microduck/research_baseline/`.
Original cfg files were not overwritten.
