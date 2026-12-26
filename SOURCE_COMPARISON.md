# Source comparison

Licenses and training-relevant content of the repositories used for this
study. Paths are under `~/Desktop/FIP/TrainingReferences` unless noted.

## Licenses

| Repository | License file | License |
|---|---|---|
| this repo / pollen-robotics/microduck_rl | `LICENSE` | Apache-2.0 |
| pollen-robotics/microduck-challenges | no top-level LICENSE found | challenge wrappers; treat as unpublished unless a file says otherwise |
| Lulzx/microduck-backflip | `LICENSE` | Apache-2.0 |
| dreamerarun/isaaclab_microduck | `LICENSE` | BSD-3-Clause (Isaac Lab lineage) |
| google-deepmind/mujoco_playground | `LICENSE` | Apache-2.0 |
| leggedrobotics/legged_gym | `LICENSE` | BSD-style, ETH Zurich / NVIDIA |
| mujocolab/mjlab | `LICENSE` | Apache-2.0 |
| leggedrobotics/rsl_rl | `LICENSE` | BSD-style, ETH Zurich / NVIDIA |

## What each tree actually contributes

### Original Microduck (`microduck_rl`)

The sim2real contract lives here: 65-D / 15-D layout, BAM actuators, VelStand
recovery economics, ONNX export with baked normalizer. This is the baseline.

### microduck-challenges

Arena environments (sprint, hill climb, tug of war, …) built on the same
mjlab Microduck stack. Useful as additional task wrappers, not as a second
PPO implementation.

### Lulzx/microduck-backflip

A trick-training fork. Relevant as evidence that episodic dynamic skills
need hard state gates; not used as the standing baseline.

### dreamerarun/isaaclab_microduck

Isaac Lab / Isaac Sim port. Different physics stack and observation pipeline.
Not interchangeable with the MuJoCo Warp trainer used on the robot.

### google-deepmind/mujoco_playground

General MuJoCo playground environments and PPO-style training. Reference for
MuJoCo RL practice, not a Microduck reward recipe.

### leggedrobotics/legged_gym

Rudin et al. 2021 implementation: thousands of parallel legged environments,
terrain curriculum, PPO. Microduck inherits the massively parallel pattern
through mjlab / rsl_rl, with a 4096-env cluster default that does not fit
the 6 GiB laptop GPU used here.

### mujocolab/mjlab

Manager-based RL environment, Warp simulation, reward `dt` scaling, native
and Viser **play** viewers that step the environment. Research live viewing
does not reuse those play loops.

### leggedrobotics/rsl_rl

The PPO, GAE, rollout storage, and adaptive KL schedule actually executed
during Microduck training.

## Original vs research_baseline

| Item | Original | research_baseline |
|---|---|---|
| VelStand timeout | 8.0 s, `mdp.fallen_too_long` | A/F keep original; B/E use `isolated_fallen_too_long` |
| Fast-reset default | n/a | 0.5 s, configurable 0.2 / 0.5 / 1 / 2 / 8 |
| Recovery window | 8.0 s | `--recovery-mode` forces 8.0 s |
| New shaping | none beyond existing \(\Delta\Phi\) | C/E only |
| Inactivity penalty | none | D/E only |
| Expert BC / warm start | on | off for from-scratch; optional `--pretrained-init` |
| Live viewer | play after training | passive snapshot of the training env |
| V1 / V2 / V3 | registered, frozen | not modified |

## Fallen-timer independence

Original timer attribute: `env._fallen_timer_s`.
Research timer attribute: `env._rb_fallen_timer_s`.
Each environment has its own entry. Fresh episodes clear the timer.

## Viewer comparison

| Viewer | Steps env? | Writes actions? | Used for live PPO? |
|---|---|---|---|
| mjlab NativeMujocoViewer | yes | yes, from play policy | no |
| mjlab ViserPlayViewer | yes | yes | no |
| V3 research dashboard | play / checkpoint launch | play path | no |
| research_baseline dashboard | no | no | yes, read-only snapshots |
