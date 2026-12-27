<p align="center">
  <img src="assets/banner/ducklab-banner.png" alt="DuckLab banner composed from a live Microduck population training screenshot" width="100%" />
</p>

<h1 align="center">DuckLab — Reinforcement Learning for Autonomous Bipedal Robots</h1>

<p align="center">
  <strong>The Lazy Duck Problem: Investigating and Mitigating Behavioral Stagnation in Deep Reinforcement Learning</strong>
</p>

<p align="center">
  GPU-parallel PPO training, live MuJoCo observation, and independent physical metrics for the Microduck biped.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?logo=pytorch&logoColor=white" />
  <img alt="MuJoCo" src="https://img.shields.io/badge/MuJoCo-Warp-0A7BBB" />
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-GPU-76B900?logo=nvidia&logoColor=white" />
  <img alt="PPO" src="https://img.shields.io/badge/PPO-rsl__rl-5C4EE5" />
  <img alt="Linux" src="https://img.shields.io/badge/Linux-Ubuntu-FCC624?logo=linux&logoColor=black" />
  <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-blue" />
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#the-lazy-duck-problem">Lazy Duck Problem</a> ·
  <a href="#installation">Install</a> ·
  <a href="#execution">Run</a> ·
  <a href="#experimental-results">Results</a> ·
  <a href="#citation">Citation</a>
</p>

---

## Table of contents

- [Overview](#overview)
- [Research motivation and objectives](#research-motivation-and-objectives)
- [The Lazy Duck Problem](#the-lazy-duck-problem)
- [Behavioral stagnation and reward exploitation](#behavioral-stagnation-and-reward-exploitation)
- [Artificial Laziness Index](#artificial-laziness-index)
- [Mathematical foundations](#mathematical-foundations)
- [Original Microduck implementation](#original-microduck-implementation)
- [Modifications and contributions](#modifications-and-contributions)
- [Experimental versions](#experimental-versions)
- [System architecture](#system-architecture)
- [Neural network, observations, and actions](#neural-network-observations-and-actions)
- [Rewards, termination, and skills](#rewards-termination-and-skills)
- [GPU-parallel training and population controls](#gpu-parallel-training-and-population-controls)
- [Live camera, launcher, and dashboard](#live-camera-launcher-and-dashboard)
- [TensorBoard and Weights & Biases](#tensorboard-and-weights--biases)
- [Hardware and optimization](#hardware-and-optimization)
- [Installation](#installation)
- [Execution](#execution)
- [Experimental results](#experimental-results)
- [Limitations](#limitations)
- [Future research](#future-research)
- [Project status](#project-status)
- [References](#references)
- [License and attribution](#license-and-attribution)
- [Citation](#citation)

---

## Overview

DuckLab is a research workspace built on the open-source [Microduck RL](https://github.com/pollen-robotics/microduck_rl) training stack. Microduck is a ~800 g, ~25 cm bipedal robot with Dynamixel XL330 servos. Policies are trained in simulation with PPO, exported to ONNX, and intended for later deployment by the runtime in [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck).

This repository keeps the original physics, BAM actuators, observation layout, and task recipes. On top of that stack, DuckLab adds:

- a from-scratch research baseline with experiments A–F,
- independent physical metrics that are **not** the training reward,
- a read-only live MuJoCo viewer for the training process,
- a local analytics dashboard and training launcher,
- frozen experimental trees V1, V2, and V3.

**Abstract.** Deep reinforcement learning can raise episode reward while the robot remains fallen, idle, or only briefly upright after a reset. DuckLab studies that gap on Microduck. The proposed Artificial Laziness Index (ALI) measures unsuccessful inactivity. Current logs show reward movement on several runs, while independent standing success on the longer from-scratch StandUp and VelStand runs remains near zero. Official pretrained policies still stand in evaluation. Reward improvement and physical skill are reported separately throughout this document.

<p align="center">
  <img src="assets/screenshots/population-training.png" alt="Live population view of many Microduck robots during training" width="92%" />
</p>
<p align="center"><em>Live population viewer, 27 December 2026. Overlay: iteration 72/10000, height 0.067 m, tilt 66.7°, standing fraction 0.000, recoveries 0.</em></p>

---

## Research motivation and objectives

A biped that lies still can avoid action-rate, torque-rate, and impact costs. If the reward schedule pays little for recovery, inactivity can be a rational policy. That failure mode is easy to miss if the only curve being watched is mean reward.

Objectives of this workspace:

1. Preserve the original Microduck training contract.
2. Measure standing, falling, and recovery with physical tests independent of reward.
3. Observe live PPO rollouts without stepping a second simulator.
4. Compare original rewards with fast-reset, potential shaping, and inactivity treatments.
5. Keep unsuccessful inactivity visible through ALI.

The research baseline treats the original VelStand and StandUp tasks as the scientific baseline. V1–V3 remain registered and frozen.

---

## The Lazy Duck Problem

**The Lazy Duck Problem** is the name used here for behavioral stagnation in which a policy collects reward, or avoids cost, while failing the physical task.

Typical observed patterns in the current logs:

- robots spawn near a stand or sit pose, then fall,
- mean trunk height drops toward ~0.04–0.08 m,
- tilt rises toward 50–80°,
- standing fraction stays at or near 0,
- recoveries stay at 0 on most from-scratch runs,
- mean reward can still rise because pose, height, and upright terms increase even when the independent 3 s stand test never succeeds.

A correctly standing robot at near-zero commanded velocity is successful. Successful standing is **not** counted as laziness.

---

## Behavioral stagnation and reward exploitation

Reward exploitation here means optimizing the logged return without producing the intended behavior.

Documented mechanisms in the original VelStand recipe, taken from the task configuration and `REWARD_SYSTEM_ANALYSIS.md`:

- `upright_progress` and `height_progress` pay for **changes**. Holding a fallen pose pays 0 from those terms.
- From-scratch VelStand keeps `fallen_tax` and `recovery_success` at weight 0 until iteration 1200.
- During that window, lying still can avoid attempt costs.
- After iteration 1200, the original recipe applies a fallen tax of −0.5 and a one-shot recovery bounty of +10.

Experiment B shortens the fallen timeout. Experiments C and D add shaping or an inactivity penalty. Those treatments are implemented. Multi-seed long comparisons are still pending.

DuckLab’s overview page flags “reward rose without measured physical improvement” as a **hypothesis**, not as a proven treatment effect.

<p align="center">
  <img src="assets/graphs/standing-performance.png" alt="Standing reward terms versus independent standing fraction" width="92%" />
</p>
<p align="center"><em>Top: standing-related reward terms on Experiment B StandUp run <code>2026-12-27_10-14-16</code>. Bottom: independent standing fraction on live run <code>2026-12-27_11-14-13</code> stayed near 0 while height remained ~0.07 m and tilt stayed high.</em></p>

---

## Artificial Laziness Index

The observational definition used by `research_baseline` is:

\[
\mathrm{ALI} = \frac{\text{unsuccessful inactive time}}{\text{total evaluated time}}
\]

A second quantity is also logged:

\[
\mathrm{ALI}\mid\text{unsuccessful} = \frac{\text{unsuccessful inactive time}}{\text{unsuccessful time}}
\]

Inactivity is classified only when the robot is unsuccessful **and** body linear speed \(< 0.025\) m/s **and** mean absolute servo speed \(< 0.35\) rad/s.

ALI is an observational metric. It is **not** claimed as a novel published index. Related ideas exist in the reward-hacking and idle-policy literature.

On the longer from-scratch runs inspected for this README, ALI was approximately 0 because the robots were moving while unsuccessful, not because they had learned to stand.

---

## Mathematical foundations

The trainer uses the PPO and GAE implementation in rsl_rl. DuckLab does not replace that math.

### Markov decision process

The environment is treated as an MDP with continuous observations and actions. At control step \(t\), the policy samples \(a_t \sim \pi_\theta(\cdot \mid s_t)\), the simulator advances 0.02 s, and the reward manager returns a scalar \(r_t\).

Discounted return:

\[
G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k}, \qquad \gamma = 0.99
\]

mjlab scales each reward term by the control timestep when `scale_by_dt=True`:

\[
r_t = \Delta t \sum_i w_i R_i(s_t), \qquad \Delta t = 0.02
\]

### PPO clipped objective

Schulman et al., 2017:

\[
\rho_t = \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}
\]

\[
L^{\mathrm{CLIP}}(\theta) = \mathbb{E}_t\big[\min(\rho_t A_t,\ \mathrm{clip}(\rho_t, 1-\varepsilon, 1+\varepsilon) A_t)\big]
\]

VelStand / StandUp settings used by this stack:

| Quantity | Value |
|---|---|
| Clip \(\varepsilon\) | 0.2 |
| Entropy coefficient | 0.01 |
| Value loss coefficient | 1.0 |
| Learning rate | \(10^{-3}\), adaptive KL schedule |
| Desired KL | 0.01 |
| Epochs / minibatches | 5 / 4 |
| Max grad norm | 1.0 |
| Steps per env per iteration | 24 |

### Generalized Advantage Estimation

Schulman et al., 2016, with \(\lambda = 0.95\):

\[
\delta_t = r_t + (1-d_t)\,\gamma V(s_{t+1}) - V(s_t)
\]

\[
A_t = \delta_t + (1-d_t)\,\gamma\lambda A_{t+1}
\]

Timeouts bootstrap through rsl_rl’s `time_outs` path. True failures do not.

### Reward shaping

Ng, Harada, and Russell (1999) give the potential form

\[
F(s,s') = \gamma \Phi(s') - \Phi(s)
\]

Original VelStand already contains undiscounted progress terms \(\Delta\cos\theta\) and \(\Delta\min(z, 0.115)\). Experiment C adds a bounded Ng-style potential

\[
\Phi(s) = \mathrm{clip}(z/0.115, 0, 1)\cdot \mathrm{clip}(\cos\theta, 0, 1)
\]

with \(\gamma = 0.99\). Baseline A leaves that term off.

Further notes live in [`MATHEMATICAL_FOUNDATIONS.md`](MATHEMATICAL_FOUNDATIONS.md).

---

## Original Microduck implementation

The upstream project is [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl). The committed upstream README is preserved as [`README_MICRODUCK.md`](README_MICRODUCK.md). An earlier backup file, [`README_UPSTREAM.md`](README_UPSTREAM.md), was left unchanged.

Original stack, unchanged as the scientific baseline:

| Item | Original value |
|---|---|
| Simulator | MuJoCo Warp via mjlab 1.3.0 |
| Algorithm | PPO, rsl_rl |
| Control rate | 50 Hz (`dt=0.005`, decimation 4) |
| Actor observation | 65-D, layout `mouth-v1` |
| Actions | 15 joint-position targets |
| Actuators | BAM voltage-controlled XL330 models |
| Main tasks | Velocity, StandUp, VelStand, plus skill envs |
| Cluster default | 4096 environments |

Original commands remain valid:

```bash
uv run list-envs
uv run train Mjlab-VelStand-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5
uv run train Mjlab-StandUp-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5
uv run play Mjlab-VelStand-Flat-MicroDuck --wandb-run-path <entity/project/run_id>
```

A 5-iteration smoke test at 64 environments is the recommended first check before a long run.

---

## Modifications and contributions

DuckLab’s current framework is `src/mjlab_microduck/research_baseline/` plus `src/mjlab_microduck/ducklab/`. Original task configuration files were not rewritten for documentation.

Contributions in this tree:

| Contribution | Status |
|---|---|
| Independent standing / fall / recovery metrics | Implemented |
| ALI logging | Implemented |
| Experiments A–F | Implemented |
| Read-only live viewer of the training envs | Implemented |
| Compact visual population grid | Implemented |
| DuckLab dashboard and launcher | Implemented |
| TensorBoard discovery and optional W&B | Implemented |
| Multi-seed long A–E study | Planned |
| Hardware deployment of a new research policy | Planned |

The live viewer copies `qpos` / `qvel` from the training environments and renders them in a passive MuJoCo window. It does not call `env.step`.

---

## Experimental versions

| Version | Location | What it added | Status |
|---|---|---|---|
| Original | `src/mjlab_microduck/tasks/` | Full Microduck recipe | Baseline |
| V1 | `Mjlab-FiveStar-Flat-MicroDuck` | Four posture milestone bonuses on StandUp | Frozen |
| V2 | `Mjlab-V2-{Balance,Rise,Recovery}-MicroDuck` | Fixed reset mixes, 10 s episodes, stability / success rewards | Frozen |
| V3 | `Mjlab-V3-{Balance,Rise,Recovery,Motion}[Control]-MicroDuck` | Treatment vs control; inactivity and physical-success terms | Frozen |
| Current | `research_baseline` + DuckLab | A–F protocol, live observer, independent metrics | Active research framework |

V1 notes: [`README-research.md`](README-research.md), [`README-training.md`](README-training.md).  
V2 notes: [`README-V2.md`](README-V2.md).  
V3 notes: [`README_UPSTREAM.md`](README_UPSTREAM.md).

V2 logged `Episode_Reward/research_v2_success = 0` for the entire 1000-iteration Balance run, even though mean reward reached 53.64. That is a direct example of reward rising without the V2 success event firing.

---

## System architecture

```mermaid
flowchart LR
  subgraph Train["Training process"]
    PPO["rsl_rl PPO"]
    ENV["mjlab Warp envs"]
    MET["Physical metrics + ALI"]
    SNAP["SnapshotHub qpos/qvel"]
    PPO --> ENV
    ENV --> MET
    ENV --> SNAP
  end

  subgraph Observe["Read-only observers"]
    VIEW["Native MuJoCo viewer"]
    DASH["DuckLab dashboard :8080"]
    TB["TensorBoard events"]
  end

  SNAP --> VIEW
  MET --> DASH
  PPO --> TB
  TB --> DASH
```

```mermaid
flowchart TD
  A["uv sync"] --> B["Smoke test 64 envs x 5 iters"]
  B --> C{"Task family"}
  C --> D["Original uv run train TASK"]
  C --> E["research_baseline A-E"]
  C --> F["V1 / V2 / V3 frozen tasks"]
  E --> G["Headless or live viewer"]
  G --> H["Checkpoints every 250 iters"]
  H --> I["Independent eval F"]
  I --> J["Physical success, not reward alone"]
```

---

## Neural network, observations, and actions

Actor and critic are ELU MLPs with hidden sizes `(512, 256, 128)` and observation normalization.

Actor observation, 65-D, from [`src/mjlab_microduck/layout.py`](src/mjlab_microduck/layout.py):

```text
[ang vel 3 | projected gravity 3 | joint pos 15 | joint vel 15 | last action 15 |
 twist 3 | head pose 4 | body pose 6 | mouth 1]
```

Actions are 15 joint-position targets in actuator order, mouth at index 9.

The critic is privileged. Current StandUp evaluation printed a 78-D critic group; VelStand evaluation printed 80-D. Legacy Hub policies remain 61-D → 14 actions and are mapped at evaluation time.

<p align="center">
  <img src="assets/screenshots/robot-closeup.png" alt="Close-up of a standing Microduck from the official VelStand policy render" width="80%" />
</p>
<p align="center"><em>Close-up from an official <code>pretrained/velstand.onnx</code> render on 27 December 2026. This is the deployed-style policy, not a from-scratch DuckLab checkpoint.</em></p>

---

## Rewards, termination, and skills

### Standing detector used by research metrics

A frame counts as standing only when all of the following hold:

- \(\lvert z - 0.115\rvert \le 0.025\) m
- tilt \(\le 15^\circ\)
- both feet in contact
- body linear speed \(\le 0.15\) m/s and angular speed \(\le 0.80\) rad/s
- mean \(\lvert\dot q\rvert \le 1.50\) rad/s

A 3 s continuous hold is tracked separately. Instantaneous standing at spawn is not a hold and is not recovery.

### StandUp

Episode length 6.0 s. Target trunk height `STAND_Z = 0.115` m. StandUp has no `fallen_too_long` termination. Failure is timeout or `nan_state`.

### VelStand

Walking plus protective fall and recovery in one policy. Active fallen timeout is 8.0 s. Fallen gate: \(z < 0.08\) m or tilt \(> 40^\circ\). `fell_over` at 70° is disabled later in the from-scratch schedule.

### Recovery definition

A reset into a standing pose is **not** recovery. Genuine recovery is a fallen-to-standing transition inside one episode.

### Skills covered by the original task registry

Standing, balancing, recovery, locomotion, sit-stand, ground pick, kicks, rollers, and other Microduck skills remain available through `uv run list-envs`. DuckLab’s research trainer currently exposes `standup` and `velstand`.

<p align="center">
  <img src="assets/gifs/standing.gif" alt="Official VelStand policy standing in MuJoCo" width="70%" />
</p>
<p align="center"><em>Standing GIF from the official VelStand ONNX render. From-scratch DuckLab runs in the current logs did not produce a sustained stand.</em></p>

<p align="center">
  <img src="assets/gifs/recovery.gif" alt="Microduck falling during an original StandUp training recording" width="70%" />
</p>
<p align="center"><em>Falling clip from original StandUp training video <code>rl-video-step-32000.mp4</code>. The robot is seated, then tips over. A successful recovery GIF from from-scratch training is still pending.</em></p>

---

## GPU-parallel training and population controls

Training ducks and visible ducks are independent.

- `--num-envs` sets the PPO population.
- `--display-envs` sets how many robots the live viewer draws.
- If visible ducks exceed training ducks, the trainer clamps the viewer.

Verified live visualization runs exist for 32, 70, and 100 training ducks. The CLI also accepts 256 and 512; those counts were parse-checked for this README. A 512-env live run was **not** executed while writing this document.

Laptop default in `research_baseline` is 256 training environments. 4096 remains the cluster default and is a poor fit for the 6 GiB RTX 4050 used here.

Dynamic population management in the current launcher:

- training count, visible count, episode length, recovery timeout, experiment, and task are editable,
- visible count is no longer limited to 1 / 4 / 8,
- the viewer reframes from the visible grid.

---

## Live camera, launcher, and dashboard

<p align="center">
  <img src="assets/screenshots/live-training.png" alt="Early live training viewer with a sparse duck population" width="92%" />
</p>
<p align="center"><em>Early live viewer. Overlay: iteration 9/6000, height 0.046 m, tilt 81.9°, standing fraction 0.000, falls 112.</em></p>

Start the dashboard and launcher:

```bash
./scripts/start_ducklab.sh
./scripts/start_launcher.sh
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080).

<p align="center">
  <img src="assets/screenshots/training-launcher.png" alt="DuckLab training launcher page" width="92%" />
</p>
<p align="center"><em>Training launcher after the 12-iteration capture run. Missing live physical snapshots are shown as unavailable.</em></p>

<p align="center">
  <img src="assets/screenshots/analytics-dashboard.png" alt="DuckLab learning analytics for a 1508-iteration StandUp run" width="92%" />
</p>
<p align="center"><em>Learning analytics for <code>rb_B_standup/2026-12-27_10-14-16</code>. Mean reward oscillated; that curve is not a standing-success curve.</em></p>

Dashboard pages:

1. Training Launcher  
2. Overview  
3. Live Training  
4. Learning Analytics  
5. Physical Intelligence  
6. Recovery Intelligence  
7. Artificial Laziness  
8. Hardware Monitor  
9. Research Experiments  

Live viewer controls, from [`LIVE_TRAINING_GUIDE.md`](LIVE_TRAINING_GUIDE.md):

| Input | Action |
|---|---|
| W / A / S / D | Move camera |
| Q / E | Camera down / up |
| Shift | Faster camera |
| Mouse drag / scroll | Rotate / zoom |
| Left click | Select and follow a duck |
| F | Close-up on the selected duck |
| N / B | Next / previous duck |
| G | Population view |
| R | Reset camera |
| 1 / 2 / 3 / 4 | Close-up / third-person / top / population |
| P | Pause / resume training |
| M | Maximize window |
| Esc | Stop training and save |

The dashboard stays on CPU and does not allocate training VRAM.

---

## TensorBoard and Weights & Biases

Default research training is offline / local. TensorBoard event files are written under `logs/`.

```bash
uv run tensorboard --logdir logs
```

DuckLab discovers historical runs under `logs/` automatically.

Online W&B is opt-in and uses an already authenticated account. Credentials are not printed.

```bash
DUCKLAB_WANDB_ONLINE=1 ./scripts/research_baseline/train_baseline.sh --smoke
```

---

## Hardware and optimization

Measured on the machine used for this README:

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| VRAM | 6141 MiB |
| Driver / CUDA UMD | 620.73 / 13.5 |
| Idle sample during docs | 9 MiB, 0% util |
| Live 32-env capture sample | 236 MiB used |
| User live screenshots | 517 MiB and 326 MiB reported in the overlay |

Monitor GPU utilization with:

```bash
watch -n 2 nvidia-smi
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv
```

Optimization notes that are already part of the stack:

- Warp parallel environments,
- 24 steps per env per PPO iteration,
- dashboard on CPU,
- live rendering independent of the PPO thread,
- laptop env counts below the 4096 cluster default.

A full throughput A/B between dashboard-on and dashboard-off was **not** repeated while writing this README.

---

## Installation

Requires Linux, a CUDA GPU for Warp training, and [uv](https://docs.astral.sh/uv/). Python is pinned to `>=3.12, <3.13`.

```bash
git clone https://github.com/Tahsinnazar/DuckLab-Reinforcement-Learning-for-Autonomous-Bipedal-Robots.git
cd DuckLab-Reinforcement-Learning-for-Autonomous-Bipedal-Robots
uv sync
uv sync --extra ducklab
```

If this checkout is already local, start from the repository root and run `uv sync`.

Verify the registry:

```bash
uv run list-envs
```

---

## Execution

All commands below were inspected against the current CLI. `--num-envs` values 32, 70, 100, 256, and 512 parse successfully. Live visualization was previously run at 32, 70, and 100.

### Original baseline

```bash
uv run train Mjlab-StandUp-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5
uv run train Mjlab-VelStand-Flat-MicroDuck --env.scene.num-envs 64 --agent.max_iterations 5
```

### Research smoke test

```bash
./scripts/research_baseline/train_baseline.sh --smoke
```

### Experimental training

```bash
./scripts/research_baseline/train_baseline.sh --num-envs 256 --max-iterations 1000 --seed 0
./scripts/research_baseline/train_fast_reset.sh --fallen-timeout 0.5 --seed 0
uv run python -m mjlab_microduck.research_baseline train --experiment C --seed 0
uv run python -m mjlab_microduck.research_baseline train --experiment D --seed 0
uv run python -m mjlab_microduck.research_baseline train --experiment E --seed 0
```

### Population sizes

```bash
./scripts/research_baseline/train_live.sh --experiment B --task standup --num-envs 32 --display-envs 32 --max-iterations 10000 --seed 0
./scripts/research_baseline/train_live.sh --experiment B --task standup --num-envs 70 --display-envs 70 --max-iterations 10000 --seed 0
./scripts/research_baseline/train_live.sh --experiment B --task standup --num-envs 100 --display-envs 50 --max-iterations 10000 --seed 0
./scripts/research_baseline/train_baseline.sh --num-envs 256 --max-iterations 1000 --seed 0
./scripts/research_baseline/train_baseline.sh --num-envs 512 --max-iterations 1000 --seed 0
```

Visible ducks stay independent:

```bash
./scripts/research_baseline/train_live.sh --experiment B --task standup --num-envs 100 --display-envs 16 --max-iterations 10000 --seed 0
```

### Live visualization

```bash
./scripts/research_baseline/train_live.sh --experiment A --task velstand --num-envs 8 --display-envs 4 --max-iterations 50 --seed 0
```

### Analytics dashboard

```bash
./scripts/start_ducklab.sh
# then open http://127.0.0.1:8080
```

### Frozen V1–V3

```bash
bash scripts/research/train.sh custom 64 5
bash scripts/research_v2/train.sh Balance --agent.max_iterations 5
bash scripts/research_v3/train.sh Motion --agent.max_iterations 5
```

### Evaluate trained models

```bash
./scripts/research_baseline/eval_pretrained.sh pretrained/velstand.onnx
./scripts/research_baseline/eval_pretrained.sh pretrained/alpha_stand.onnx --task standup
./scripts/research_baseline/eval_checkpoint.sh logs/rsl_rl/rb_B_standup/2026-12-27_10-14-16/model_1508.pt --task standup
```

A short verification eval of `pretrained/alpha_stand.onnx` on 27 December 2026, 4 envs × 40 steps, recorded `standing_frac_final = 1.0`, median height 0.115 m, and 2 genuine recoveries. That short rollout is a command check, not a replacement for the longer evaluation in [`RESEARCH_RESULTS.md`](RESEARCH_RESULTS.md).

### Resume from checkpoints

```bash
./scripts/research_baseline/resume.sh logs/rsl_rl/rb_B_standup/2026-12-27_10-14-16/model_1500.pt \
  --experiment B --task standup --num-envs 32 --max-iterations 10000
```

Resume continues the loaded iteration. It is not a warm start.

Original mjlab resume remains:

```bash
uv run train Mjlab-StandUp-Flat-MicroDuck --agent.load-checkpoint model_XXXX.pt --agent.resume True
```

### Training demonstration video

The original StandUp training recording is stored at [`assets/videos/training-demo.mp4`](assets/videos/training-demo.mp4). GitHub Markdown cannot always play MP4 inline, so the falling GIF above is the preview.

Official pretrained VelStand evaluation render: [`assets/videos/pretrained-velstand-eval.mp4`](assets/videos/pretrained-velstand-eval.mp4).

**Pending media.** `assets/gifs/parallel-training.gif` was not captured. This Wayland session blocked live-window recording, and a still screenshot is not a substitute for an animated population GIF. The population still is in `assets/screenshots/population-training.png`.

### Troubleshooting

| Symptom | What to check |
|---|---|
| `uv run train` starts the wrong program | Use this repo’s environment; the `train` console script is intentionally provided here |
| CUDA device count 0 on ARM | Use the repo’s aarch64 torch CUDA routing; see `AGENTS.md` |
| GPU out of memory | Lower `--num-envs`; 4096 is the cluster default |
| Live window missing decorations | `train_live.sh` selects the X11 GLFW backend |
| Dashboard metrics `unavailable` | Older runs lack DuckLab physical snapshots |
| Reward up, robot down | Read standing fraction, height, tilt, recoveries, and ALI |
| Resume jumped curricula | Cross-task loads need `MICRODUCK_WARM_START=1` |
| ONNX works in play, fails on robot | Export with `scripts/export.py` so the normalizer is baked in |

---

## Experimental results

All numbers below were read from local TensorBoard events, `research_metrics.json`, DuckLab CSV files, or evaluation JSON. They are **not** a completed multi-seed study.

<p align="center">
  <img src="assets/graphs/reward-progression.png" alt="Mean reward curves from TensorBoard" width="92%" />
</p>
<p align="center"><em>Mean reward from TensorBoard. V2 Balance reached 53.64 while its success term stayed 0. Reward scale also differs across tasks.</em></p>

<p align="center">
  <img src="assets/graphs/training-throughput.png" alt="Training throughput from TensorBoard" width="92%" />
</p>
<p align="center"><em>Throughput from <code>Perf/total_fps</code>. Live-capable Experiment B StandUp ran near 400–800 steps/s. Headless V2 Balance exceeded 7000 steps/s.</em></p>

### Mean reward, losses, and throughput

| Run | Last iteration | Mean reward first → last | Value loss last | Entropy last | FPS last |
|---|---:|---|---:|---:|---:|
| Original StandUp `2026-12-25_19-48-49` | 1345 | −0.104 → 34.451 | 0.0165 | 1.861 | 1121 |
| V1 FiveStar `2026-12-25_16-18-53` | 499 | 1.229 → 16.991 | 0.0711 | 17.969 | 6289 |
| V2 Balance `2026-12-25_16-41-00` | 999 | 2.079 → 53.645 | 0.0110 | 16.988 | 7324 |
| V3 Motion `2026-12-25_19-17-33` | 1407 | −7.523 → 11.555 | 0.2506 | 14.177 | 4484 |
| Baseline A VelStand `2026-12-27_09-53-19` | 244 | 0.063 → 21.275 | 0.2550 | 21.834 | 2826 |
| Experiment B StandUp `2026-12-27_10-14-16` | 1508 | −9.432 → 7.256 | 0.0150 | 7.961 | 560 |
| Experiment B StandUp `2026-12-27_10-13-42` | 1149 | −9.302 → 3.822 | 0.0213 | 12.699 | 444 |

Surrogate loss stayed near −0.01 to −0.05 on these runs. Entropy fell on StandUp runs and stayed high on the short VelStand A run.

### Standing reward versus standing success

| Run | `standing_composite` last | Independent standing fraction | 3 s hold ever | Height mean | Tilt mean |
|---|---:|---:|---:|---:|---:|
| Original StandUp `19-48-49` | 1.591 | not logged in research metrics | not logged | not logged | not logged |
| V2 Balance | 1.418 | V2 success term 0.000 | not logged | not logged | not logged |
| A VelStand `09-53-19` | n/a | 0.000 | 0.000 | 0.044 m | 75.2° |
| B StandUp `10-14-16` | 0.492 | 0.000 | 0.000 | 0.078 m | 52.8° |
| B StandUp `10-13-42` | 0.976 | 0.000 | 0.000 | 0.108 m | 28.7° |
| Live vis 100 | n/a | 0.010 last snapshot | 0.000 | 0.071 m | 50.2° |

Original StandUp reward and `standing_composite` rose substantially. Independent research standing metrics were **not** stored for that 25 December run, so this README does **not** claim that the original StandUp policy solved the 3 s stand test. The training video at step 32000 still shows a seated robot that later falls.

### Recovery, ALI, falls, and action penalties

| Run | Recoveries | Falls | ALI | `action_rate_l2` last |
|---|---:|---:|---:|---:|
| A VelStand `09-53-19` | 0 | 6300 | 0.000 | −0.263 |
| B StandUp `10-14-16` | 0 | 8148 | \(9.5\times 10^{-6}\) | −3.302 |
| B StandUp `10-13-42` | 6 | 7008 | \(2.3\times 10^{-6}\) | −4.879 |
| Live vis 100 | 0 | 1503 | 0.000 | n/a |

Six recovery events on `10-13-42` are logged. The last standing fraction on that run was still 0.0, and the 3 s hold was never achieved. Those six events are not a recovered standing policy.

### Pretrained evaluation, from `RESEARCH_RESULTS.md`

`pretrained/alpha_stand.onnx` on StandUp, 8 envs × 300 steps:

| Quantity | Value |
|---|---|
| Height mean / p50 | 0.1147 / 0.1159 m |
| Tilt mean / p50 | 2.65° / 1.04° |
| Standing criteria pass rate | 0.923 |
| 3 s hold ever | 1.0 |
| Genuine recoveries | 6 |
| ALI | 0.00083 |

`pretrained/velstand.onnx` keeps height near the stand envelope while walking, and fails the both-feet / low-speed stand test on most walking frames. That is expected: the standing detector is a stand test.

### GPU

| Sample | GPU util | VRAM used |
|---|---|---|
| Idle during documentation | 0% | 9 MiB / 6141 MiB |
| Live 32-env capture | sampled 0% between steps | 236 MiB |
| Launcher screenshot after capture | 0% | 327 MiB reported by the dashboard |

Long-run GPU utilization time series were **not** stored in the inspected TensorBoard files.

### How to read these results

- Mean reward can rise while the robot is fallen.
- Standing reward terms can rise while standing fraction stays 0.
- Official pretrained policies can stand.
- From-scratch DuckLab runs in the current logs have **not** demonstrated reliable standing or recovery.
- No treatment in A–E has been shown, with multi-seed statistics, to beat the original baseline.

---

## Limitations

- Current from-scratch logs are short relative to the 4000–6000 iteration budgets recommended for gait and recovery.
- Most research runs used seed 0 only.
- Independent physical CSV logs exist for later DuckLab runs; older runs lack them.
- V2 success reward stayed 0 for 1000 iterations.
- ALI near 0 on fallen runs means the robots were moving, not that laziness was solved.
- Live-window GIFs could not be recorded on this Wayland session.
- 256- and 512-env commands parse; they were not re-benchmarked for this README.
- Hardware deployment of a new research policy has not been done.
- The official Hub policies in `pretrained/` are 61-D / 14-action legacy files.

---

## Future research

Planned work, not completed results:

1. Multi-seed long training for experiments A–E with matched transition budgets.
2. Independent evaluation of every trained checkpoint under the original 8 s timeout.
3. Recovery-success and time-to-recovery curves with confidence intervals.
4. Ablation of fast reset versus shaping versus inactivity penalty.
5. Animated capture of the live population viewer on a session that allows window recording.
6. Comparison of 32 / 70 / 100 / 256 / 512 env throughput and VRAM on this GPU.
7. Hardware rehearsal with `scripts/infer_policy.py` after a research policy actually stands.

---

## Project status

| Feature | Status |
|---|---|
| Original Microduck training, play, export | Completed upstream |
| V1 / V2 / V3 experimental tasks | Completed as frozen prototypes |
| Research baseline A–F | Implemented |
| Independent physical metrics and ALI | Implemented |
| Live read-only viewer | Implemented |
| DuckLab dashboard and launcher | Implemented |
| Reliable from-scratch standing in current logs | Ongoing / not achieved |
| Multi-seed treatment study | Planned |
| Parallel-training GIF | Pending capture |
| Successful from-scratch recovery GIF | Pending |
| Paper submission | Not published |

---

## References

1. Schulman, J. et al. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.  
2. Schulman, J. et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* arXiv:1506.02438, 2015.  
3. Ng, A. Y., Harada, D., Russell, S. *Policy Invariance Under Reward Transformations.* ICML 1999.  
4. Rudin, N. et al. *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.* arXiv:2109.11978, 2021.  
5. Todorov, E., Erez, T., Tassa, Y. *MuJoCo: A physics engine for model-based control.* IROS 2012.  
6. [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco)  
7. [mujocolab/mjlab](https://github.com/mujocolab/mjlab)  
8. [leggedrobotics/rsl_rl](https://github.com/leggedrobotics/rsl_rl)  
9. [leggedrobotics/legged_gym](https://github.com/leggedrobotics/legged_gym)  
10. [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)  
11. [pollen-robotics/microduck](https://github.com/pollen-robotics/microduck)  
12. [Rhoban/bam](https://github.com/Rhoban/bam)

Additional local notes: [`RESEARCH_ANALYSIS.md`](RESEARCH_ANALYSIS.md), [`SOURCE_COMPARISON.md`](SOURCE_COMPARISON.md), [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md), [`docs/ducklab.md`](docs/ducklab.md).

---

## License and attribution

This repository is derived from [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl).

- Code: Apache License 2.0. See [`LICENSE`](LICENSE).
- 3D meshes: CC BY-NC-SA 4.0, copyright Pollen Robotics. See [`LICENSE-MODELS.md`](LICENSE-MODELS.md).
- Please credit Pollen Robotics and the upstream Microduck, mjlab, MuJoCo, rsl_rl, and BAM projects.

The original Microduck README is preserved in [`README_MICRODUCK.md`](README_MICRODUCK.md). The earlier backup [`README_UPSTREAM.md`](README_UPSTREAM.md) was not overwritten.

---

## Citation

This research project has **not** been published as a paper. The following is a proposed citation for the software and notes:

```bibtex
@misc{ducklab2026lazyduck,
  title        = {The Lazy Duck Problem: Investigating and Mitigating Behavioral Stagnation in Deep Reinforcement Learning},
  author       = {DuckLab contributors},
  year         = {2026},
  howpublished = {Research software repository},
  note         = {Unpublished project documentation. Built on pollen-robotics/microduck_rl.}
}
```

If you use the upstream Microduck training stack, cite Pollen Robotics and the mjlab / rsl_rl / MuJoCo projects as well.
