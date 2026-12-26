# Live training guide

## Why a separate dashboard exists

mjlab `NativeMujocoViewer` and `ViserPlayViewer` both call `env.step` from
`BaseViewer._step_physics`. Attaching either viewer to the training
environments would advance physics a second time and desynchronize PPO.

The research dashboard is a **read-only observer**:

1. The trainer copies `qpos` / `qvel` for the selected environments into a
   `SnapshotHub` at most 20 Hz.
2. A passive MuJoCo viewer writes those arrays into CPU `MjData` and calls
   `mj_forward` for display only.
3. The viewer never writes actions, never resets, and never steps the Warp
   environment.

Headless training is the default. Closing the dashboard window requests a
stop; the trainer then saves a checkpoint.

A currently running original `uv run train` process cannot be attached
safely. Save or keep its checkpoint and resume with the research trainer.

## Launch

```bash
cd ~/Desktop/FIP/microduck_rl
./scripts/research_baseline/train_live.sh --experiment A --task velstand \
  --num-envs 8 --max-iterations 50 --display-envs 4 --seed 0
```

`--live` is implied by `train-live`. `MUJOCO_GL=glfw` is set automatically
when the dashboard is requested.

## Controls

Native MuJoCo mouse: orbit, pan, scroll-zoom.

| Key | Action |
|---|---|
| F | front camera |
| B | rear camera |
| G | side camera |
| T | top camera |
| C | toggle follow selected robot |
| Left / Right | select environment |
| 1 / 4 / 8 | draw 1, 4, or 8 robots |
| Q or Esc | stop training and save |

The overlay shows iteration, transitions, FPS, elapsed time, ETA, GPU
memory, height, tilt, standing hold, ALI, standing fraction, recoveries,
falls, resets, and episode time.

## Resume after interrupt

```bash
./scripts/research_baseline/resume.sh logs/research_baseline/<run>/model_N.pt \
  --experiment A --task velstand --num-envs 256 --max-iterations 100
```

Resume continues the loaded iteration. It is not a warm start.

## Verified smoke (2026-12-26)

`train-live --experiment A --num-envs 8 --max-iterations 2 --display-envs 4`
opened a GLFW window, ran two PPO iterations on the live Warp environments
(about 76–96 steps/s with rendering), wrote `model_0.pt` / `model_1.pt` and
`research_metrics.json`, and exited 0.

Headless 64-env smokes ran at about 1100–1800 steps/s. Rendering is
intentionally more expensive; keep `--num-envs` small when the dashboard is
open.

## Limits

- Extra robots are drawn as render-only geoms from copied `qpos`.
- Reward components are printed in the trainer log every iteration; the
  overlay prioritizes the physical metrics.
- Live mode calls `os._exit(0)` after a successful save because GLFW/CUDA
  teardown hung or aborted on this Wayland session after training finished.
