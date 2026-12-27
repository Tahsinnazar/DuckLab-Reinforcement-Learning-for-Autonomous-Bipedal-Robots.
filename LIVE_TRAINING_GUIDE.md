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
4. Camera motion and rendering run on the viewer thread, independent of PPO.

Headless training is the default. Closing the dashboard window during a live
run requests a stop; the trainer then saves a checkpoint. After training
completes, crashes, or is stopped, the viewer stays open on the last real
snapshot until the window is closed.

A currently running original `uv run train` process cannot be attached
safely. Save or keep its checkpoint and resume with the research trainer.

## Launch

```bash
cd /home/fast/Desktop/FIP/microduck_rl
./scripts/research_baseline/train_live.sh --experiment B --task standup \
  --num-envs 32 --display-envs 32 --max-iterations 10000 --seed 0
```

`--live` is implied by `train-live`. `MUJOCO_GL=glfw` is set automatically
when the dashboard is requested. If `--max-iterations` is omitted, normal
training uses **10000**. `--smoke` still uses 5.

The same command works with `--num-envs 70` or `--num-envs 100`. Visible
ducks stay independent of the training count and are clamped only to the
live environment count.

The viewer uses the X11 GLFW library so the window has a title bar and a
maximize button. It opens maximized. Press **M** to maximize again. Ducks
are drawn on a compact visual grid; their physical training origins stay
unchanged.

The DuckLab launcher is:

```bash
./scripts/start_launcher.sh
```

## Controls

| Input | Action |
|---|---|
| W / A / S / D | move camera forward / left / back / right |
| Q / E | move camera down / up |
| Shift | faster camera movement |
| Mouse drag | rotate |
| Scroll wheel | zoom |
| Left click | select and follow that duck |
| F | focus / close-up on the selected duck |
| N / B | next / previous duck |
| G | entire population view |
| R | reset camera |
| 1 | close-up mode |
| 2 | third-person mode |
| 3 | top-down mode |
| 4 | population mode |
| P | pause / resume training |
| M | maximize the window |
| Esc | stop training and save |

The overlay shows training status, selected duck ID, camera mode, iteration,
transitions, FPS, elapsed time, ETA, GPU memory, height, tilt, standing hold,
ALI, standing fraction, recoveries, falls, resets, and episode time.

## Checkpoints and lifecycle

Checkpoints are written every 250 iterations and again on graceful
interruption. Unexpected crashes write `crash.log` in the run directory and
record the reason in `ducklab/lifecycle.json`.

Pause and resume from DuckLab send `SIGUSR1` / `SIGUSR2` to the live trainer.
Stop sends `SIGINT`.

## Resume after interrupt

```bash
./scripts/research_baseline/resume.sh logs/rsl_rl/rb_B_standup/<run>/model_250.pt \
  --experiment B --task standup --num-envs 32 --max-iterations 10000
```

Resume continues the loaded iteration. It is not a warm start.

## Limits

- Extra robots are drawn as render-only geoms from copied `qpos`.
- Reward components are printed in the trainer log every iteration; the
  overlay prioritizes the physical metrics.
- Live mode calls `os._exit(0)` after the viewer is closed because GLFW/CUDA
  teardown hung or aborted on this Wayland session after training finished.
