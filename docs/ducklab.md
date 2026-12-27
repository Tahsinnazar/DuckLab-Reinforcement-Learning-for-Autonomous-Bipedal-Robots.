# DuckLab

DuckLab is a local research analytics dashboard for Microduck training. It
reads TensorBoard events, optional W&B folders, independent physical logs,
and hardware counters. It does not replace PPO, rewards, physics, or the
native MuJoCo viewer.

## Training launcher

```bash
./scripts/start_launcher.sh
```

The launcher page starts the real `research_baseline` trainer. Training duck
count and visible duck count are independent. Visible counts are no longer
limited to 1/4/8. The native MuJoCo viewer remains a read-only observer and
reframes the camera from the visible grid.

## Start the dashboard

```bash
cd /home/fast/Desktop/FIP/microduck_rl
./scripts/start_ducklab.sh
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080).

The dashboard process stays on CPU. It does not allocate training VRAM.

## Monitor existing runs

Historical runs under `logs/` are discovered automatically. Select a run in
the header. Pages that need independent physical time series mark those
metrics `unavailable` when a run only stored TensorBoard scalars or a final
`research_metrics.json`.

## Start live training with DuckLab logging

The native viewer is unchanged:

```bash
./scripts/research_baseline/train_live.sh --experiment A --task velstand \
  --num-envs 8 --max-iterations 50 --display-envs 4 --seed 0
```

Headless training also writes DuckLab snapshots at about 1 Hz:

```bash
./scripts/research_baseline/train_baseline.sh --num-envs 64 --max-iterations 5 --seed 0
```

Per-duck height, tilt, standing duration, fallen timer, and recovery state
come from the training environments. DuckLab never steps a second simulator.

## Evaluate a checkpoint

```bash
./scripts/research_baseline/eval_checkpoint.sh logs/research_baseline/<run>/model_XXXX.pt
./scripts/research_baseline/eval_pretrained.sh pretrained/velstand.onnx
```

## Optional online W&B

Default training remains offline/local. To restore online W&B with the
already authenticated account:

```bash
DUCKLAB_WANDB_ONLINE=1 ./scripts/research_baseline/train_baseline.sh --smoke
```

Credentials are not printed. Local dashboard use does not require internet.

## Pages

1. Overview
2. Live Training
3. Learning Analytics
4. Physical Intelligence
5. Recovery Intelligence
6. Artificial Laziness
7. Hardware Monitor
8. Research Experiments

A reset into a standing pose is not counted as recovery. Recovery latency is
measured from the fall event. Successful stationary standing is not laziness.
Reward exploitation warnings are hypotheses.

## Verified on 2026-12-27

- `uv run --with pytest pytest tests/test_ducklab.py tests/test_research_baseline.py` — 18 passed
- Dashboard served at `http://127.0.0.1:8080`
- All eight pages loaded against real logs, including `logs/rsl_rl/rb_A_velstand/2026-12-27_09-53-19` and the live `rb_B_standup/2026-12-27_10-14-16` run
- Historical physical snapshot for A VelStand: standing fraction 0.0, height 0.044 m, tilt 75.2°, recoveries 0, resets 5981
- Missing series (joint speed, fall-referenced recovery latency, per-duck live state for trainers started before DuckLab logging) were shown as `unavailable`
- DuckLab process used no GPU memory. Training PIDs remained the only CUDA processes. Cached overview polls were about 22–32 ms. Instantaneous dashboard CPU was 0% between polls.

A full training-throughput A/B was not run in this session because two `train-live` jobs were already using the RTX 4050. Restart those jobs after this change to publish per-duck DuckLab snapshots.

## Export

```bash
curl -L "http://127.0.0.1:8080/api/export?run_id=logs/rsl_rl/rb_A_velstand/2026-12-27_09-53-19&fmt=csv"
curl -L "http://127.0.0.1:8080/api/export?run_id=logs/rsl_rl/rb_A_velstand/2026-12-27_09-53-19&fmt=json"
```
