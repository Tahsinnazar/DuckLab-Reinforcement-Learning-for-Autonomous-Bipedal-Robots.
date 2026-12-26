# Experiment protocol

## Treatments

| ID | Configuration | Training timeout | Extra rewards |
|---|---|---|---|
| A | Original Microduck VelStand / StandUp, from scratch | original (VelStand 8 s) | none |
| B | Fast-reset termination only | default 0.5 s; also 0.2 / 1 / 2 / 8 | none |
| C | Potential-based shaping only | original | `rb_potential_recovery` |
| D | Inactivity-aware reward only | original | `rb_unsuccessful_inactivity` |
| E | Combined, **after** A–D are evaluated | fast-reset + original eval | both |
| F | Official pretrained ONNX evaluation | original | none |

`--recovery-mode` forces the 8 s window so a fallen robot has time to get up.
Physics timestep 0.005 s and 50 Hz control are unchanged.

## Shared settings

- Seeds for the initial comparison: 0, 1, 2. Increase for final validation.
- PPO: original VelStand / StandUp runner cfgs (clip 0.2, γ 0.99, λ 0.95, …).
- From-scratch A–E: `WARM_START` and expert BC disabled. No private wandb
  teacher is required.
- Optional pretrained init is a separate run (`--pretrained-init`).
- Laptop env count: 64 for smoke, 256 default train. 4096 is the cluster
  default and is not appropriate for 6 GiB VRAM.
- Transition budget must be matched across A–E for a given comparison.

## Evaluation

All trained policies are evaluated in experiment F's environment:

- original 8 s VelStand timeout
- no fast-reset
- no experimental rewards
- metrics recorded on the **terminal** state before reset
- reset-to-stand is never counted as recovery
- genuine recovery = fallen → standing inside one episode

Do not use training reward as evidence of standing.

## Metrics

- standing success rate (instantaneous physical criteria)
- 3 s hold (`held_stand_ever_frac`, `stand_hold_s_max`)
- recovery success count and time to first genuine recovery
- transitions / wall-clock to a target standing or recovery rate
- ALI and ALI | unsuccessful
- fall frequency, reset frequency
- policy entropy (from the PPO log)
- reward-component distributions
- energy proxies available in the logs (torque-rate, action-rate)
- throughput (steps per second)

Report mean and spread across seeds. A single successful run is not a result.

## Commands

```bash
# A. baseline
./scripts/research_baseline/train_baseline.sh --smoke
./scripts/research_baseline/train_baseline.sh --num-envs 256 --max-iterations 1000 --seed 0

# B. fast reset
./scripts/research_baseline/train_fast_reset.sh --fallen-timeout 0.5 --seed 0
uv run python -m mjlab_microduck.research_baseline train --experiment B --fallen-timeout 0.2
uv run python -m mjlab_microduck.research_baseline train --experiment B --recovery-mode

# C / D / E
uv run python -m mjlab_microduck.research_baseline train --experiment C --seed 0
uv run python -m mjlab_microduck.research_baseline train --experiment D --seed 0
uv run python -m mjlab_microduck.research_baseline train --experiment E --seed 0

# live dashboard
./scripts/research_baseline/train_live.sh --experiment A --num-envs 8 --display-envs 4

# F. pretrained
./scripts/research_baseline/eval_pretrained.sh pretrained/velstand.onnx
uv run python -m mjlab_microduck.research_baseline eval-pretrained \
  --onnx pretrained/alpha_stand.onnx --task standup

# independent checkpoint eval
./scripts/research_baseline/eval_checkpoint.sh logs/research_baseline/<run>/model_XXXX.pt

# resume
./scripts/research_baseline/resume.sh logs/research_baseline/<run>/model_XXXX.pt --max-iterations 10

# compare
./scripts/research_baseline/compare.sh logs/research_baseline/run0/research_metrics.json \
  logs/research_baseline/run1/research_metrics.json
```

Smoke first: `--smoke` is 64 envs × 5 iterations.

## What this protocol does **not** claim

Five-iteration smokes only show that the configs build, step, and log.
They do not show faster learning, recovered standing, or a treatment effect.
Long multi-seed runs have not been completed in this checkpoint of the work.
