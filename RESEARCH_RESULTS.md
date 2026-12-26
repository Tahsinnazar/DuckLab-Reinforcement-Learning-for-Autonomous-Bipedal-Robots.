# Research results

All numbers below were measured on 2026-12-26 on the RTX 4050 laptop.
They are smoke tests and short evaluations, **not** a completed multi-seed
training study. No claim is made that fast reset, shaping, or inactivity
rewards improve learning.

## Software checks

- `uv run python -m py_compile src/mjlab_microduck/research_baseline/*.py` — ok
- `uv run --with pytest pytest tests/test_research_baseline.py` — **11 passed**

The CPU tests lock: original timeout 8.0 s, StandUp has no `fallen_too_long`,
baseline A adds no experimental rewards, B changes only the wrapper timeout,
eval mode restores 8.0 s, C/D add only their own term, from-scratch VelStand
sets `bc_cfg is None`, the isolated timer is per-env, and the recovery
potential stays in \([0,1]\).

## GPU smokes (64 envs × 5 iterations, seed 0, 7680 transitions)

| Run | standing_frac last | recoveries | falls | resets | ALI | notes |
|---|---|---|---|---|---|---|
| A VelStand | 0.0 | 0 | 210 | 196 | 0.0 | original 8 s timeout |
| B VelStand 0.5 s | 0.0 | 0 | 200 | 193 | 0.0 | see timeout note |
| C VelStand | 0.0 | 0 | 211 | 197 | 0.0 | `rb_potential_recovery` logged |
| D VelStand | 0.0 | 0 | 204 | 193 | 0.0 | inactivity term registered |
| A StandUp | 0.0 | 0 | 73 | 0 | 0.0 | 6 s episodes; last height 0.044 m |

Headless throughput after warmup was about 1700–1800 steps/s at 64 envs.

Five iterations are far too short for standing or recovery. Last-step
`standing_frac = 0` is the expected untrained outcome, not a treatment
comparison.

**Fast-reset note.** An earlier B smoke, before metrics were moved to the
pre-reset state, logged non-zero `Episode_Termination/fallen_too_long`.
The repeated 5-iteration B smoke after that fix logged
`fallen_too_long: 0.0` on every iteration. From-scratch VelStand still has
`fell_over` at 70° until iteration 500, and mean episode length in these
smokes was about 0.38 s, so a 0.5 s fallen timer often never gets the
chance to fire. Longer runs are required before interpreting B.

## Pretrained evaluation (experiment F)

Metrics were recorded on the terminal state before reset. Original 8 s
timeout. Seed 0.

### `pretrained/alpha_stand.onnx` on StandUp, 8 envs × 300 steps

| Quantity | Value |
|---|---|
| height mean / p50 | 0.1147 / 0.1159 m |
| tilt mean / p50 | 2.65° / 1.04° |
| standing criteria pass rate | 0.923 |
| height / tilt / feet / vel / joint pass rates | 0.976 / 0.978 / 0.955 / 0.931 / 0.967 |
| standing_frac_final | 1.0 |
| held_stand_ever_frac | 1.0 |
| stand_hold_s_max | 5.92 s |
| genuine recoveries | 6 |
| ALI | 0.00083 |

The proposed standing thresholds are consistent with the official stand
policy: median height is 0.116 m, median tilt is about 1°, both feet are
usually down, and the 3 s hold is achieved.

### `pretrained/velstand.onnx` on VelStand, 8 envs × 250 steps

| Quantity | Value |
|---|---|
| height mean / p50 | 0.1121 / 0.1159 m |
| tilt mean / p50 | 16.98° / 4.17° |
| standing criteria pass rate | 0.123 |
| feet_ok pass rate | 0.179 |
| vel_ok pass rate | 0.252 |
| stand_hold_s_max | 1.52 s |
| held_stand_ever_frac | 0.0 |
| genuine recoveries | 1 |
| ALI | 0.029 |

The walking policy keeps height and tilt near the stand envelope, but the
both-feet and low-speed standing test fails on most walking frames. That is
expected: the standing detector is a stand test, not a walk test. The 3 s
hold was not reached in this 5 s rollout.

### Untrained smoke checkpoint `smoke_A_velstand/model_4.pt`, 8 envs × 100 steps

| Quantity | Value |
|---|---|
| height p50 | 0.1143 m |
| tilt p50 | 13.74° |
| standing criteria pass rate | 0.433 |
| stand_hold_s_max | 0.90 s |
| held_stand_ever_frac | 0.0 |
| last-step fallen_frac | 1.0 |
| recoveries | 0 |
| ALI | 0.455 |

The 5-iteration policy starts near the spawn stand, then falls and stays
down. Instantaneous standing frames at the beginning of the episode are
**not** a 3 s hold and are **not** recovery.

## Resume

`resume --resume logs/research_baseline/smoke_A_velstand/model_4.pt
--num-envs 16 --max-iterations 1` loaded the checkpoint and ran iteration 4
(`current_learning_iteration` continued). Log: `logs/research_baseline/resume_A`.

## Live dashboard

`train-live` with 8 envs, 2 iterations, 4 displayed robots:

- GLFW window opened
- PPO updated the live networks (`entropy` ≈ 21.28 → 21.28, surrogate and
  value losses changed between iterations)
- throughput ≈ 76–96 steps/s with rendering
- exit code 0 after the shutdown fix
- log: `logs/research_baseline/smoke_live4`

This verifies that the viewer can observe live training states. It does not
verify long-run learning.

## Not done

- Multi-seed long training for A–E
- Target-performance transition counts
- Treatment-effect statistics
- Hardware deployment

Those remain future experimental work. The implementation and smoke
evidence above are the current results.
