"""Research constants. Thresholds are provisional until validated."""

from __future__ import annotations

# Original VelStand active timeout (microduck_velstand_env_cfg.py:521).
ORIGINAL_FALLEN_TIMEOUT_S = 8.0
FAST_RESET_TIMEOUTS_S = (0.2, 0.5, 1.0, 2.0, ORIGINAL_FALLEN_TIMEOUT_S)
DEFAULT_FAST_RESET_S = 0.5
# Recovery-specific training keeps a window long enough to physically get up.
RECOVERY_TIMEOUT_S = 8.0

# Fallen gate used by original fallen_too_long (velstand TERM_GATE_*).
FALLEN_Z_M = 0.08
FALLEN_TILT_DEG = 40.0

# Proposed standing criteria (Phase 5). Validate against pretrained policy.
STAND_HEIGHT_M = 0.115
STAND_HEIGHT_TOL_M = 0.025  # 0.090–0.140 m band around 0.115
STAND_TILT_DEG = 15.0
STAND_LIN_VEL_MAX = 0.15  # m/s, body frame xy + |z|
STAND_ANG_VEL_MAX = 0.80  # rad/s
STAND_JOINT_SPEED_MAX = 1.50  # rad/s mean |qdot| over servos
STAND_HOLD_S = 3.0
# Official standup STAND_Z (microduck_standup_env_cfg.py:94).
OFFICIAL_STAND_Z = 0.115

# Inactivity classification (observational ALI).
INACTIVE_LIN_VEL = 0.025
INACTIVE_JOINT_SPEED = 0.35
ZERO_CMD_LIN = 0.05
ZERO_CMD_YAW = 0.10

# Potential shaping (Ng et al.). Original already has Δcos and Δz terms.
SHAPING_GAMMA = 0.99
SHAPING_WEIGHT = 1.0

# Inactivity treatment (NOT used in baseline A).
INACTIVITY_PENALTY_WEIGHT = -0.5

NUM_STEPS_PER_ENV = 24
CONTROL_DT = 0.02  # physics 0.005 * decimation 4
PHYSICS_DT = 0.005
DECIMATION = 4

DEFAULT_SMOKE_ENVS = 64
DEFAULT_SMOKE_ITERS = 5
# RTX 4050 6 GB: 4096 envs is the cluster default, not this laptop.
DEFAULT_TRAIN_ENVS = 256
DEFAULT_MAX_ITERATIONS = 10_000
CHECKPOINT_INTERVAL = 250
DEFAULT_SEEDS = (0, 1, 2)
