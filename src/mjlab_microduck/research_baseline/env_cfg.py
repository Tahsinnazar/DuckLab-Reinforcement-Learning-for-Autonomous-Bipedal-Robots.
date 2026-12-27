"""Experiment factories. Original make_* functions are called, then copied.

Baseline A does not enable new shaping or inactivity rewards.
From-scratch VelStand disables expert BC and warm-start so training does
not require a private W&B teacher checkpoint.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.research_baseline import rewards as rb_rewards
from mjlab_microduck.research_baseline.constants import (
    DEFAULT_FAST_RESET_S,
    FALLEN_TILT_DEG,
    FALLEN_Z_M,
    INACTIVITY_PENALTY_WEIGHT,
    ORIGINAL_FALLEN_TIMEOUT_S,
    RECOVERY_TIMEOUT_S,
    SHAPING_WEIGHT,
)
from mjlab_microduck.research_baseline.terminations import isolated_fallen_too_long
from mjlab_microduck.tasks.microduck_standup_env_cfg import (
    MicroduckStandUpRlCfg,
    make_microduck_standup_env_cfg,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import (
    MicroduckVelStandRlCfg,
    make_microduck_velstand_env_cfg,
)

EXPERIMENTS = ("A", "B", "C", "D", "E", "F")


def _from_scratch_velstand(play: bool = False, rough: bool = False) -> ManagerBasedRlEnvCfg:
    """Original VelStand physics/rewards, from-scratch schedule, no teachers."""
    import mjlab_microduck.tasks.microduck_velstand_env_cfg as vs

    saved = (vs.WARM_START, vs.ENABLE_EXPERT_BC)
    try:
        vs.WARM_START = False
        vs.ENABLE_EXPERT_BC = False
        cfg = make_microduck_velstand_env_cfg(play=play, rough=rough)
    finally:
        vs.WARM_START, vs.ENABLE_EXPERT_BC = saved
    return cfg


def _rl_cfg_for(task: str, from_scratch: bool) -> Any:
    if task == "standup":
        rl = deepcopy(MicroduckStandUpRlCfg)
        rl.experiment_name = "research_baseline_standup"
        rl.run_name = "research_baseline_standup"
        return rl
    rl = deepcopy(MicroduckVelStandRlCfg)
    if from_scratch:
        rl.algorithm.bc_cfg = None
        # PpoWithExpertBcCfg with bc_cfg None still constructs; class stays.
    rl.experiment_name = "research_baseline_velstand"
    rl.run_name = "research_baseline_velstand"
    return rl


def _apply_fast_reset(cfg: ManagerBasedRlEnvCfg, timeout_s: float) -> None:
    cfg.terminations["fallen_too_long"] = TerminationTermCfg(
        func=isolated_fallen_too_long,
        time_out=False,
        params={
            "gate_z_below": FALLEN_Z_M,
            "gate_tilt_above_deg": FALLEN_TILT_DEG,
            "max_duration_s": float(timeout_s),
        },
    )


def _apply_shaping(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.rewards["rb_potential_recovery"] = RewardTermCfg(
        func=rb_rewards.potential_based_recovery,
        weight=SHAPING_WEIGHT,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
    )


def _apply_inactivity(cfg: ManagerBasedRlEnvCfg, walking: bool) -> None:
    cfg.rewards["rb_unsuccessful_inactivity"] = RewardTermCfg(
        func=rb_rewards.unsuccessful_inactivity_penalty,
        weight=INACTIVITY_PENALTY_WEIGHT,
        params={"walking": walking},
    )


def make_experiment_cfgs(
    experiment: str,
    task: str = "velstand",
    play: bool = False,
    rough: bool = False,
    fallen_timeout_s: float | None = None,
    recovery_mode: bool = False,
    from_scratch: bool = True,
    eval_mode: bool = False,
) -> tuple[ManagerBasedRlEnvCfg, Any]:
    """Return (env_cfg, rl_cfg) for experiments A–F.

    Evaluation always uses the original timeout so fast-reset cannot mask
    failed recoveries.
    """
    experiment = experiment.upper()
    if experiment not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {experiment}")
    task = task.lower()
    walking = task == "velstand"

    if experiment == "F":
        play = True
        eval_mode = True

    if task == "standup":
        cfg = make_microduck_standup_env_cfg(play=play, rough=rough)
    elif task == "velstand":
        if from_scratch:
            cfg = _from_scratch_velstand(play=play, rough=rough)
        else:
            cfg = make_microduck_velstand_env_cfg(play=play, rough=rough)
    else:
        raise ValueError(f"unknown task {task}")

    rl = _rl_cfg_for(task, from_scratch=from_scratch)
    rl.experiment_name = f"rb_{experiment}_{task}"
    rl.run_name = rl.experiment_name

    timeout = ORIGINAL_FALLEN_TIMEOUT_S if fallen_timeout_s is None else float(fallen_timeout_s)
    if recovery_mode and fallen_timeout_s is None:
        timeout = RECOVERY_TIMEOUT_S

    if eval_mode or experiment in ("A", "F"):
        # Keep original terminations. StandUp has no fallen_too_long.
        pass
    elif experiment == "B":
        _apply_fast_reset(cfg, timeout if fallen_timeout_s is not None else DEFAULT_FAST_RESET_S)
    elif experiment == "C":
        _apply_shaping(cfg)
    elif experiment == "D":
        _apply_inactivity(cfg, walking=walking)
    elif experiment == "E":
        _apply_fast_reset(cfg, timeout if fallen_timeout_s is not None else DEFAULT_FAST_RESET_S)
        _apply_shaping(cfg)
        _apply_inactivity(cfg, walking=walking)

    if eval_mode:
        # Common independent eval: original timeout, no experimental rewards.
        if "rb_potential_recovery" in cfg.rewards:
            del cfg.rewards["rb_potential_recovery"]
        if "rb_unsuccessful_inactivity" in cfg.rewards:
            del cfg.rewards["rb_unsuccessful_inactivity"]
        if walking and "fallen_too_long" in cfg.terminations:
            cfg.terminations["fallen_too_long"].params["max_duration_s"] = ORIGINAL_FALLEN_TIMEOUT_S
            cfg.terminations["fallen_too_long"].func = isolated_fallen_too_long

    return cfg, rl
