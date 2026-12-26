"""Isolated fallen-timer termination.

The original ``fallen_too_long`` lives in ``tasks/mdp.py`` and stores its
timer on ``env._fallen_timer_s``. This copy uses a distinct buffer so a
research wrapper cannot collide with the original term if both were ever
present. Each environment has its own timer; resets clear it.
"""

from __future__ import annotations

import math

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.research_baseline.constants import FALLEN_TILT_DEG, FALLEN_Z_M

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")
_TIMER_ATTR = "_rb_fallen_timer_s"


def _fallen_mask(env: ManagerBasedRlEnv, asset, gate_z_below: float, gate_tilt_above_deg: float) -> torch.Tensor:
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
    fallen = (z < gate_z_below) | (cos_tilt < math.cos(math.radians(gate_tilt_above_deg)))
    return fallen


def isolated_fallen_too_long(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gate_z_below: float = FALLEN_Z_M,
    gate_tilt_above_deg: float = FALLEN_TILT_DEG,
    max_duration_s: float = 8.0,
) -> torch.Tensor:
    """Terminate envs continuously fallen for ``max_duration_s``.

    Timer update matches the original: increment while fallen, zero when
    upright. Fresh episodes (``episode_length_buf <= 1``) start at 0 so a
    reset cannot inherit the previous episode's fallen time.
    """
    asset = env.scene[asset_cfg.name]
    fallen = _fallen_mask(env, asset, gate_z_below, gate_tilt_above_deg)
    timer = getattr(env, _TIMER_ATTR, None)
    if timer is None or timer.shape[0] != env.num_envs:
        timer = torch.zeros(env.num_envs, device=env.device)
        setattr(env, _TIMER_ATTR, timer)
    timer = timer.clone()
    timer[env.episode_length_buf <= 1] = 0.0
    timer = torch.where(fallen, timer + env.step_dt, torch.zeros_like(timer))
    setattr(env, _TIMER_ATTR, timer)
    return timer >= max_duration_s


def clear_fallen_timer(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None = None) -> None:
    timer = getattr(env, _TIMER_ATTR, None)
    if timer is None:
        return
    if env_ids is None:
        timer.zero_()
    else:
        timer[env_ids] = 0.0
