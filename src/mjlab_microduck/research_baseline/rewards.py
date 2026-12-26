"""Experimental reward terms. Disabled on the baseline.

Potential shaping uses Ng, Harada, Russell (ICML 1999):
    F(s, s') = γ Φ(s') − Φ(s)
with Φ(terminal) = 0. Original VelStand already contains two
potential-style terms (Δcos tilt, Δ min(z, ceiling)) that omit γ.
"""

from __future__ import annotations

import math

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.research_baseline.constants import (
    SHAPING_GAMMA,
    STAND_HEIGHT_M,
)
from mjlab_microduck.research_baseline.metrics import unsuccessful_inactive_mask

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot", body_names=("trunk_base",))
_POT_ATTR = "_rb_recovery_potential_prev"


def recovery_potential(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG) -> torch.Tensor:
    """Bounded Φ(s) ∈ [0, 1]: height progress × uprightness."""
    asset = env.scene[asset_cfg.name]
    z = torch.nan_to_num(
        asset.data.root_link_pos_w[:, 2] - env.scene.terrain.env_origins[:, 2], nan=0.0
    )
    quat = asset.data.root_link_quat_w
    cos_tilt = (1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)).clamp(0.0, 1.0)
    height = (z / STAND_HEIGHT_M).clamp(0.0, 1.0)
    return height * cos_tilt


def potential_based_recovery(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    gamma: float = SHAPING_GAMMA,
) -> torch.Tensor:
    """F = γ Φ(s') − Φ(s). Fresh/reset frames contribute 0 this step.

    Terminal handling: when an env just reset, Φ_prev is set to the new
    state's potential so the first post-reset step does not pay a jump
    from the previous episode. Φ is not forced to 0 at timeout; timeouts
    bootstrap in PPO via time_outs (Rudin et al. / rsl_rl).
    """
    phi = recovery_potential(env, asset_cfg)
    prev = getattr(env, _POT_ATTR, None)
    if prev is None or prev.shape != phi.shape:
        prev = phi.clone()
    fresh = env.episode_length_buf <= 1
    prev = prev.clone()
    prev[fresh] = phi[fresh]
    shaping = gamma * phi - prev
    setattr(env, _POT_ATTR, phi.clone())
    return shaping


def unsuccessful_inactivity_penalty(env: ManagerBasedRlEnv, walking: bool = False) -> torch.Tensor:
    """Returns 1 on unsuccessful inactive frames. Weight must be negative."""
    return unsuccessful_inactive_mask(env, walking).float()
