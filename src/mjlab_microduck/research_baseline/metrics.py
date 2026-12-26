"""Independent physical metrics. Observational: these are not rewards.

A reset into a standing pose is never counted as recovery. Recovery is a
fallen-to-standing transition inside one episode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from mjlab.envs import ManagerBasedRlEnv

from mjlab_microduck.layout import LEGS
from mjlab_microduck.research_baseline.constants import (
    FALLEN_TILT_DEG,
    FALLEN_Z_M,
    INACTIVE_JOINT_SPEED,
    INACTIVE_LIN_VEL,
    STAND_ANG_VEL_MAX,
    STAND_HEIGHT_M,
    STAND_HEIGHT_TOL_M,
    STAND_HOLD_S,
    STAND_JOINT_SPEED_MAX,
    STAND_LIN_VEL_MAX,
    STAND_TILT_DEG,
    ZERO_CMD_LIN,
    ZERO_CMD_YAW,
)
from mjlab_microduck.tasks.mdp import _servo_joint_pos, _servo_joint_vel


def _trunk_state(env: ManagerBasedRlEnv) -> dict[str, torch.Tensor]:
    asset = env.scene["robot"]
    origin_z = env.scene.terrain.env_origins[:, 2]
    z = torch.nan_to_num(asset.data.root_link_pos_w[:, 2] - origin_z, nan=0.0)
    quat = asset.data.root_link_quat_w
    cos_tilt = (1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)).clamp(-1.0, 1.0)
    tilt_deg = torch.rad2deg(torch.acos(cos_tilt))
    lin = torch.nan_to_num(asset.data.root_link_lin_vel_w, nan=0.0)
    ang = torch.nan_to_num(asset.data.root_link_ang_vel_w, nan=0.0)
    return {
        "z": z,
        "tilt_deg": tilt_deg,
        "cos_tilt": cos_tilt,
        "lin_speed": lin.norm(dim=-1),
        "ang_speed": ang.norm(dim=-1),
        "lin": lin,
        "ang": ang,
    }


def _feet_contact(env: ManagerBasedRlEnv) -> torch.Tensor:
    sensor = env.scene.sensors.get("feet_ground_contact")
    n = env.num_envs
    if sensor is None:
        return torch.zeros(n, 2, dtype=torch.bool, device=env.device)
    found = sensor.data.found
    if found is None:
        return torch.zeros(n, 2, dtype=torch.bool, device=env.device)
    found = found.reshape(n, -1)
    if found.shape[1] >= 2:
        return found[:, :2] > 0
    both = found[:, :1] > 0
    return torch.cat([both, both], dim=-1)


def _leg_home_error(env: ManagerBasedRlEnv) -> torch.Tensor:
    asset = env.scene["robot"]
    q = _servo_joint_pos(env, asset)
    q0 = asset.data.default_joint_pos[:, : q.shape[1]]
    # default_joint_pos is entity-wide; servo view via the same helper path.
    try:
        from mjlab_microduck.tasks.mdp import _servo_joint_ids

        ids = _servo_joint_ids(env, asset)
        q0 = asset.data.default_joint_pos[:, ids]
    except Exception:
        pass
    leg_idx = list(LEGS)
    return (q[:, leg_idx] - q0[:, leg_idx]).abs().mean(dim=-1)


def standing_mask(env: ManagerBasedRlEnv) -> torch.Tensor:
    st = _trunk_state(env)
    feet = _feet_contact(env)
    asset = env.scene["robot"]
    joint_speed = _servo_joint_vel(env, asset).abs().mean(dim=-1)
    height_ok = (st["z"] - STAND_HEIGHT_M).abs() <= STAND_HEIGHT_TOL_M
    tilt_ok = st["tilt_deg"] <= STAND_TILT_DEG
    feet_ok = feet.all(dim=-1)
    vel_ok = (st["lin_speed"] <= STAND_LIN_VEL_MAX) & (st["ang_speed"] <= STAND_ANG_VEL_MAX)
    joint_ok = joint_speed <= STAND_JOINT_SPEED_MAX
    return height_ok & tilt_ok & feet_ok & vel_ok & joint_ok


def fallen_mask(env: ManagerBasedRlEnv) -> torch.Tensor:
    st = _trunk_state(env)
    return (st["z"] < FALLEN_Z_M) | (st["tilt_deg"] > FALLEN_TILT_DEG)


def command_is_idle(env: ManagerBasedRlEnv) -> torch.Tensor:
    try:
        cmd = env.command_manager.get_command("twist")
    except Exception:
        return torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    lin = cmd[:, :2].norm(dim=-1)
    yaw = cmd[:, 2].abs()
    return (lin <= ZERO_CMD_LIN) & (yaw <= ZERO_CMD_YAW)


def task_success_mask(env: ManagerBasedRlEnv, walking: bool) -> torch.Tensor:
    """Standing is success at idle command. Walking success needs tracking."""
    stand = standing_mask(env)
    idle = command_is_idle(env)
    if not walking:
        return stand
    st = _trunk_state(env)
    try:
        cmd = env.command_manager.get_command("twist")
    except Exception:
        return stand
    upright = (st["z"] >= 0.09) & (st["tilt_deg"] <= 25.0)
    lin_err = (env.scene["robot"].data.root_link_lin_vel_b[:, :2] - cmd[:, :2]).norm(dim=-1)
    yaw_err = (env.scene["robot"].data.root_link_ang_vel_b[:, 2] - cmd[:, 2]).abs()
    track = upright & (lin_err < 0.15) & (yaw_err < 0.40)
    return torch.where(idle, stand, track)


def unsuccessful_inactive_mask(env: ManagerBasedRlEnv, walking: bool) -> torch.Tensor:
    """Inactive AND not achieving the commanded objective.

    A correctly standing robot at zero command is successful, so it is not
    classified as lazy.
    """
    success = task_success_mask(env, walking)
    st = _trunk_state(env)
    joint_speed = _servo_joint_vel(env, env.scene["robot"]).abs().mean(dim=-1)
    inactive = (st["lin_speed"] < INACTIVE_LIN_VEL) & (joint_speed < INACTIVE_JOINT_SPEED)
    return (~success) & inactive


@dataclass
class MetricAccumulator:
    """Episode-aware counters. Reset frames never count as recovery."""

    num_envs: int
    device: torch.device
    walking: bool
    hold_steps_needed: int
    stand_hold: torch.Tensor = field(init=False)
    was_fallen: torch.Tensor = field(init=False)
    episode_had_fall: torch.Tensor = field(init=False)
    recovered_this_ep: torch.Tensor = field(init=False)
    first_recovery_step: torch.Tensor = field(init=False)
    total_steps: int = 0
    inactive_unsuccessful_steps: int = 0
    unsuccessful_steps: int = 0
    standing_success_steps: int = 0
    fall_events: int = 0
    reset_events: int = 0
    recovery_events: int = 0
    genuine_recovery_latencies: list[int] = field(default_factory=list)
    last_term_reasons: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        z = lambda dtype: torch.zeros(self.num_envs, dtype=dtype, device=self.device)
        self.stand_hold = z(torch.long)
        self.was_fallen = z(torch.bool)
        self.episode_had_fall = z(torch.bool)
        self.recovered_this_ep = z(torch.bool)
        self.first_recovery_step = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.fall_start_step = z(torch.long)
        self.max_stand_hold = z(torch.long)
        self.held_stand_ever = z(torch.bool)

    def update(
        self,
        env: ManagerBasedRlEnv,
        dones: torch.Tensor,
        terminated: torch.Tensor | None = None,
        time_outs: torch.Tensor | None = None,
    ) -> dict[str, float]:
        st = _trunk_state(env)
        stand = standing_mask(env)
        fallen = fallen_mask(env)
        success = task_success_mask(env, self.walking)
        lazy = unsuccessful_inactive_mask(env, self.walking)
        n = env.num_envs
        self.total_steps += n
        self.inactive_unsuccessful_steps += int(lazy.sum().item())
        self.unsuccessful_steps += int((~success).sum().item())
        self.standing_success_steps += int(stand.sum().item())

        just_fell = fallen & ~self.was_fallen
        self.fall_events += int(just_fell.sum().item())
        self.episode_had_fall |= fallen
        self.fall_start_step = torch.where(just_fell, torch.full_like(self.fall_start_step, self.total_steps // max(n, 1)), self.fall_start_step)

        # Continuous standing duration. Record hold BEFORE clearing done envs
        # so a timeout that happens to land on a standing frame is not erased.
        self.stand_hold = torch.where(stand, self.stand_hold + 1, torch.zeros_like(self.stand_hold))
        held = self.stand_hold >= self.hold_steps_needed
        self.max_stand_hold = torch.maximum(self.max_stand_hold, self.stand_hold)
        self.held_stand_ever |= held

        # Genuine recovery: was fallen this episode, now standing, same episode,
        # not a freshly reset env.
        fresh = env.episode_length_buf <= 1
        recovered_now = (
            self.episode_had_fall
            & stand
            & ~self.recovered_this_ep
            & ~fresh
            & ~fallen
        )
        if recovered_now.any():
            ids = recovered_now.nonzero(as_tuple=False).squeeze(-1)
            self.recovery_events += int(ids.numel())
            self.recovered_this_ep[ids] = True
            for i in ids.tolist():
                self.genuine_recovery_latencies.append(int(env.episode_length_buf[i].item()))
                if self.first_recovery_step[i] < 0:
                    self.first_recovery_step[i] = env.episode_length_buf[i]

        done = dones.bool().view(-1)
        if done.any():
            self.reset_events += int(done.sum().item())
            ids = done.nonzero(as_tuple=False).squeeze(-1)
            self.stand_hold[ids] = 0
            self.was_fallen[ids] = False
            self.episode_had_fall[ids] = False
            self.recovered_this_ep[ids] = False
            if terminated is not None:
                self.last_term_reasons["terminated"] = self.last_term_reasons.get("terminated", 0) + int(
                    terminated.bool().view(-1)[ids].sum().item()
                )
            if time_outs is not None:
                self.last_term_reasons["time_out"] = self.last_term_reasons.get("time_out", 0) + int(
                    time_outs.bool().view(-1)[ids].sum().item()
                )
        self.was_fallen = fallen & ~done

        ali = self.inactive_unsuccessful_steps / max(self.total_steps, 1)
        ali_unsuccessful = self.inactive_unsuccessful_steps / max(self.unsuccessful_steps, 1)
        stand_rate = self.standing_success_steps / max(self.total_steps, 1)
        hold_s = (self.stand_hold.float() * env.step_dt).mean().item()
        return {
            "height_mean": float(st["z"].mean().item()),
            "tilt_mean_deg": float(st["tilt_deg"].mean().item()),
            "lin_speed_mean": float(st["lin_speed"].mean().item()),
            "ang_speed_mean": float(st["ang_speed"].mean().item()),
            "standing_frac": float(stand.float().mean().item()),
            "held_stand_frac": float(held.float().mean().item()),
            "fallen_frac": float(fallen.float().mean().item()),
            "success_frac": float(success.float().mean().item()),
            "ali": float(ali),
            "ali_given_unsuccessful": float(ali_unsuccessful),
            "stand_success_rate": float(stand_rate),
            "stand_hold_s_mean": float(hold_s),
            "stand_hold_s_max": float(self.max_stand_hold.float().max().item() * env.step_dt),
            "held_stand_ever_frac": float(self.held_stand_ever.float().mean().item()),
            "fall_events": float(self.fall_events),
            "reset_events": float(self.reset_events),
            "recovery_events": float(self.recovery_events),
            "leg_home_err_mean": float(_leg_home_error(env).mean().item()),
            "feet_both_frac": float(_feet_contact(env).all(dim=-1).float().mean().item()),
        }


def make_accumulator(env: ManagerBasedRlEnv, walking: bool) -> MetricAccumulator:
    hold = max(1, int(round(STAND_HOLD_S / env.step_dt)))
    return MetricAccumulator(
        num_envs=env.num_envs,
        device=env.device,
        walking=walking,
        hold_steps_needed=hold,
    )
