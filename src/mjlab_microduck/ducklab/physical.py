"""Independent physical tracker used by the training logger.

A reset into a standing pose is never a recovery. Recovery latency is
measured from the fall event, not from episode initialization. Successful
stationary standing is not laziness.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from mjlab_microduck.research_baseline.constants import CONTROL_DT, STAND_HOLD_S
from mjlab_microduck.research_baseline.metrics import (
    _feet_contact,
    _trunk_state,
    fallen_mask,
    standing_mask,
    task_success_mask,
    unsuccessful_inactive_mask,
)
from mjlab_microduck.tasks.mdp import _servo_joint_vel


@dataclass
class PhysicalTracker:
    num_envs: int
    device: torch.device
    walking: bool
    dt: float
    hold_steps_needed: int
    stand_hold: torch.Tensor = field(init=False)
    was_fallen: torch.Tensor = field(init=False)
    episode_had_fall: torch.Tensor = field(init=False)
    recovered_this_ep: torch.Tensor = field(init=False)
    fall_start_step: torch.Tensor = field(init=False)
    fallen_timer_s: torch.Tensor = field(init=False)
    max_stand_hold: torch.Tensor = field(init=False)
    held_stand_ever: torch.Tensor = field(init=False)
    episode_index: torch.Tensor = field(init=False)
    total_env_steps: int = 0
    fall_events: int = 0
    recovery_events: int = 0
    recovery_attempts: int = 0
    failed_recoveries: int = 0
    reset_events: int = 0
    reset_to_stand: int = 0
    genuine_latencies_s: list[float] = field(default_factory=list)
    fallen_durations_s: list[float] = field(default_factory=list)
    unsuccessful_inactive_steps: int = 0
    unsuccessful_steps: int = 0
    standing_steps: int = 0
    success_steps: int = 0
    completed_episodes: int = 0
    episode_stand_success: int = 0
    term_reasons: dict[str, int] = field(default_factory=dict)
    last_reward_mean: float | None = None

    def __post_init__(self) -> None:
        z = lambda dtype: torch.zeros(self.num_envs, dtype=dtype, device=self.device)
        self.stand_hold = z(torch.long)
        self.was_fallen = z(torch.bool)
        self.episode_had_fall = z(torch.bool)
        self.recovered_this_ep = z(torch.bool)
        self.fall_start_step = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.fallen_timer_s = z(torch.float32)
        self.max_stand_hold = z(torch.long)
        self.held_stand_ever = z(torch.bool)
        self.episode_index = z(torch.long)
        self.ep_step = z(torch.long)

    def update(
        self,
        env,
        dones: torch.Tensor,
        rewards: torch.Tensor | None = None,
        terminated: torch.Tensor | None = None,
        time_outs: torch.Tensor | None = None,
        include_ducks: bool = False,
    ) -> dict[str, Any]:
        st = _trunk_state(env)
        stand = standing_mask(env)
        fallen = fallen_mask(env)
        success = task_success_mask(env, self.walking)
        lazy = unsuccessful_inactive_mask(env, self.walking)
        n = env.num_envs
        self.total_env_steps += n
        self.ep_step += 1
        self.unsuccessful_inactive_steps += int(lazy.sum().item())
        self.unsuccessful_steps += int((~success).sum().item())
        self.standing_steps += int(stand.sum().item())
        self.success_steps += int(success.sum().item())
        if rewards is not None:
            self.last_reward_mean = float(rewards.mean().item())

        just_fell = fallen & ~self.was_fallen
        self.fall_events += int(just_fell.sum().item())
        self.episode_had_fall |= fallen
        self.fall_start_step = torch.where(just_fell, self.ep_step, self.fall_start_step)
        self.fallen_timer_s = torch.where(fallen, self.fallen_timer_s + self.dt, torch.zeros_like(self.fallen_timer_s))

        self.stand_hold = torch.where(stand, self.stand_hold + 1, torch.zeros_like(self.stand_hold))
        held = self.stand_hold >= self.hold_steps_needed
        self.max_stand_hold = torch.maximum(self.max_stand_hold, self.stand_hold)
        self.held_stand_ever |= held

        # Fresh reset frames cannot be recoveries, even if the spawn pose stands.
        fresh = env.episode_length_buf <= 1
        recovered_now = self.episode_had_fall & stand & ~self.recovered_this_ep & ~fresh & ~fallen
        if recovered_now.any():
            ids = recovered_now.nonzero(as_tuple=False).squeeze(-1)
            self.recovery_events += int(ids.numel())
            self.recovery_attempts += int(ids.numel())
            self.recovered_this_ep[ids] = True
            for i in ids.tolist():
                start = int(self.fall_start_step[i].item())
                now = int(self.ep_step[i].item())
                latency = max(0, now - start) * self.dt if start >= 0 else None
                if latency is not None:
                    self.genuine_latencies_s.append(float(latency))
                self.fallen_durations_s.append(float(self.fallen_timer_s[i].item()))

        done = dones.bool().view(-1)
        if done.any():
            ids = done.nonzero(as_tuple=False).squeeze(-1)
            self.reset_events += int(ids.numel())
            self.completed_episodes += int(ids.numel())
            self.episode_stand_success += int(self.held_stand_ever[ids].sum().item())
            failed = self.episode_had_fall[ids] & ~self.recovered_this_ep[ids]
            n_failed = int(failed.sum().item())
            self.failed_recoveries += n_failed
            self.recovery_attempts += n_failed
            spawned_stand = stand[ids] & fresh[ids]
            self.reset_to_stand += int(spawned_stand.sum().item())
            if terminated is not None:
                self.term_reasons["terminated"] = self.term_reasons.get("terminated", 0) + int(
                    terminated.bool().view(-1)[ids].sum().item()
                )
            if time_outs is not None:
                self.term_reasons["time_out"] = self.term_reasons.get("time_out", 0) + int(
                    time_outs.bool().view(-1)[ids].sum().item()
                )
            self.stand_hold[ids] = 0
            self.was_fallen[ids] = False
            self.episode_had_fall[ids] = False
            self.recovered_this_ep[ids] = False
            self.fall_start_step[ids] = -1
            self.fallen_timer_s[ids] = 0
            self.max_stand_hold[ids] = 0
            self.held_stand_ever[ids] = False
            self.ep_step[ids] = 0
            self.episode_index[ids] += 1
        self.was_fallen = fallen & ~done

        joint_speed = _servo_joint_vel(env, env.scene["robot"]).abs().mean(dim=-1)
        feet = _feet_contact(env)
        sim_minutes = (self.total_env_steps / max(n, 1)) * self.dt / 60.0
        lat = self.genuine_latencies_s
        ali = self.unsuccessful_inactive_steps / max(self.total_env_steps, 1)
        snapshot_ducks = []
        if include_ducks:
            vis = min(n, 1024)
            for i in range(vis):
                snapshot_ducks.append(
                    {
                        "id": i,
                        "height_m": float(st["z"][i].item()),
                        "tilt_deg": float(st["tilt_deg"][i].item()),
                        "standing": bool(stand[i].item()),
                        "fallen": bool(fallen[i].item()),
                        "stand_hold_s": float(self.stand_hold[i].item() * self.dt),
                        "fallen_timer_s": float(self.fallen_timer_s[i].item()),
                        "recovery_state": (
                            "recovered"
                            if bool(self.recovered_this_ep[i].item())
                            else "fallen"
                            if bool(fallen[i].item())
                            else "standing"
                            if bool(stand[i].item())
                            else "other"
                        ),
                        "lin_speed": float(st["lin_speed"][i].item()),
                        "ang_speed": float(st["ang_speed"][i].item()),
                        "joint_speed": float(joint_speed[i].item()),
                        "feet_contact": [bool(feet[i, 0].item()), bool(feet[i, 1].item())] if feet.shape[1] >= 2 else None,
                    }
                )
        return {
            "height_mean": float(st["z"].mean().item()),
            "tilt_mean_deg": float(st["tilt_deg"].mean().item()),
            "lin_speed_mean": float(st["lin_speed"].mean().item()),
            "ang_speed_mean": float(st["ang_speed"].mean().item()),
            "joint_speed_mean": float(joint_speed.mean().item()),
            "feet_both_frac": float(feet.all(dim=-1).float().mean().item()),
            "standing_frac": float(stand.float().mean().item()),
            "held_stand_frac": float(held.float().mean().item()),
            "fallen_frac": float(fallen.float().mean().item()),
            "success_frac": float(success.float().mean().item()),
            "stand_hold_s_mean": float((self.stand_hold.float() * self.dt).mean().item()),
            "stand_hold_s_max": float(self.max_stand_hold.float().max().item() * self.dt),
            "episode_stand_success_rate": self.episode_stand_success / max(self.completed_episodes, 1),
            "completed_episodes": self.completed_episodes,
            "ali": float(ali),
            "ali_given_unsuccessful": self.unsuccessful_inactive_steps / max(self.unsuccessful_steps, 1),
            "unsuccessful_inactive_duration_s": self.unsuccessful_inactive_steps / max(n, 1) * self.dt,
            "fall_events": self.fall_events,
            "reset_events": self.reset_events,
            "reset_to_stand_events": self.reset_to_stand,
            "recovery_events": self.recovery_events,
            "recovery_attempts": self.recovery_attempts,
            "failed_recoveries": self.failed_recoveries,
            "recovery_success_rate": self.recovery_events / max(self.recovery_attempts, 1),
            "recovery_latency_s_mean": (sum(lat) / len(lat)) if lat else None,
            "fallen_duration_s_mean": (sum(self.fallen_durations_s) / len(self.fallen_durations_s))
            if self.fallen_durations_s
            else None,
            "falls_per_sim_minute": self.fall_events / max(sim_minutes, 1e-9),
            "term_reasons": dict(self.term_reasons),
            "reward_mean": self.last_reward_mean,
            "ducks": snapshot_ducks,
            "num_envs": n,
        }


def make_tracker(env, walking: bool) -> PhysicalTracker:
    dt = float(getattr(env, "step_dt", CONTROL_DT))
    hold = max(1, int(round(STAND_HOLD_S / dt)))
    return PhysicalTracker(
        num_envs=env.num_envs,
        device=env.device,
        walking=walking,
        dt=dt,
        hold_steps_needed=hold,
    )
