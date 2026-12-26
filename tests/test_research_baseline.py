"""CPU tests for the isolated research_baseline module."""

from __future__ import annotations

import math

import pytest
import torch

from mjlab_microduck.research_baseline.constants import (
    DEFAULT_FAST_RESET_S,
    ORIGINAL_FALLEN_TIMEOUT_S,
)
from mjlab_microduck.research_baseline.env_cfg import make_experiment_cfgs
from mjlab_microduck.research_baseline.metrics import unsuccessful_inactive_mask
from mjlab_microduck.research_baseline.rewards import recovery_potential
from mjlab_microduck.research_baseline.terminations import isolated_fallen_too_long
from mjlab_microduck.tasks.microduck_standup_env_cfg import make_microduck_standup_env_cfg
from mjlab_microduck.tasks.microduck_velstand_env_cfg import (
    FALLEN_TIMEOUT_S,
    make_microduck_velstand_env_cfg,
)


def test_original_fallen_timeout_is_eight_seconds():
    assert FALLEN_TIMEOUT_S == 8.0
    assert ORIGINAL_FALLEN_TIMEOUT_S == 8.0
    cfg = make_microduck_velstand_env_cfg()
    assert cfg.terminations["fallen_too_long"].params["max_duration_s"] == 8.0
    assert cfg.terminations["fallen_too_long"].params["gate_z_below"] == 0.08
    assert cfg.terminations["fallen_too_long"].params["gate_tilt_above_deg"] == 40.0


def test_standup_has_no_fallen_too_long():
    cfg = make_microduck_standup_env_cfg()
    assert "fallen_too_long" not in cfg.terminations
    assert "fell_over" not in cfg.terminations


def test_baseline_a_does_not_add_experimental_rewards():
    cfg, rl = make_experiment_cfgs("A", task="velstand", from_scratch=True)
    assert "rb_potential_recovery" not in cfg.rewards
    assert "rb_unsuccessful_inactivity" not in cfg.rewards
    assert cfg.terminations["fallen_too_long"].params["max_duration_s"] == 8.0
    assert rl.algorithm.bc_cfg is None


def test_fast_reset_b_overrides_timeout_only_in_wrapper():
    original = make_microduck_velstand_env_cfg()
    cfg, _ = make_experiment_cfgs("B", task="velstand", fallen_timeout_s=0.5)
    assert cfg.terminations["fallen_too_long"].params["max_duration_s"] == 0.5
    assert original.terminations["fallen_too_long"].params["max_duration_s"] == 8.0
    assert cfg.terminations["fallen_too_long"].func is isolated_fallen_too_long


def test_eval_mode_restores_original_timeout():
    cfg, _ = make_experiment_cfgs("B", task="velstand", fallen_timeout_s=0.2, eval_mode=True)
    assert cfg.terminations["fallen_too_long"].params["max_duration_s"] == 8.0


def test_experiment_c_adds_potential_only():
    cfg, _ = make_experiment_cfgs("C", task="standup")
    assert "rb_potential_recovery" in cfg.rewards
    assert "rb_unsuccessful_inactivity" not in cfg.rewards


def test_experiment_d_adds_inactivity_only():
    cfg, _ = make_experiment_cfgs("D", task="standup")
    assert "rb_unsuccessful_inactivity" in cfg.rewards
    assert cfg.rewards["rb_unsuccessful_inactivity"].weight < 0
    assert "rb_potential_recovery" not in cfg.rewards


def test_from_scratch_velstand_does_not_require_bc():
    _, rl = make_experiment_cfgs("A", task="velstand", from_scratch=True)
    assert rl.algorithm.bc_cfg is None


class _FakeAsset:
    def __init__(self, n, device):
        self.data = type("D", (), {})()
        self.data.root_link_pos_w = torch.zeros(n, 3, device=device)
        self.data.root_link_pos_w[:, 2] = 0.05
        self.data.root_link_quat_w = torch.zeros(n, 4, device=device)
        self.data.root_link_quat_w[:, 0] = 1.0
        # 90 deg tilt: qx large
        self.data.root_link_quat_w[:, 1] = math.sin(math.radians(45))
        self.data.root_link_quat_w[:, 0] = math.cos(math.radians(45))


class _FakeEnv:
    def __init__(self, n=4):
        self.num_envs = n
        self.device = torch.device("cpu")
        self.step_dt = 0.02
        self.episode_length_buf = torch.ones(n, dtype=torch.long)
        origins = torch.zeros(n, 3)
        terrain = type("T", (), {"env_origins": origins})()
        robot = _FakeAsset(n, self.device)
        self.scene = type("S", (), {"terrain": terrain, "__getitem__": lambda self, k: robot})()
        # scene['robot']
        self.scene = {"robot": robot, "terrain": terrain}
        self.scene = type("Scene", (), {})()
        self.scene.terrain = terrain
        self.scene._robot = robot

        class Scene:
            def __init__(self, robot, terrain):
                self.terrain = terrain
                self._robot = robot

            def __getitem__(self, name):
                return self._robot

        self.scene = Scene(robot, terrain)


def test_fallen_timer_is_per_env_and_clears_on_reset():
    env = _FakeEnv(4)
    # All fallen at z=0.05 and ~90 deg tilt.
    env.episode_length_buf[:] = 10
    fired = isolated_fallen_too_long(env, max_duration_s=0.05)
    assert fired.shape == (4,)
    timer = env._rb_fallen_timer_s
    assert torch.allclose(timer, torch.full((4,), 0.02))
    # Env 0 resets.
    env.episode_length_buf[0] = 1
    isolated_fallen_too_long(env, max_duration_s=10.0)
    assert env._rb_fallen_timer_s[0].item() == pytest.approx(0.02)
    # After reset clear, env 0 starts counting from this step only.
    assert env._rb_fallen_timer_s[1].item() == pytest.approx(0.04)


def test_potential_is_bounded():
    env = _FakeEnv(2)
    env.scene._robot.data.root_link_pos_w[:, 2] = 0.115
    env.scene._robot.data.root_link_quat_w[:] = 0
    env.scene._robot.data.root_link_quat_w[:, 0] = 1.0
    phi = recovery_potential(env)
    assert torch.all(phi >= 0) and torch.all(phi <= 1.0 + 1e-5)


def test_default_fast_reset_is_half_second():
    assert DEFAULT_FAST_RESET_S == 0.5
