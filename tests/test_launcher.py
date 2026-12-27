"""Launcher validation and viewer-limit tests. No GPU training."""

from __future__ import annotations

from mjlab_microduck.ducklab.launcher import _command, estimate_vram_mb, validate_launch
from mjlab_microduck.research_baseline.camera import camera_distance_for_visible, grid_shape
from mjlab_microduck.research_baseline.snapshot import capture_env_state


class _FakeData:
    def __init__(self, n: int):
        import torch

        self.qpos = torch.zeros((n, 3))
        self.qvel = torch.zeros((n, 3))
        for i in range(n):
            self.qpos[i, 0] = float(i)


class _FakeSim:
    def __init__(self, n: int):
        self.data = _FakeData(n)


class _FakeEnv:
    def __init__(self, n: int):
        self.sim = _FakeSim(n)


def test_visible_count_is_not_capped_at_eight():
    env = _FakeEnv(20)
    _q, _v, extra_q, extra_v = capture_env_state(env, 0, 12)
    assert len(extra_q) == 12
    assert len(extra_v) == 12


def test_visible_count_cannot_exceed_training_envs():
    env = _FakeEnv(5)
    _q, _v, extra_q, _extra_v = capture_env_state(env, 0, 12)
    assert len(extra_q) == 5


def test_camera_distance_grows_with_visible_grid():
    assert grid_shape(1) == (1, 1)
    assert grid_shape(12)[0] * grid_shape(12)[1] >= 12
    assert camera_distance_for_visible(12) > camera_distance_for_visible(1)
    assert camera_distance_for_visible(32) > camera_distance_for_visible(8)


def test_launcher_rejects_invalid_counts():
    bad = validate_launch(
        {
            "num_envs": 0,
            "display_envs": 4,
            "max_iterations": 10,
            "episode_length_s": 6,
            "recovery_timeout_s": 8,
        }
    )
    assert bad["ok"] is False
    assert any("training ducks" in e for e in bad["errors"])


def test_launcher_warns_when_visible_exceeds_training():
    result = validate_launch(
        {
            "num_envs": 8,
            "display_envs": 12,
            "max_iterations": 5,
            "episode_length_s": 6,
            "recovery_timeout_s": 8,
            "experiment": "B",
            "task": "standup",
            "live": True,
        }
    )
    assert result["normalized"]["display_envs"] == 8
    assert any("visible ducks" in w for w in result["warnings"])


def test_vram_estimate_increases_with_training_ducks():
    small = estimate_vram_mb(8, 4, True)["estimate_mb"]
    large = estimate_vram_mb(256, 16, True)["estimate_mb"]
    assert large > small


def test_launcher_command_uses_real_trainer_flags():
    cmd = _command(
        {
            "live": True,
            "experiment": "B",
            "task": "standup",
            "num_envs": 40,
            "display_envs": 12,
            "max_iterations": 9,
            "recovery_timeout_s": 7.5,
            "episode_length_s": 5.0,
            "seed": 0,
            "resume": None,
        }
    )
    joined = " ".join(cmd)
    assert "mjlab_microduck.research_baseline" in joined
    assert "train-live" in cmd
    assert "--num-envs" in cmd and "40" in cmd
    assert "--display-envs" in cmd and "12" in cmd
    assert "--episode-length" in cmd and "5.0" in cmd
    assert "--fallen-timeout" in cmd and "7.5" in cmd
    assert "--recovery-mode" in cmd
