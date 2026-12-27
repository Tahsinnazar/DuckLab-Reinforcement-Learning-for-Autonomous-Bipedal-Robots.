"""Read-only training snapshots. The viewer never steps the env."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class TrainingSnapshot:
    iteration: int = 0
    total_iterations: int = 0
    transitions: int = 0
    fps: float = 0.0
    elapsed_s: float = 0.0
    eta_s: float = 0.0
    env_idx: int = 0
    display_count: int = 1
    qpos: np.ndarray | None = None
    qvel: np.ndarray | None = None
    extra_qpos: list[np.ndarray] = field(default_factory=list)
    extra_qvel: list[np.ndarray] = field(default_factory=list)
    extra_origins: list[np.ndarray] = field(default_factory=list)
    extra_ids: list[int] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    reward_terms: dict[str, float] = field(default_factory=dict)
    gpu_mem_mb: float = 0.0
    gpu_util: float | None = None
    stop_requested: bool = False
    pause_requested: bool = False
    status: str = "running"
    status_reason: str = ""
    alive: bool = True


class SnapshotHub:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snap = TrainingSnapshot()
        self._last_publish = 0.0
        self.min_interval_s = 0.05  # 20 Hz cap

    def request_stop(self) -> None:
        with self._lock:
            self._snap.stop_requested = True

    def stop_requested(self) -> bool:
        with self._lock:
            return self._snap.stop_requested

    def request_pause(self, paused: bool = True) -> None:
        with self._lock:
            self._snap.pause_requested = bool(paused)

    def pause_requested(self) -> bool:
        with self._lock:
            return self._snap.pause_requested

    def set_status(self, status: str, reason: str = "") -> None:
        with self._lock:
            self._snap.status = status
            self._snap.status_reason = reason

    def publish(self, snap: TrainingSnapshot, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_publish) < self.min_interval_s:
            return
        with self._lock:
            snap.stop_requested = self._snap.stop_requested
            snap.pause_requested = self._snap.pause_requested
            if not snap.status:
                snap.status = self._snap.status
            if not snap.status_reason:
                snap.status_reason = self._snap.status_reason
            self._snap = snap
            self._last_publish = now

    def read(self) -> TrainingSnapshot:
        with self._lock:
            return self._snap

    def mark_dead(self) -> None:
        with self._lock:
            self._snap.alive = False


def gpu_stats() -> tuple[float, float | None]:
    mem = 0.0
    util = None
    if torch.cuda.is_available():
        mem = torch.cuda.memory_allocated() / (1024 ** 2)
        try:
            import subprocess

            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=0.4,
            )
            parts = out.strip().split(",")
            util = float(parts[0])
            mem = float(parts[1])
        except Exception:
            pass
    return mem, util


def _env_origins(env, n: int) -> np.ndarray:
    origins = np.zeros((n, 3), dtype=np.float64)
    scene = getattr(env, "scene", None)
    raw = None
    if scene is not None:
        raw = getattr(scene, "env_origins", None)
        if raw is None and getattr(scene, "terrain", None) is not None:
            raw = getattr(scene.terrain, "env_origins", None)
    if raw is None:
        return origins
    arr = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
    count = min(n, int(arr.shape[0]))
    origins[:count] = arr[:count, :3]
    return origins


def capture_env_state(env, env_idx: int, display_count: int) -> tuple[np.ndarray, np.ndarray, list, list]:
    qpos, qvel, extra_qpos, extra_qvel, _origins, _ids = capture_visible_state(env, env_idx, display_count)
    return qpos, qvel, extra_qpos, extra_qvel


def capture_visible_state(
    env, env_idx: int, display_count: int
) -> tuple[np.ndarray, np.ndarray, list, list, list, list]:
    sim = env.unwrapped.sim if hasattr(env, "unwrapped") else env.sim
    data = sim.data
    n = int(data.qpos.shape[0])
    env_idx = int(env_idx) % max(n, 1)
    origins = _env_origins(env, n)
    qpos = data.qpos[env_idx].detach().cpu().numpy().copy()
    qvel = data.qvel[env_idx].detach().cpu().numpy().copy()
    extra_qpos = []
    extra_qvel = []
    extra_origins = []
    extra_ids = []
    # Visible count is independent of the training env count, but cannot
    # exceed the live environments. There is no eight-duck render cap.
    count = max(1, min(int(display_count), n))
    for k in range(count):
        i = (env_idx + k) % n
        extra_qpos.append(data.qpos[i].detach().cpu().numpy().copy())
        extra_qvel.append(data.qvel[i].detach().cpu().numpy().copy())
        extra_origins.append(origins[i].copy())
        extra_ids.append(i)
    return qpos, qvel, extra_qpos, extra_qvel, extra_origins, extra_ids
