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
    metrics: dict[str, Any] = field(default_factory=dict)
    reward_terms: dict[str, float] = field(default_factory=dict)
    gpu_mem_mb: float = 0.0
    gpu_util: float | None = None
    stop_requested: bool = False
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

    def publish(self, snap: TrainingSnapshot, force: bool = False) -> None:
        now = time.time()
        if not force and (now - self._last_publish) < self.min_interval_s:
            return
        with self._lock:
            stop = self._snap.stop_requested
            snap.stop_requested = stop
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


def capture_env_state(env, env_idx: int, display_count: int) -> tuple[np.ndarray, np.ndarray, list, list]:
    sim = env.unwrapped.sim if hasattr(env, "unwrapped") else env.sim
    data = sim.data
    n = int(data.qpos.shape[0])
    env_idx = int(env_idx) % max(n, 1)
    qpos = data.qpos[env_idx].detach().cpu().numpy().copy()
    qvel = data.qvel[env_idx].detach().cpu().numpy().copy()
    extra_qpos = []
    extra_qvel = []
    count = max(1, min(int(display_count), n, 8))
    for k in range(count):
        i = (env_idx + k) % n
        extra_qpos.append(data.qpos[i].detach().cpu().numpy().copy())
        extra_qvel.append(data.qvel[i].detach().cpu().numpy().copy())
    return qpos, qvel, extra_qpos, extra_qvel
