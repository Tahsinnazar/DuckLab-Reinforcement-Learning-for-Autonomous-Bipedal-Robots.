"""Asynchronous DuckLab logger for the research training loop.

The PPO thread only enqueues a compact CPU payload at about 1 Hz. Disk and
SQLite writes happen on a daemon worker so logging cannot stall updates.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any

from mjlab_microduck.ducklab.physical import PhysicalTracker, make_tracker
from mjlab_microduck.ducklab.store import insert_sample


class DuckLabTrainLogger:
    def __init__(
        self,
        log_dir: Path,
        env,
        *,
        walking: bool,
        experiment: str,
        task: str,
        display_count: int,
        config: dict[str, Any],
        interval_s: float = 1.0,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.run_id = str(self.log_dir)
        self.out_dir = self.log_dir / "ducklab"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tracker = make_tracker(env, walking=walking)
        self.experiment = experiment
        self.task = task
        self.display_count = display_count
        self.config = config
        self.interval_s = interval_s
        self._last = 0.0
        self._q: queue.Queue = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, name="ducklab-logger", daemon=True)
        self._thread.start()
        self.last_physical: dict[str, Any] = {}

    def observe(
        self,
        env,
        dones,
        rewards,
        *,
        iteration: int,
        transitions: int,
        fps: float,
        elapsed_s: float,
        eta_s: float,
        terminated=None,
        time_outs=None,
        force: bool = False,
    ) -> dict[str, Any]:
        now = time.time()
        want_sample = force or (now - self._last) >= self.interval_s
        physical = self.tracker.update(
            env,
            dones=dones,
            rewards=rewards,
            terminated=terminated,
            time_outs=time_outs,
            include_ducks=want_sample,
        )
        self.last_physical = physical
        if not want_sample:
            return physical
        self._last = now
        ducks = physical.get("ducks") or []
        visible = ducks[: max(1, min(self.display_count, len(ducks)))]
        payload = {
            "wall_time": now,
            "iteration": iteration,
            "transitions": transitions,
            "fps": fps,
            "elapsed_s": elapsed_s,
            "eta_s": eta_s,
            "experiment": self.experiment,
            "task": self.task,
            "display_count": self.display_count,
            "config": self.config,
            "physical": {k: v for k, v in physical.items() if k != "ducks"},
            "ducks": visible,
            "total_ducks": physical.get("num_envs"),
            "visible_ducks": len(visible),
            "source": "training_env_snapshot",
            "second_simulation": False,
        }
        try:
            self._q.put_nowait(payload)
        except queue.Full:
            pass
        return physical

    def record_update(self, *, iteration: int, loss_dict: dict[str, Any], collect_s: float, learn_s: float) -> None:
        payload = {
            "wall_time": time.time(),
            "iteration": iteration,
            "kind": "ppo_update",
            "loss": {k: float(v) for k, v in loss_dict.items() if isinstance(v, (int, float))},
            "collect_s": collect_s,
            "learn_s": learn_s,
        }
        try:
            self._q.put_nowait(payload)
        except queue.Full:
            pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._q.put_nowait({"kind": "close"})
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)

    def _worker(self) -> None:
        csv_path = self.out_dir / "physical.csv"
        header_written = csv_path.is_file()
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.25)
            except queue.Empty:
                continue
            if item.get("kind") == "close":
                break
            try:
                self._write(item, csv_path, header_written)
                header_written = True
            except Exception:
                pass

    def _write(self, item: dict[str, Any], csv_path: Path, header_written: bool) -> None:
        live_path = self.out_dir / "live.json"
        tmp = self.out_dir / "live.json.tmp"
        tmp.write_text(json.dumps(item))
        os.replace(tmp, live_path)
        insert_sample(self.run_id, item)
        if item.get("kind") == "ppo_update":
            return
        phys = item.get("physical") or {}
        cols = [
            "wall_time",
            "iteration",
            "transitions",
            "standing_frac",
            "episode_stand_success_rate",
            "recovery_events",
            "recovery_success_rate",
            "recovery_latency_s_mean",
            "ali",
            "height_mean",
            "tilt_mean_deg",
            "reward_mean",
        ]
        row = {
            "wall_time": item.get("wall_time"),
            "iteration": item.get("iteration"),
            "transitions": item.get("transitions"),
            **{k: phys.get(k) for k in cols if k not in {"wall_time", "iteration", "transitions"}},
        }
        with csv_path.open("a") as fh:
            if not header_written:
                fh.write(",".join(cols) + "\n")
            fh.write(",".join("" if row.get(c) is None else str(row.get(c)) for c in cols) + "\n")


def wandb_online_requested() -> bool:
    return os.environ.get("DUCKLAB_WANDB_ONLINE", "").strip() in {"1", "true", "yes"}
