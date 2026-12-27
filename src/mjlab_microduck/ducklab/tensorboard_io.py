"""Read TensorBoard event files. Missing tags stay unavailable."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

_CACHE: dict[str, tuple[float, dict[str, list[tuple[int, float, float]]], float]] = {}


def event_files(run_dir: Path) -> list[Path]:
    return sorted(run_dir.glob("events.out.tfevents*"))


def load_scalars(run_dir: Path) -> dict[str, list[tuple[int, float, float]]]:
    files = event_files(run_dir)
    if not files:
        return {}
    stamp = max(p.stat().st_mtime for p in files)
    key = str(run_dir.resolve())
    cached = _CACHE.get(key)
    now = time.time()
    if cached and (cached[0] == stamp or (now - cached[2]) < 2.0):
        return cached[1]
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    out: dict[str, list[tuple[int, float, float]]] = {}
    for tag in acc.Tags().get("scalars", []):
        series = []
        for ev in acc.Scalars(tag):
            series.append((int(ev.step), float(ev.wall_time), float(ev.value)))
        out[tag] = series
    _CACHE[key] = (stamp, out, time.time())
    return out


def last_value(series: list[tuple[int, float, float]] | None) -> float | None:
    if not series:
        return None
    return float(series[-1][2])


def first_value(series: list[tuple[int, float, float]] | None) -> float | None:
    if not series:
        return None
    return float(series[0][2])


def series_payload(series: list[tuple[int, float, float]]) -> list[dict[str, float]]:
    return [{"step": s, "wall_time": t, "value": v} for s, t, v in series]


def moving_average(values: list[float], window: int) -> list[float]:
    if window <= 1 or not values:
        return list(values)
    out: list[float] = []
    acc = 0.0
    q: list[float] = []
    for v in values:
        q.append(v)
        acc += v
        if len(q) > window:
            acc -= q.pop(0)
        out.append(acc / len(q))
    return out


def pick(scalars: dict[str, list[tuple[int, float, float]]], *names: str) -> tuple[str | None, list[tuple[int, float, float]] | None]:
    for name in names:
        if name in scalars and scalars[name]:
            return name, scalars[name]
    return None, None


def summarize_run(run_dir: Path) -> dict[str, Any]:
    scalars = load_scalars(run_dir)
    reward_tag, reward = pick(scalars, "Train/mean_reward", "Train/mean_reward/time")
    length_tag, length = pick(scalars, "Train/mean_episode_length")
    fps_tag, fps = pick(scalars, "Perf/total_fps")
    last_step = None
    last_wall = None
    first_wall = None
    if reward:
        last_step = reward[-1][0]
        last_wall = reward[-1][1]
        first_wall = reward[0][1]
    elif scalars:
        any_series = next(iter(scalars.values()))
        if any_series:
            last_step = any_series[-1][0]
            last_wall = any_series[-1][1]
            first_wall = any_series[0][1]
    return {
        "tags": sorted(scalars.keys()),
        "n_tags": len(scalars),
        "reward_tag": reward_tag,
        "mean_reward_first": first_value(reward),
        "mean_reward_last": last_value(reward),
        "episode_length_last": last_value(length),
        "fps_last": last_value(fps),
        "last_step": last_step,
        "first_wall_time": first_wall,
        "last_wall_time": last_wall,
        "duration_s": (last_wall - first_wall) if (last_wall and first_wall) else None,
        "episode_length_tag": length_tag,
        "fps_tag": fps_tag,
    }
