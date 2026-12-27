"""Discover training runs, checkpoints, and live processes."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from mjlab_microduck.ducklab.paths import LOGS, ROOT
from mjlab_microduck.ducklab.tensorboard_io import event_files, summarize_run


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def run_id_for(path: Path) -> str:
    return _rel(path).replace("\\", "/")


def resolve_run(run_id: str) -> Path:
    path = (ROOT / run_id).resolve()
    if not str(path).startswith(str(ROOT.resolve())):
        raise FileNotFoundError(run_id)
    if not path.is_dir():
        raise FileNotFoundError(run_id)
    return path


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def _checkpoints(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(run_dir.glob("model_*.pt")):
        rows.append({"name": p.name, "path": _rel(p), "bytes": p.stat().st_size, "mtime": p.stat().st_mtime})
    return rows


def _family(run_dir: Path) -> str:
    text = str(run_dir)
    if "research_baseline" in text:
        return "research_baseline"
    if "/rb_" in text or "\\rb_" in text:
        return "research_baseline"
    if "microduck_v3" in text:
        return "research_v3"
    if "microduck_v2" in text:
        return "research_v2"
    if "five_star" in text:
        return "five_star"
    if "microduck_stand" in text:
        return "stand"
    return "other"


def _experiment_letter(name: str) -> str | None:
    for token in name.replace("-", "_").split("_"):
        if token.upper() in list("ABCDEF") and len(token) == 1:
            return token.upper()
    if name.startswith("rb_") and len(name) >= 4:
        letter = name[3].upper()
        if letter in list("ABCDEF"):
            return letter
    return None


def iter_run_dirs() -> list[Path]:
    found: list[Path] = []
    if not LOGS.is_dir():
        return found
    for events in LOGS.rglob("events.out.tfevents*"):
        found.append(events.parent)
    # unique
    uniq = []
    seen = set()
    for p in found:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq


def describe_run(run_dir: Path) -> dict[str, Any]:
    tb = summarize_run(run_dir)
    metrics = _load_json(run_dir / "research_metrics.json")
    ducklab_live = _load_json(run_dir / "ducklab" / "live.json")
    events = event_files(run_dir)
    mtime = max((p.stat().st_mtime for p in events), default=run_dir.stat().st_mtime)
    parent_name = run_dir.parent.name
    name = f"{parent_name}/{run_dir.name}" if run_dir.parent != LOGS else run_dir.name
    return {
        "id": run_id_for(run_dir),
        "name": name,
        "path": _rel(run_dir),
        "family": _family(run_dir),
        "experiment": _experiment_letter(parent_name) or _experiment_letter(run_dir.name),
        "mtime": mtime,
        "age_s": time.time() - mtime,
        "stale": (time.time() - mtime) > 120,
        "tensorboard": tb,
        "research_metrics": metrics,
        "has_physical_log": bool(metrics) or bool(ducklab_live) or (run_dir / "ducklab").is_dir(),
        "checkpoints": _checkpoints(run_dir),
        "has_params": (run_dir / "params").is_dir(),
    }


_RUN_CACHE: tuple[float, list[dict[str, Any]]] | None = None


def list_runs() -> list[dict[str, Any]]:
    global _RUN_CACHE
    now = time.time()
    if _RUN_CACHE and (now - _RUN_CACHE[0]) < 3.0:
        return _RUN_CACHE[1]
    runs = [describe_run(p) for p in iter_run_dirs()]
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    _RUN_CACHE = (now, runs)
    return runs


def live_training_processes() -> list[dict[str, Any]]:
    rows = []
    try:
        import psutil
    except Exception:
        return rows
    for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        try:
            cmd = proc.info.get("cmdline") or []
        except Exception:
            continue
        text = " ".join(cmd)
        if "mjlab_microduck.research_baseline" in text or "mjlab_microduck.train" in text or text.endswith(" train"):
            if "ducklab" in text:
                continue
            rows.append(
                {
                    "pid": proc.info["pid"],
                    "cmdline": text,
                    "live_viewer": "--live" in cmd or "train-live" in cmd,
                    "create_time": proc.info.get("create_time"),
                }
            )
    return rows


def newest_active_run() -> dict[str, Any] | None:
    runs = list_runs()
    if not runs:
        return None
    fresh = [r for r in runs if not r["stale"]]
    return fresh[0] if fresh else runs[0]


def read_params(run_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    params = run_dir / "params"
    if not params.is_dir():
        return out
    for path in sorted(params.glob("*")):
        if path.suffix in {".yaml", ".yml", ".json"}:
            try:
                text = path.read_text()
            except OSError:
                continue
            if path.suffix == ".json":
                try:
                    out[path.name] = json.loads(text)
                    continue
                except Exception:
                    pass
            out[path.name] = text[:20000]
    return out
