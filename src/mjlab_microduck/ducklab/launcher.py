"""Launch, stop, and resume the real research_baseline trainer.

This module never steps a simulator. It validates launcher inputs, estimates
VRAM, and starts the existing training CLI as a child process.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from mjlab_microduck.ducklab.discover import live_training_processes
from mjlab_microduck.ducklab.hardware import sample_hardware
from mjlab_microduck.ducklab.paths import LOGS, ROOT

_LOCK = threading.Lock()
_PROC: subprocess.Popen | None = None
_STATE: dict[str, Any] = {
    "status": "idle",
    "pid": None,
    "command": None,
    "log_path": None,
    "started_at": None,
    "resume": None,
}


def estimate_vram_mb(num_envs: int, display_envs: int, live: bool) -> dict[str, float]:
    # Measured on this RTX 4050: ~222 MiB at 32 envs, ~278 MiB at 100 envs.
    base = 220.0
    per_env = 2.8
    viewer = 90.0 + 1.5 * max(display_envs, 0) if live else 0.0
    estimate = base + per_env * max(num_envs, 0) + viewer
    return {
        "base_mb": base,
        "per_env_mb": per_env,
        "viewer_mb": viewer,
        "estimate_mb": estimate,
    }


def validate_launch(payload: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        num_envs = int(payload.get("num_envs"))
        display_envs = int(payload.get("display_envs"))
        max_iterations = int(payload.get("max_iterations"))
        episode_length = float(payload.get("episode_length_s"))
        recovery_timeout = float(payload.get("recovery_timeout_s"))
    except (TypeError, ValueError):
        return {"ok": False, "errors": ["numeric fields must be numbers"], "warnings": []}

    if num_envs < 1:
        errors.append("training ducks must be >= 1")
    if display_envs < 1:
        errors.append("visible ducks must be >= 1")
    if max_iterations < 1:
        errors.append("maximum iterations must be >= 1")
    if episode_length <= 0:
        errors.append("episode duration must be > 0")
    if recovery_timeout <= 0:
        errors.append("recovery timeout must be > 0")
    if display_envs > num_envs:
        warnings.append(
            f"visible ducks ({display_envs}) exceed training ducks ({num_envs}); "
            "the trainer will clamp the viewer to the live environments"
        )
        display_envs = num_envs

    experiment = str(payload.get("experiment") or "B").upper()
    task = str(payload.get("task") or "standup").lower()
    if experiment not in list("ABCDE"):
        errors.append("experiment must be A-E")
    if task not in {"velstand", "standup"}:
        errors.append("task must be velstand or standup")
    if task == "standup" and experiment == "A":
        warnings.append(
            "StandUp experiment A has no fallen_too_long termination; "
            "recovery timeout is recorded but not applied to that task."
        )

    live = bool(payload.get("live", True))
    hw = sample_hardware()
    gpu = hw.get("gpu") or {}
    total = (gpu.get("memory_total_mb") or {}).get("value")
    used = (gpu.get("memory_used_mb") or {}).get("value")
    free = None
    if isinstance(total, (int, float)) and isinstance(used, (int, float)):
        free = float(total) - float(used)
    estimate = estimate_vram_mb(num_envs, display_envs, live)
    if free is not None and estimate["estimate_mb"] > free * 0.90:
        warnings.append(
            f"estimated VRAM {estimate['estimate_mb']:.0f} MiB exceeds 90% of free "
            f"{free:.0f} MiB. Reduce training ducks or stop other GPU jobs."
        )
    if free is not None and estimate["estimate_mb"] > free:
        errors.append(
            f"insufficient GPU memory: need ~{estimate['estimate_mb']:.0f} MiB, "
            f"free {free:.0f} MiB"
        )

    others = live_training_processes()
    if others:
        warnings.append(
            f"{len(others)} training process(es) already running. "
            "Launching another job can exhaust the 6 GB laptop GPU."
        )

    resume = payload.get("resume") or None
    if resume:
        ckpt = Path(resume)
        if not ckpt.is_file():
            alt = ROOT / resume
            if alt.is_file():
                resume = str(alt)
            else:
                errors.append(f"checkpoint not found: {resume}")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "normalized": {
            "num_envs": num_envs,
            "display_envs": display_envs,
            "max_iterations": max_iterations,
            "episode_length_s": episode_length,
            "recovery_timeout_s": recovery_timeout,
            "experiment": experiment,
            "task": task,
            "live": live,
            "seed": int(payload.get("seed") or 0),
            "resume": resume,
        },
        "vram": {
            **estimate,
            "free_mb": free,
            "used_mb": used,
            "total_mb": total,
        },
        "hardware": hw,
    }


def _train_env(live: bool) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("WANDB_MODE", "offline")
    if live:
        env.setdefault("DISPLAY", ":0")
        env.setdefault("MUJOCO_GL", "glfw")
        env.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")
        if not env.get("PYGLFW_LIBRARY"):
            for lib in sorted((ROOT / ".venv").glob("lib/python*/site-packages/glfw/x11/libglfw.so")):
                env["PYGLFW_LIBRARY"] = str(lib)
                break
    return env


def _command(cfg: dict[str, Any]) -> list[str]:
    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "mjlab_microduck.research_baseline",
        "train-live" if cfg["live"] else "train",
        "--experiment",
        cfg["experiment"],
        "--task",
        cfg["task"],
        "--num-envs",
        str(cfg["num_envs"]),
        "--display-envs",
        str(cfg["display_envs"]),
        "--max-iterations",
        str(cfg["max_iterations"]),
        "--fallen-timeout",
        str(cfg["recovery_timeout_s"]),
        "--episode-length",
        str(cfg["episode_length_s"]),
        "--seed",
        str(cfg["seed"]),
        "--recovery-mode",
    ]
    if cfg.get("resume"):
        cmd.extend(["--resume", str(cfg["resume"])])
    return cmd


def start_training(payload: dict[str, Any]) -> dict[str, Any]:
    global _PROC
    check = validate_launch(payload)
    if not check["ok"]:
        return {"ok": False, **check}
    with _LOCK:
        if _PROC is not None and _PROC.poll() is None:
            return {"ok": False, "errors": ["launcher already has a training process"], "warnings": check["warnings"]}
        cfg = check["normalized"]
        log_dir = LOGS / "ducklab" / "launcher"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"train_{int(time.time())}.log"
        cmd = _command(cfg)
        fh = log_path.open("w")
        env = _train_env(bool(cfg["live"]))
        _PROC = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        _STATE.update(
            {
                "status": "running",
                "pid": _PROC.pid,
                "command": cmd,
                "log_path": str(log_path),
                "started_at": time.time(),
                "resume": cfg.get("resume"),
                "config": cfg,
            }
        )
    return {"ok": True, "status": launcher_status(), "warnings": check["warnings"], "vram": check["vram"]}


def pause_training() -> dict[str, Any]:
    proc = _PROC
    if proc is None or proc.poll() is not None:
        return {"ok": False, "errors": ["no launcher-owned training process"], "status": launcher_status()}
    try:
        os.killpg(proc.pid, signal.SIGUSR1)
    except ProcessLookupError:
        proc.send_signal(signal.SIGUSR1)
    _STATE["status"] = "paused"
    return {"ok": True, "status": launcher_status()}


def resume_training() -> dict[str, Any]:
    proc = _PROC
    if proc is None or proc.poll() is not None:
        return {"ok": False, "errors": ["no paused launcher process; use checkpoint resume to start again"], "status": launcher_status()}
    try:
        os.killpg(proc.pid, signal.SIGUSR2)
    except ProcessLookupError:
        proc.send_signal(signal.SIGUSR2)
    _STATE["status"] = "running"
    return {"ok": True, "status": launcher_status()}


def stop_training() -> dict[str, Any]:
    global _PROC
    with _LOCK:
        proc = _PROC
        if proc is None or proc.poll() is not None:
            _STATE["status"] = "idle"
            return {"ok": True, "status": launcher_status(), "note": "no launcher-owned training process"}
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            proc.send_signal(signal.SIGINT)
        _STATE["status"] = "stopping"
    return {"ok": True, "status": launcher_status()}


def launcher_status() -> dict[str, Any]:
    global _PROC
    proc = _PROC
    running = proc is not None and proc.poll() is None
    if proc is not None and not running:
        code = proc.returncode
        _STATE["returncode"] = code
        if code not in (0, None) and _STATE.get("status") not in {"stopping", "stopped"}:
            _STATE["status"] = "crashed"
            _STATE["reason"] = f"trainer exited with code {code}"
        elif _STATE.get("status") == "stopping":
            _STATE["status"] = "stopped"
        else:
            _STATE["status"] = "completed" if code == 0 else _STATE.get("status", "exited")
    log_tail = ""
    log_path = _STATE.get("log_path")
    if log_path and Path(log_path).is_file():
        try:
            lines = Path(log_path).read_text(errors="replace").splitlines()
            log_tail = "\n".join(lines[-40:])
        except OSError:
            log_tail = ""
    latest = None
    live = None
    lifecycle = None
    live_files = sorted((LOGS / "rsl_rl").glob("rb_*/**/ducklab/live.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if live_files:
        latest = str(live_files[0])
        try:
            live = json.loads(Path(latest).read_text())
        except (OSError, json.JSONDecodeError):
            live = None
        life_path = Path(latest).with_name("lifecycle.json")
        if life_path.is_file():
            try:
                lifecycle = json.loads(life_path.read_text())
            except (OSError, json.JSONDecodeError):
                lifecycle = None
    if running and lifecycle and lifecycle.get("status") in {"running", "paused", "completed", "crashed", "stopped"}:
        _STATE["status"] = lifecycle["status"]
        if lifecycle.get("reason"):
            _STATE["reason"] = lifecycle["reason"]
    crash_reason = None
    if lifecycle and lifecycle.get("status") == "crashed":
        crash_reason = lifecycle.get("reason")
    return {
        **_STATE,
        "running": running,
        "log_tail": log_tail,
        "latest_live_snapshot": latest,
        "live": live,
        "lifecycle": lifecycle,
        "crash_reason": crash_reason or _STATE.get("reason"),
        "other_training": live_training_processes(),
        "hardware": sample_hardware(),
    }
