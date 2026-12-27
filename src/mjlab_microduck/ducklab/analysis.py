"""Assemble dashboard payloads from real run artifacts."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from mjlab_microduck.ducklab.discover import describe_run, list_runs, live_training_processes, newest_active_run, read_params, resolve_run
from mjlab_microduck.ducklab.hardware import sample_hardware
from mjlab_microduck.ducklab.insights import analyze
from mjlab_microduck.ducklab.store import samples_for
from mjlab_microduck.ducklab.tensorboard_io import load_scalars, moving_average, series_payload
from mjlab_microduck.ducklab.unavailable import metric, unavailable
from mjlab_microduck.ducklab.wandb_io import wandb_status


def tb_last(series: dict[str, list[dict[str, float]]], tag: str) -> float | None:
    pts = series.get(tag) or []
    if not pts:
        return None
    return float(pts[-1]["value"])


def _tb_series(run_dir: Path) -> dict[str, list[dict[str, float]]]:
    scalars = load_scalars(run_dir)
    return {tag: series_payload(series) for tag, series in scalars.items()}


def _physical_bundle(run_dir: Path, run_id: str) -> dict[str, Any]:
    history = samples_for(run_id)
    live_path = run_dir / "ducklab" / "live.json"
    live = None
    if live_path.is_file():
        try:
            live = json.loads(live_path.read_text())
        except Exception:
            live = None
    last_metrics = None
    metrics_path = run_dir / "research_metrics.json"
    if metrics_path.is_file():
        try:
            last_metrics = json.loads(metrics_path.read_text())
        except Exception:
            last_metrics = None
    hist_phys = []
    for sample in history:
        phys = sample.get("physical") or {}
        if phys:
            hist_phys.append({"iteration": sample.get("iteration"), "wall_time": sample.get("wall_time"), **phys})
    last = None
    if live and live.get("physical"):
        last = live["physical"]
    elif hist_phys:
        last = hist_phys[-1]
    elif last_metrics:
        last = last_metrics.get("last") or last_metrics
    return {
        "history": hist_phys,
        "last": last,
        "live": live,
        "research_metrics_file": last_metrics,
        "has_independent_series": bool(hist_phys),
        "config": (live or {}).get("config") or {},
    }


def overview(run_id: str | None = None) -> dict[str, Any]:
    run = None
    if run_id:
        run = describe_run(resolve_run(run_id))
    else:
        runs = list_runs()
        if runs:
            active = newest_active_run()
            run = active or runs[0]
    hw = sample_hardware()
    procs = live_training_processes()
    if run is None:
        return {
            "run": None,
            "metrics": {k: unavailable("no training runs discovered") for k in ("mean_reward", "standing_success", "recovery_success")},
            "hardware": hw,
            "processes": procs,
            "insights": analyze(scalars={}, physical=None, hardware=hw, run_meta=None, live={"training_alive": bool(procs)}),
        }
    run_dir = resolve_run(run["id"])
    series = _tb_series(run_dir)
    physical = _physical_bundle(run_dir, run["id"])
    tb = run["tensorboard"]
    last_phys = physical.get("last") or {}
    reward_first = tb.get("mean_reward_first")
    reward_last = tb.get("mean_reward_last")
    improvement = None
    if reward_first not in (None, 0) and reward_last is not None:
        improvement = (reward_last - reward_first) / abs(reward_first) * 100.0
    insights = analyze(
        scalars=series,
        physical=physical,
        hardware=hw,
        run_meta=run,
        live={"training_alive": bool(procs), "run_is_live": (not run.get("stale")) and bool(procs)},
    )
    duration = tb.get("duration_s")
    last_step = tb.get("last_step")
    fps = tb.get("fps_last")
    remaining = None
    # Remaining time needs a known target iteration; smoke logs often lack it.
    eta = unavailable("target iteration is not stored in TensorBoard for this run", "s")
    transitions = None
    if physical.get("live"):
        transitions = physical["live"].get("transitions")
        if physical["live"].get("eta_s") is not None:
            eta = metric(physical["live"].get("eta_s"), unit="s", source="ducklab_live")
    if transitions is None and last_phys and physical.get("research_metrics_file"):
        transitions = (physical["research_metrics_file"] or {}).get("transitions")
    gpu_util = hw.get("gpu", {}).get("utilization", unavailable("gpu util"))
    return {
        "run": run,
        "experiment_name": metric(run["name"], source="log_dir"),
        "iteration": metric(last_step, source="tensorboard") if last_step is not None else unavailable("no TensorBoard steps"),
        "total_transitions": metric(transitions, source="ducklab_or_research_metrics")
        if transitions is not None
        else unavailable("transition count was not persisted for this historical run"),
        "training_duration_s": metric(duration, unit="s", source="tensorboard") if duration is not None else unavailable("duration unavailable", "s"),
        "estimated_remaining": eta,
        "mean_reward": metric(reward_last, source="Train/mean_reward") if reward_last is not None else unavailable("Train/mean_reward missing"),
        "mean_reward_initial": metric(reward_first, source="Train/mean_reward") if reward_first is not None else unavailable("initial reward missing"),
        "reward_improvement_pct": metric(improvement, unit="%") if improvement is not None else unavailable("cannot compute improvement"),
        "standing_success": metric(last_phys.get("standing_frac"), source="independent_physical")
        if last_phys.get("standing_frac") is not None
        else unavailable("independent standing fraction not logged for this run"),
        "episode_standing_success": metric(last_phys.get("episode_stand_success_rate"), source="independent_physical")
        if last_phys.get("episode_stand_success_rate") is not None
        else (
            metric(last_phys.get("held_stand_ever_frac"), source="research_metrics")
            if last_phys.get("held_stand_ever_frac") is not None
            else unavailable("episode-level standing success not logged")
        ),
        "recovery_success": metric(last_phys.get("recovery_success_rate"), source="independent_physical")
        if last_phys.get("recovery_success_rate") is not None
        else unavailable("recovery success rate not logged; a reset is never counted as recovery"),
        "recovery_events": metric(last_phys.get("recovery_events"), source="research_metrics")
        if last_phys.get("recovery_events") is not None
        else unavailable("recovery event count not logged"),
        "gpu_utilization": gpu_util,
        "fps": metric(fps, unit="steps/s", source="Perf/total_fps") if fps is not None else unavailable("Perf/total_fps missing"),
        "collection_time_s": metric(tb_last(series, "Perf/collection_time"), unit="s", source="Perf/collection_time")
        if tb_last(series, "Perf/collection_time") is not None
        else unavailable("Perf/collection_time missing", "s"),
        "ppo_update_time_s": metric(tb_last(series, "Perf/learning_time"), unit="s", source="Perf/learning_time")
        if tb_last(series, "Perf/learning_time") is not None
        else unavailable("Perf/learning_time missing", "s"),
        "rendering_fps": unavailable("rendering FPS is not logged by the native viewer", "fps"),
        "health": insights["health"],
        "insights": insights["insights"],
        "processes": procs,
        "hardware": hw,
        "physical_available": physical.get("last") is not None,
        "note": "Standing and recovery are independent physical measurements. Reward is not used as a success criterion.",
    }


def live_payload(run_id: str | None = None) -> dict[str, Any]:
    procs = live_training_processes()
    if run_id:
        run = describe_run(resolve_run(run_id))
    else:
        runs = list_runs()
        run = newest_active_run() if runs else None
    if run is None:
        return {
            "available": False,
            "reason": "no runs found",
            "processes": procs,
            "second_simulation": False,
            "native_viewer_preserved": True,
        }
    run_dir = resolve_run(run["id"])
    physical = _physical_bundle(run_dir, run["id"])
    live = physical.get("live")
    if not live:
        return {
            "available": False,
            "reason": "This run has no DuckLab live snapshot. Historical TensorBoard metrics are still readable. Per-duck state is published only by a trainer started after DuckLab logging was added. DuckLab does not start a second simulation.",
            "run": run,
            "processes": procs,
            "second_simulation": False,
            "native_viewer_preserved": True,
            "stale": run.get("stale"),
        }
    age = None
    if live.get("wall_time"):
        import time

        age = time.time() - float(live["wall_time"])
    return {
        "available": True,
        "stale": bool(age is not None and age > 5),
        "age_s": age,
        "run": run,
        "processes": procs,
        "snapshot": live,
        "second_simulation": False,
        "native_viewer_preserved": True,
        "source": "read-only copy of training environment state",
    }


def learning(run_id: str, smooth: int = 1, tags: list[str] | None = None) -> dict[str, Any]:
    run_dir = resolve_run(run_id)
    series = _tb_series(run_dir)
    selected = tags or sorted(series.keys())
    out = {}
    for tag in selected:
        pts = series.get(tag)
        if not pts:
            out[tag] = {"status": "unavailable", "reason": "tag not in this run", "points": []}
            continue
        values = [p["value"] for p in pts]
        sm = moving_average(values, smooth)
        out[tag] = {
            "status": "ok",
            "points": [{"step": pts[i]["step"], "wall_time": pts[i]["wall_time"], "value": values[i], "smooth": sm[i]} for i in range(len(pts))],
        }
    groups = {
        "reward_components": [t for t in series if t.startswith("Episode_Reward/")],
        "ppo": [t for t in series if t.startswith("Loss/") or t.startswith("Policy/") or t.startswith("Train/")],
        "curriculum": [t for t in series if t.startswith("Curriculum/")],
        "performance": [t for t in series if t.startswith("Perf/")],
        "terminations": [t for t in series if t.startswith("Episode_Termination/")],
        "all": sorted(series.keys()),
    }
    return {"run_id": run_id, "tags": groups, "series": out, "smooth": smooth}


def physical_page(run_id: str) -> dict[str, Any]:
    run_dir = resolve_run(run_id)
    bundle = _physical_bundle(run_dir, run_id)
    last = bundle.get("last") or {}
    def m(key, unit=None, reason=None):
        if last.get(key) is None:
            return unavailable(reason or f"{key} not logged for this run", unit)
        return metric(last.get(key), unit=unit, source="independent_physical")
    return {
        "run_id": run_id,
        "instantaneous_standing_fraction": m("standing_frac"),
        "episode_standing_success_rate": m("episode_stand_success_rate")
        if last.get("episode_stand_success_rate") is not None
        else m("held_stand_ever_frac", reason="episode-level hold success not in this log"),
        "height_m": m("height_mean", "m"),
        "tilt_deg": m("tilt_mean_deg", "deg"),
        "foot_contact": m("feet_both_frac"),
        "linear_velocity": m("lin_speed_mean", "m/s"),
        "angular_velocity": m("ang_speed_mean", "rad/s"),
        "joint_speed": m("joint_speed_mean", "rad/s"),
        "stable_standing_duration_s": m("stand_hold_s_max", "s"),
        "history": bundle.get("history") or [],
        "history_status": "ok" if bundle.get("has_independent_series") else "unavailable",
        "history_reason": None if bundle.get("has_independent_series") else "This historical run only stored a final research_metrics.json snapshot, not a time series.",
        "distinction": "standing_frac is the instantaneous fraction of environments that currently satisfy the standing test. Episode success is the fraction of completed episodes that achieved a stable hold.",
        "last": last or None,
    }


def recovery_page(run_id: str) -> dict[str, Any]:
    run_dir = resolve_run(run_id)
    bundle = _physical_bundle(run_dir, run_id)
    last = bundle.get("last") or {}
    def m(key, unit=None):
        if last.get(key) is None:
            return unavailable(f"{key} not logged for this run", unit)
        return metric(last.get(key), unit=unit, source="independent_physical")
    latency = last.get("recovery_latency_s_mean")
    latency_note = "Latency is measured from the fall event inside the same episode."
    if latency is None and last.get("recovery_events") is not None:
        latency_metric = unavailable("historical research_metrics stored recovery counts but not fall-referenced latency", "s")
    else:
        latency_metric = m("recovery_latency_s_mean", "s")
    return {
        "run_id": run_id,
        "genuine_recoveries": m("recovery_events"),
        "recovery_attempts": m("recovery_attempts"),
        "recovery_success_rate": m("recovery_success_rate"),
        "recovery_latency_s": latency_metric,
        "fallen_duration_s": m("fallen_duration_s_mean", "s") if last.get("fallen_duration_s_mean") is not None else m("fallen_frac"),
        "falls_per_sim_minute": m("falls_per_sim_minute"),
        "failed_recoveries": m("failed_recoveries"),
        "reset_events": m("reset_events"),
        "reset_to_stand_events": m("reset_to_stand_events"),
        "term_reasons": last.get("term_reasons") if last.get("term_reasons") is not None else unavailable("termination reasons not logged"),
        "history": bundle.get("history") or [],
        "rules": [
            "A reset into a standing pose is not a physical recovery.",
            latency_note,
            "Recovery requires a fallen-to-standing transition inside one episode.",
        ],
        "last": last or None,
    }


def laziness_page(run_id: str) -> dict[str, Any]:
    run_dir = resolve_run(run_id)
    bundle = _physical_bundle(run_dir, run_id)
    last = bundle.get("last") or {}
    series = _tb_series(run_dir)
    reward = series.get("Train/mean_reward") or []
    def m(key):
        if last.get(key) is None:
            return unavailable(f"{key} not logged for this run")
        return metric(last.get(key), source="independent_physical")
    return {
        "run_id": run_id,
        "ali": m("ali"),
        "ali_given_unsuccessful": m("ali_given_unsuccessful"),
        "unsuccessful_inactivity_duration_s": m("unsuccessful_inactive_duration_s")
        if last.get("unsuccessful_inactive_duration_s") is not None
        else unavailable("duration series requires DuckLab physical logging"),
        "standing_frac": m("standing_frac"),
        "reward_last": metric(reward[-1]["value"], source="Train/mean_reward") if reward else unavailable("reward missing"),
        "history": bundle.get("history") or [],
        "reward_series": reward,
        "notes": [
            "Successful stationary standing at idle command is not laziness.",
            "ALI counts unsuccessful inactivity only.",
            "Reward exploitation warnings are hypotheses, not proven conclusions.",
        ],
        "hypothesis": True,
    }


def compare_runs(run_ids: list[str]) -> dict[str, Any]:
    rows = []
    for rid in run_ids:
        run_dir = resolve_run(rid)
        desc = describe_run(run_dir)
        series = _tb_series(run_dir)
        physical = _physical_bundle(run_dir, rid)
        params = read_params(run_dir)
        reward = series.get("Train/mean_reward") or []
        rows.append(
            {
                "id": rid,
                "name": desc["name"],
                "family": desc["family"],
                "experiment": desc["experiment"],
                "iteration": desc["tensorboard"].get("last_step"),
                "duration_s": desc["tensorboard"].get("duration_s"),
                "mean_reward": desc["tensorboard"].get("mean_reward_last"),
                "fps": desc["tensorboard"].get("fps_last"),
                "transitions": (physical.get("research_metrics_file") or {}).get("transitions")
                or (physical.get("live") or {}).get("transitions"),
                "standing_frac": (physical.get("last") or {}).get("standing_frac"),
                "recovery_events": (physical.get("last") or {}).get("recovery_events"),
                "ali": (physical.get("last") or {}).get("ali"),
                "checkpoints": desc["checkpoints"],
                "params": params,
                "reward_curve": reward,
                "config": physical.get("config") or {},
            }
        )
    diffs = []
    if len(rows) >= 2:
        keys = ["experiment", "family", "iteration", "transitions", "standing_frac", "recovery_events", "ali"]
        for key in keys:
            values = {r["id"]: r.get(key) for r in rows}
            if len(set(json.dumps(v, sort_keys=True) for v in values.values())) > 1:
                diffs.append({"field": key, "values": values})
    return {"runs": rows, "differences": diffs, "axes": ["transitions", "wall_clock", "ppo_iterations"]}


def export_run(run_id: str, fmt: str) -> tuple[str, str, str]:
    run_dir = resolve_run(run_id)
    series = _tb_series(run_dir)
    physical = _physical_bundle(run_dir, run_id)
    payload = {
        "run_id": run_id,
        "tensorboard": series,
        "physical": physical,
        "overview": overview(run_id),
    }
    if fmt == "json":
        return json.dumps(payload), "application/json", f"{run_id.replace('/', '_')}.json"
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["tag", "step", "wall_time", "value"])
    for tag, pts in series.items():
        for p in pts:
            writer.writerow([tag, p["step"], p["wall_time"], p["value"]])
    return buf.getvalue(), "text/csv", f"{run_id.replace('/', '_')}.csv"


def catalog() -> dict[str, Any]:
    return {
        "runs": list_runs(),
        "processes": live_training_processes(),
        "wandb": wandb_status(),
    }
