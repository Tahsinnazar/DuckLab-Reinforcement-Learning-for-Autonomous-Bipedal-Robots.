"""Deterministic research insight engine.

Every conclusion includes the comparison windows and the measurements that
produced it. Reward alone is never treated as success.
"""

from __future__ import annotations

import math
from typing import Any


STATUSES = ("improving", "deteriorating", "stable", "insufficient_data", "unavailable")


def _finite(values: list[float]) -> list[float]:
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def window_means(values: list[float], frac: float = 0.2) -> dict[str, Any]:
    vals = _finite(values)
    n = len(vals)
    if n < 8:
        return {"status": "insufficient_data", "n": n, "early": None, "late": None, "delta": None, "pct": None}
    w = max(3, int(round(n * frac)))
    early = vals[:w]
    late = vals[-w:]
    early_m = sum(early) / len(early)
    late_m = sum(late) / len(late)
    delta = late_m - early_m
    pct = (delta / abs(early_m) * 100.0) if abs(early_m) > 1e-9 else None
    return {
        "status": "ok",
        "n": n,
        "window": w,
        "early_mean": early_m,
        "late_mean": late_m,
        "delta": delta,
        "pct": pct,
        "early_span": [0, w - 1],
        "late_span": [n - w, n - 1],
    }


def classify(values: list[float] | None, *, higher_is_better: bool = True, rel: float = 0.05, abs_eps: float = 1e-4) -> dict[str, Any]:
    if values is None:
        return {"status": "unavailable", "reason": "series missing"}
    stats = window_means(values)
    if stats["status"] != "ok":
        return {**stats, "status": "insufficient_data"}
    delta = stats["delta"]
    scale = max(abs(stats["early_mean"]), abs_eps)
    changed = abs(delta) > max(abs_eps, rel * scale)
    if not changed:
        status = "stable"
    else:
        improved = delta > 0 if higher_is_better else delta < 0
        status = "improving" if improved else "deteriorating"
    return {**stats, "status": status, "higher_is_better": higher_is_better}


def _series_values(series: list[dict[str, Any]] | None) -> list[float] | None:
    if not series:
        return None
    return [float(p["value"]) for p in series]


def analyze(
    *,
    scalars: dict[str, list[dict[str, Any]]],
    physical: dict[str, Any] | None,
    hardware: dict[str, Any] | None,
    run_meta: dict[str, Any] | None,
    live: dict[str, Any] | None,
) -> dict[str, Any]:
    insights: list[dict[str, Any]] = []
    health: dict[str, Any] = {}

    reward = scalars.get("Train/mean_reward")
    health["mean_reward"] = classify(_series_values(reward), higher_is_better=True)
    health["episode_length"] = classify(_series_values(scalars.get("Train/mean_episode_length")), higher_is_better=True)
    health["value_loss"] = classify(_series_values(scalars.get("Loss/value")), higher_is_better=False)
    health["entropy"] = classify(_series_values(scalars.get("Loss/entropy")), higher_is_better=True)
    health["fps"] = classify(_series_values(scalars.get("Perf/total_fps")), higher_is_better=True)

    stand_series = None
    recovery_series = None
    tilt_series = None
    ali_series = None
    if physical and physical.get("history"):
        hist = physical["history"]
        stand_series = [p.get("standing_frac") for p in hist if p.get("standing_frac") is not None]
        recovery_series = [p.get("recovery_success_rate") for p in hist if p.get("recovery_success_rate") is not None]
        tilt_series = [p.get("tilt_mean_deg") for p in hist if p.get("tilt_mean_deg") is not None]
        ali_series = [p.get("ali") for p in hist if p.get("ali") is not None]
    health["standing_frac"] = classify(stand_series, higher_is_better=True) if stand_series else {"status": "unavailable", "reason": "independent standing series not logged for this run"}
    health["recovery"] = classify(recovery_series, higher_is_better=True) if recovery_series else {"status": "unavailable", "reason": "recovery series not logged for this run"}
    health["tilt"] = classify(tilt_series, higher_is_better=False) if tilt_series else {"status": "unavailable", "reason": "tilt series not logged"}
    health["ali"] = classify(ali_series, higher_is_better=False) if ali_series else {"status": "unavailable", "reason": "ALI series not logged"}

    # Numerical instability
    for tag in ("Loss/value", "Loss/surrogate", "Train/mean_reward", "Loss/entropy"):
        vals = _series_values(scalars.get(tag)) or []
        bad = [v for v in vals if not math.isfinite(v)]
        if bad:
            insights.append(
                {
                    "id": "numerical_instability",
                    "severity": "critical",
                    "title": "Numerical instability",
                    "claim": f"{tag} contains non-finite values.",
                    "hypothesis": False,
                    "evidence": {"tag": tag, "nonfinite_count": len(bad), "n": len(vals)},
                }
            )

    # Stale / missing data
    if run_meta:
        if run_meta.get("tensorboard", {}).get("n_tags", 0) == 0:
            insights.append(
                {
                    "id": "missing_training_data",
                    "severity": "warning",
                    "title": "Missing training data",
                    "claim": "No TensorBoard scalars were found in this run directory.",
                    "hypothesis": False,
                    "evidence": {"run": run_meta.get("id")},
                }
            )
        elif run_meta.get("stale") and live and live.get("run_is_live"):
            insights.append(
                {
                    "id": "stale_training_data",
                    "severity": "warning",
                    "title": "Stale training data",
                    "claim": "This run looks like the active training job, but its event file has not been updated recently.",
                    "hypothesis": False,
                    "evidence": {"age_s": run_meta.get("age_s"), "run": run_meta.get("id")},
                }
            )

    reward_h = health["mean_reward"]
    stand_h = health["standing_frac"]
    if reward_h.get("status") == "improving" and stand_h.get("status") in {"stable", "deteriorating", "unavailable", "insufficient_data"}:
        insights.append(
            {
                "id": "reward_without_physics",
                "severity": "warning",
                "title": "Reward rose without measured physical improvement",
                "claim": "Mean reward improved, but independent standing did not show a matching improvement. This is not treated as task success.",
                "hypothesis": True,
                "evidence": {"reward": reward_h, "standing": stand_h},
            }
        )

    tilt_h = health["tilt"]
    if tilt_h.get("status") == "deteriorating":
        insights.append(
            {
                "id": "increasing_instability",
                "severity": "warning",
                "title": "Increasing movement instability",
                "claim": "Mean body tilt increased between the early and late windows.",
                "hypothesis": False,
                "evidence": {"tilt": tilt_h},
            }
        )

    rec_h = health["recovery"]
    if stand_h.get("status") == "improving" or rec_h.get("status") == "improving":
        insights.append(
            {
                "id": "physical_capability_up",
                "severity": "info",
                "title": "Standing or recovery capability improved",
                "claim": "Independent physical metrics improved in the late window versus the early window.",
                "hypothesis": False,
                "evidence": {"standing": stand_h, "recovery": rec_h},
            }
        )

    if reward_h.get("status") == "stable" and stand_h.get("status") in {"stable", "unavailable"}:
        if reward_h.get("n", 0) >= 8:
            insights.append(
                {
                    "id": "behavioral_stagnation",
                    "severity": "info",
                    "title": "Behavioral stagnation",
                    "claim": "Reward is stable and independent standing is not improving.",
                    "hypothesis": stand_h.get("status") == "unavailable",
                    "evidence": {"reward": reward_h, "standing": stand_h},
                }
            )

    # Timeout / episode configuration
    cfg = (physical or {}).get("config") or {}
    timeout = cfg.get("fallen_timeout_s")
    episode_s = cfg.get("episode_length_s")
    if timeout is not None and episode_s is not None and timeout > episode_s:
        insights.append(
            {
                "id": "invalid_timeout",
                "severity": "warning",
                "title": "Fallen timeout exceeds episode duration",
                "claim": "A fallen robot can time out the episode before the fallen timer can fire.",
                "hypothesis": False,
                "evidence": {"fallen_timeout_s": timeout, "episode_length_s": episode_s},
            }
        )
    if timeout is not None and timeout < 0.5:
        insights.append(
            {
                "id": "short_timeout",
                "severity": "info",
                "title": "Very short fallen timeout",
                "claim": "A timeout below 0.5 s can reset a fallen robot before a physical recovery is possible. Resets are not recoveries.",
                "hypothesis": False,
                "evidence": {"fallen_timeout_s": timeout},
            }
        )

    if hardware:
        for alert in hardware.get("alerts") or []:
            insights.append(
                {
                    "id": f"hardware_{alert.get('kind')}",
                    "severity": "warning",
                    "title": str(alert.get("kind")).replace("_", " "),
                    "claim": alert.get("detail"),
                    "hypothesis": bool(alert.get("hypothesis")),
                    "evidence": alert,
                }
            )

    # ALI vs success
    last_phys = (physical or {}).get("last") or {}
    if last_phys.get("ali") is not None and last_phys.get("standing_frac") is not None:
        if last_phys["standing_frac"] > 0.8 and last_phys["ali"] > 0.2:
            insights.append(
                {
                    "id": "ali_conflict",
                    "severity": "warning",
                    "title": "ALI high while standing fraction is high",
                    "claim": "Successful stationary standing must not be classified as laziness. Recheck the inactivity mask if this persists.",
                    "hypothesis": True,
                    "evidence": {"ali": last_phys.get("ali"), "standing_frac": last_phys.get("standing_frac")},
                }
            )

    if not insights:
        insights.append(
            {
                "id": "no_strong_signal",
                "severity": "info",
                "title": "No strong automatic finding",
                "claim": "Available windows did not trigger a named detector. Missing physical series stay unavailable rather than inferred from reward.",
                "hypothesis": False,
                "evidence": {"health": {k: v.get("status") for k, v in health.items()}},
            }
        )

    return {"health": health, "insights": insights}
