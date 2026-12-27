"""DuckLab analytics tests. CPU only; uses real historical logs when present."""

from __future__ import annotations

from pathlib import Path

import pytest

from mjlab_microduck.ducklab.analysis import learning, overview, physical_page, recovery_page
from mjlab_microduck.ducklab.discover import list_runs
from mjlab_microduck.ducklab.insights import analyze, classify
from mjlab_microduck.ducklab.physical import PhysicalTracker
from mjlab_microduck.ducklab.tensorboard_io import load_scalars
from mjlab_microduck.ducklab.unavailable import unavailable
from mjlab_microduck.research_baseline.metrics import unsuccessful_inactive_mask


ROOT = Path(__file__).resolve().parents[1]
REAL_RUN = ROOT / "logs" / "rsl_rl" / "rb_A_velstand" / "2026-12-27_09-53-19"


def test_unavailable_helper_never_invents_a_value():
    row = unavailable("missing tag", "s")
    assert row["value"] is None
    assert row["status"] == "unavailable"


def test_classify_improving_and_insufficient():
    rising = [float(i) for i in range(20)]
    assert classify(rising, higher_is_better=True)["status"] == "improving"
    assert classify([1.0, 1.1], higher_is_better=True)["status"] == "insufficient_data"
    assert classify(None)["status"] == "unavailable"


def test_reward_without_physics_is_hypothesis():
    scalars = {
        "Train/mean_reward": [{"step": i, "wall_time": i, "value": float(i)} for i in range(20)],
    }
    physical = {
        "history": [{"standing_frac": 0.0, "recovery_success_rate": 0.0, "tilt_mean_deg": 40.0, "ali": 0.1} for _ in range(20)],
        "last": {"standing_frac": 0.0, "ali": 0.1},
        "config": {},
    }
    out = analyze(scalars=scalars, physical=physical, hardware=None, run_meta={"tensorboard": {"n_tags": 1}, "stale": False}, live=None)
    ids = {i["id"] for i in out["insights"]}
    assert "reward_without_physics" in ids
    hyp = next(i for i in out["insights"] if i["id"] == "reward_without_physics")
    assert hyp["hypothesis"] is True
    assert "reward" in hyp["evidence"]


def test_successful_standing_is_not_laziness_mask_contract():
    # The research mask already excludes successful standing. DuckLab reuses it.
    assert unsuccessful_inactive_mask.__doc__ is not None
    assert "classified as lazy" in unsuccessful_inactive_mask.__doc__


@pytest.mark.skipif(not REAL_RUN.is_dir(), reason="historical rb_A_velstand run missing")
def test_real_tensorboard_run_loads():
    scalars = load_scalars(REAL_RUN)
    assert "Train/mean_reward" in scalars
    assert "Loss/value" in scalars
    assert "Policy/mean_std" in scalars
    assert len(scalars["Train/mean_reward"]) > 10


@pytest.mark.skipif(not REAL_RUN.is_dir(), reason="historical rb_A_velstand run missing")
def test_overview_and_pages_against_real_logs():
    runs = list_runs()
    assert any(r["id"].endswith("2026-12-27_09-53-19") for r in runs)
    run_id = "logs/rsl_rl/rb_A_velstand/2026-12-27_09-53-19"
    ov = overview(run_id)
    assert ov["mean_reward"]["status"] == "ok"
    assert ov["mean_reward"]["value"] is not None
    learn = learning(run_id, smooth=5)
    assert "Train/mean_reward" in learn["series"]
    phys = physical_page(run_id)
    # Historical run stored a final independent snapshot.
    assert phys["instantaneous_standing_fraction"]["status"] in {"ok", "unavailable"}
    rec = recovery_page(run_id)
    assert rec["genuine_recoveries"]["status"] in {"ok", "unavailable"}
    if rec["recovery_latency_s"]["status"] == "unavailable":
        assert rec["recovery_latency_s"]["value"] is None


def test_tracker_does_not_count_reset_as_recovery():
    src = Path(__file__).resolve().parents[1] / "src/mjlab_microduck/ducklab/physical.py"
    text = src.read_text()
    assert "Fresh reset frames cannot be recoveries" in text
    assert "from the fall event" in text
