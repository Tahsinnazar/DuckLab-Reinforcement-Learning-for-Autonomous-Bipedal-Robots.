"""Compare research_metrics.json files across experiments/seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev


KEYS = (
    "standing_frac",
    "stand_success_rate",
    "recovery_events",
    "ali",
    "ali_given_unsuccessful",
    "fall_events",
    "reset_events",
    "height_mean",
    "tilt_mean_deg",
)


def load_runs(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        data = json.loads(p.read_text())
        last = data.get("last", data.get("metrics", data))
        last["_path"] = str(p)
        rows.append(last)
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for k in KEYS:
        vals = [float(r[k]) for r in rows if k in r]
        if not vals:
            continue
        out[k] = {
            "n": len(vals),
            "mean": mean(vals),
            "std": pstdev(vals) if len(vals) > 1 else 0.0,
            "values": vals,
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("metrics", nargs="+", help="research_metrics.json or eval json files")
    p.add_argument("--out", default="logs/research_baseline/compare.json")
    args = p.parse_args()
    rows = load_runs([Path(x) for x in args.metrics])
    summary = {"runs": rows, "summary": summarize(rows)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["summary"], indent=2))


if __name__ == "__main__":
    main()
