"""Read local W&B run folders. Never prints credentials."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mjlab_microduck.ducklab.paths import WANDB


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def auth_available() -> bool:
    netrc = Path.home() / ".netrc"
    if netrc.is_file():
        try:
            text = netrc.read_text()
        except OSError:
            return False
        return "api.wandb.ai" in text or "wandb.ai" in text
    return False


def discover_wandb_runs() -> list[dict[str, Any]]:
    if not WANDB.is_dir():
        return []
    runs = []
    for folder in sorted(WANDB.iterdir()):
        if not folder.is_dir():
            continue
        name = folder.name
        if not (name.startswith("run-") or name.startswith("offline-run-")):
            continue
        meta = _read_json(folder / "files" / "wandb-metadata.json")
        summary = _read_json(folder / "files" / "wandb-summary.json")
        config = _read_json(folder / "files" / "config.yaml")  # often yaml; ignore if fail
        if not config:
            cfg_path = folder / "files" / "config.yaml"
            config = {"_note": "config.yaml present" if cfg_path.is_file() else "no config"}
        ckpts = sorted(p.name for p in (folder / "files").glob("model_*.pt")) if (folder / "files").is_dir() else []
        runs.append(
            {
                "id": name,
                "path": str(folder),
                "offline": name.startswith("offline-run-"),
                "program": meta.get("program"),
                "checkpoints": ckpts,
                "summary_keys": sorted(k for k in summary.keys() if not str(k).startswith("_"))[:80],
                "has_summary": bool(summary),
            }
        )
    return runs


def wandb_status() -> dict[str, Any]:
    return {
        "local_runs": len(discover_wandb_runs()),
        "authenticated": auth_available(),
        "online_optional_env": "DUCKLAB_WANDB_ONLINE=1",
        "credentials_exposed": False,
        "note": "Local TensorBoard remains available without internet. Online W&B uses the existing account only when requested.",
    }
