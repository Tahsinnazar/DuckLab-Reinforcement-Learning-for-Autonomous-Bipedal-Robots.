"""Repository paths used by DuckLab."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "mjlab_microduck").is_dir():
            return parent
    return Path.cwd()


ROOT = repo_root()
LOGS = ROOT / "logs"
WANDB = ROOT / "wandb"
DUCKLAB_DATA = LOGS / "ducklab"
DB_PATH = DUCKLAB_DATA / "ducklab.sqlite"
FRONTEND_DIST = ROOT / "ducklab" / "web" / "dist"
