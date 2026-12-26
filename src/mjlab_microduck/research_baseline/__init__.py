"""Isolated Lazy Duck research baseline.

This package wraps the original Microduck configs. It does not modify
upstream task files, V1 (`research/`), V2 (`research_v2/`), or V3
(`research_v3/`).
"""

from mjlab_microduck.research_baseline.env_cfg import (
    EXPERIMENTS,
    make_experiment_cfgs,
)

__all__ = ["EXPERIMENTS", "make_experiment_cfgs"]
