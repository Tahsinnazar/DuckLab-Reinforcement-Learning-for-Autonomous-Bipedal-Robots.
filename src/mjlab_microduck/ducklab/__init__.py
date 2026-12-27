"""DuckLab: local research analytics for Microduck training.

This package reads real logs, live snapshots, and hardware counters. It does
not step the simulator, change PPO, or invent missing metrics.
"""

from mjlab_microduck.ducklab.unavailable import UNAVAILABLE, metric, unavailable

__all__ = ["UNAVAILABLE", "metric", "unavailable"]
