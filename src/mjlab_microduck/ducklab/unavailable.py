"""Helpers that keep missing measurements explicit."""

from __future__ import annotations

from typing import Any

UNAVAILABLE = "unavailable"


def unavailable(reason: str, unit: str | None = None) -> dict[str, Any]:
    return {
        "value": None,
        "status": UNAVAILABLE,
        "reason": reason,
        "unit": unit,
    }


def metric(
    value: Any,
    *,
    unit: str | None = None,
    source: str | None = None,
    status: str = "ok",
    reason: str | None = None,
) -> dict[str, Any]:
    if value is None:
        return unavailable(reason or "metric not present in this run", unit=unit)
    return {
        "value": value,
        "status": status,
        "reason": reason,
        "unit": unit,
        "source": source,
    }
