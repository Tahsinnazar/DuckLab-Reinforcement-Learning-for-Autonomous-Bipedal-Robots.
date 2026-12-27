"""CPU/GPU telemetry via NVML and psutil. Dashboard process stays off the GPU."""

from __future__ import annotations

import time
from typing import Any

import psutil

from mjlab_microduck.ducklab.unavailable import metric, unavailable

_NVML = None
_NVML_ERROR: str | None = None
_LAST_CLOCKS: list[float] = []
_LAST_TEMPS: list[float] = []


def _nvml():
    global _NVML, _NVML_ERROR
    if _NVML is not None or _NVML_ERROR is not None:
        return _NVML
    try:
        import pynvml

        pynvml.nvmlInit()
        _NVML = pynvml
        return _NVML
    except Exception as exc:
        _NVML_ERROR = str(exc)
        return None


def sample_hardware() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    cpu = psutil.cpu_percent(interval=None)
    out: dict[str, Any] = {
        "wall_time": time.time(),
        "cpu_percent": metric(cpu, unit="%", source="psutil"),
        "ram_used_gb": metric(vm.used / 1024**3, unit="GiB", source="psutil"),
        "ram_total_gb": metric(vm.total / 1024**3, unit="GiB", source="psutil"),
        "ram_percent": metric(vm.percent, unit="%", source="psutil"),
        "swap_used_gb": metric(swap.used / 1024**3, unit="GiB", source="psutil"),
        "swap_percent": metric(swap.percent, unit="%", source="psutil"),
        "gpu": {},
        "alerts": [],
    }
    nv = _nvml()
    if nv is None:
        reason = _NVML_ERROR or "NVML unavailable"
        for key in (
            "name",
            "utilization",
            "memory_used_mb",
            "memory_total_mb",
            "temperature_c",
            "power_w",
            "clock_sm_mhz",
            "clock_mem_mhz",
        ):
            out["gpu"][key] = unavailable(reason)
        out["alerts"].append({"kind": "nvml_unavailable", "detail": reason})
        return out
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(0)
        name = nv.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode()
        util = nv.nvmlDeviceGetUtilizationRates(handle)
        mem = nv.nvmlDeviceGetMemoryInfo(handle)
        temp = float(nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU))
        try:
            power = nv.nvmlDeviceGetPowerUsage(handle) / 1000.0
        except Exception:
            power = None
        try:
            clock_sm = float(nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM))
        except Exception:
            clock_sm = None
        try:
            clock_mem = float(nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM))
        except Exception:
            clock_mem = None
        used_mb = mem.used / 1024**2
        total_mb = mem.total / 1024**2
        out["gpu"] = {
            "name": metric(name, source="nvml"),
            "utilization": metric(float(util.gpu), unit="%", source="nvml"),
            "memory_used_mb": metric(used_mb, unit="MiB", source="nvml"),
            "memory_total_mb": metric(total_mb, unit="MiB", source="nvml"),
            "temperature_c": metric(temp, unit="C", source="nvml"),
            "power_w": metric(power, unit="W", source="nvml") if power is not None else unavailable("power sensor unavailable", "W"),
            "clock_sm_mhz": metric(clock_sm, unit="MHz", source="nvml") if clock_sm is not None else unavailable("SM clock unavailable", "MHz"),
            "clock_mem_mhz": metric(clock_mem, unit="MHz", source="nvml") if clock_mem is not None else unavailable("memory clock unavailable", "MHz"),
        }
        _LAST_TEMPS.append(temp)
        if clock_sm is not None:
            _LAST_CLOCKS.append(clock_sm)
        del _LAST_TEMPS[:-30]
        del _LAST_CLOCKS[:-30]
        if used_mb / max(total_mb, 1) >= 0.90:
            out["alerts"].append(
                {
                    "kind": "memory_pressure",
                    "detail": f"VRAM {used_mb:.0f}/{total_mb:.0f} MiB",
                    "hypothesis": False,
                }
            )
        if vm.percent >= 90:
            out["alerts"].append({"kind": "memory_pressure", "detail": f"RAM {vm.percent:.0f}%", "hypothesis": False})
        if len(_LAST_TEMPS) >= 8 and len(_LAST_CLOCKS) >= 8:
            if max(_LAST_TEMPS[-8:]) >= 83 and _LAST_CLOCKS[-1] < 0.85 * max(_LAST_CLOCKS[-8:]):
                out["alerts"].append(
                    {
                        "kind": "thermal_throttling",
                        "detail": "High temperature with a drop in SM clock versus the recent window.",
                        "hypothesis": True,
                        "temps": _LAST_TEMPS[-8:],
                        "clocks": _LAST_CLOCKS[-8:],
                    }
                )
        if float(util.gpu) >= 98 and cpu < 25:
            out["alerts"].append(
                {
                    "kind": "gpu_bound",
                    "detail": "GPU utilization is saturated while CPU is not.",
                    "hypothesis": True,
                }
            )
        if cpu >= 90 and float(util.gpu) < 40:
            out["alerts"].append(
                {
                    "kind": "cpu_bottleneck",
                    "detail": "CPU is saturated while GPU utilization is modest.",
                    "hypothesis": True,
                }
            )
    except Exception as exc:
        out["gpu"]["error"] = unavailable(str(exc))
        out["alerts"].append({"kind": "nvml_error", "detail": str(exc)})
    return out
