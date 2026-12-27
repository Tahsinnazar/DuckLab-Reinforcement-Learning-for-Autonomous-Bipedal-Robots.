"""Select the X11 GLFW library before mujoco.viewer imports glfw.

On this Wayland session the default GLFW backend failed to load libdecor and
opened an undecorated window with no maximize button. The bundled X11 library
lets the desktop draw a normal title bar. mjlab imports glfw as a side effect,
so this must run before any mjlab / mujoco.viewer import.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def prefer_x11_glfw() -> str | None:
    os.environ["PYGLFW_LIBRARY_VARIANT"] = "x11"
    existing = os.environ.get("PYGLFW_LIBRARY")
    if existing:
        return existing
    candidates: list[Path] = []
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / "glfw" / "x11" / "libglfw.so")
    candidates.extend(Path(sys.prefix).glob("lib/python*/site-packages/glfw/x11/libglfw.so"))
    for cand in candidates:
        if cand.is_file():
            os.environ["PYGLFW_LIBRARY"] = str(cand)
            return str(cand)
    return None
