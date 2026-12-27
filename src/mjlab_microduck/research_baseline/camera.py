"""Read-only viewer camera and compact visual layout.

Physical env origins stay on the training grid. The viewer remaps copied
qpos onto a tighter display grid so ducks are easier to inspect. Camera
motion runs on the viewer thread and never steps the trainer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

PHYSICAL_SPACING_M = 2.0
VISUAL_SPACING_M = 0.70
MOVE_SPEED_M_S = 1.8
FAST_MULTIPLIER = 3.2
CAMERA_MODES = ("closeup", "third_person", "top", "population")


def grid_shape(visible_count: int) -> tuple[int, int]:
    n = max(1, int(visible_count))
    cols = max(1, math.ceil(math.sqrt(n)))
    rows = max(1, math.ceil(n / cols))
    return rows, cols


def visual_origin(index: int, visible_count: int, spacing: float = VISUAL_SPACING_M) -> np.ndarray:
    rows, cols = grid_shape(visible_count)
    i = max(0, int(index))
    row, col = divmod(i, cols)
    x = (col - 0.5 * (cols - 1)) * spacing
    y = (row - 0.5 * (rows - 1)) * spacing
    return np.array([x, y, 0.0], dtype=np.float64)


def compact_qpos(
    qpos: np.ndarray,
    physical_origin: np.ndarray | None,
    visual_index: int,
    visible_count: int,
    spacing: float = VISUAL_SPACING_M,
) -> np.ndarray:
    """Keep local pose; replace the physical env origin with a compact slot."""
    out = np.array(qpos, dtype=np.float64, copy=True)
    origin = np.zeros(3, dtype=np.float64) if physical_origin is None else np.asarray(physical_origin, dtype=np.float64)
    local = out[:3] - origin[:3]
    out[:3] = visual_origin(visual_index, visible_count, spacing) + local
    return out


def camera_distance_for_visible(visible_count: int, measured_span_m: float | None = None) -> float:
    rows, cols = grid_shape(visible_count)
    grid_span = math.hypot(max(cols - 1, 0) * VISUAL_SPACING_M, max(rows - 1, 0) * VISUAL_SPACING_M)
    span = max(grid_span, float(measured_span_m or 0.0))
    if visible_count <= 1:
        return 1.35
    return max(1.6, 1.5 + 1.25 * span)


def mode_distance(mode: str, visible_count: int, measured_span_m: float | None = None) -> float:
    if mode == "closeup":
        return 0.85
    if mode == "third_person":
        return 1.55
    if mode == "top":
        return max(2.2, camera_distance_for_visible(visible_count, measured_span_m))
    return camera_distance_for_visible(visible_count, measured_span_m)


def camera_basis(azimuth_deg: float, elevation_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    forward = np.array(
        [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
        dtype=np.float64,
    )
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= max(float(np.linalg.norm(up)), 1e-9)
    forward /= max(float(np.linalg.norm(forward)), 1e-9)
    return forward, right, up


@dataclass
class ViewerCamera:
    mode: str = "population"
    selected: int = 0
    lookat: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    azimuth: float = 90.0
    elevation: float = -22.0
    distance: float = 4.0
    follow: bool = True
    auto_distance: bool = True
    visible_count: int = 1

    def reset(self, visible_count: int | None = None) -> None:
        if visible_count is not None:
            self.visible_count = max(1, int(visible_count))
        self.mode = "population"
        self.follow = True
        self.auto_distance = True
        self.azimuth = 90.0
        self.elevation = -22.0
        self.distance = camera_distance_for_visible(self.visible_count)
        self.lookat[:] = 0.0

    def set_mode(self, mode: str) -> None:
        if mode not in CAMERA_MODES:
            return
        self.mode = mode
        self.follow = True
        self.auto_distance = True
        if mode == "top":
            self.elevation = -89.0
            self.azimuth = 90.0
        elif mode == "third_person":
            self.elevation = -12.0
        elif mode == "closeup":
            self.elevation = -10.0
        elif mode == "population":
            self.elevation = -22.0
            self.azimuth = 90.0
        self.distance = mode_distance(mode, self.visible_count)

    def select(self, index: int, visible_count: int | None = None) -> None:
        n = max(1, int(visible_count or self.visible_count))
        self.visible_count = n
        self.selected = int(index) % n

    def next_duck(self, step: int = 1) -> None:
        self.select(self.selected + step, self.visible_count)

    def focus_selected(self) -> None:
        self.set_mode("closeup")

    def population_view(self) -> None:
        self.set_mode("population")

    def handle_key(self, key: int) -> str | None:
        """Apply a discrete shortcut. Continuous WASD is handled in update()."""
        if key in (ord("F"), ord("f")):
            self.focus_selected()
            return "focus"
        if key in (ord("N"), ord("n")):
            self.next_duck(1)
            return "next"
        if key in (ord("B"), ord("b")):
            self.next_duck(-1)
            return "prev"
        if key in (ord("G"), ord("g")):
            self.population_view()
            return "population"
        if key in (ord("R"), ord("r")):
            self.reset(self.visible_count)
            return "reset"
        if key == ord("1"):
            self.set_mode("closeup")
            return "closeup"
        if key == ord("2"):
            self.set_mode("third_person")
            return "third_person"
        if key == ord("3"):
            self.set_mode("top")
            return "top"
        if key == ord("4"):
            self.set_mode("population")
            return "population"
        return None

    def sync_from_viewer(self, cam) -> None:
        self.azimuth = float(cam.azimuth)
        self.elevation = float(cam.elevation)
        self.distance = float(cam.distance)
        self.lookat[:] = np.asarray(cam.lookat, dtype=np.float64)

    def update(
        self,
        dt: float,
        *,
        keys: dict[str, bool],
        duck_positions: list[np.ndarray],
        shift: bool = False,
    ) -> None:
        n = max(1, len(duck_positions) or self.visible_count)
        self.visible_count = n
        self.selected %= n
        speed = MOVE_SPEED_M_S * (FAST_MULTIPLIER if shift else 1.0) * max(dt, 1e-3)
        moving = any(keys.get(k) for k in ("w", "a", "s", "d", "q", "e"))
        if moving:
            self.follow = False
            forward, right, _up = camera_basis(self.azimuth, self.elevation)
            flat_fwd = np.array([forward[0], forward[1], 0.0], dtype=np.float64)
            if float(np.linalg.norm(flat_fwd)) < 1e-6:
                flat_fwd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            flat_fwd /= np.linalg.norm(flat_fwd)
            if keys.get("w"):
                self.lookat += flat_fwd * speed
            if keys.get("s"):
                self.lookat -= flat_fwd * speed
            if keys.get("d"):
                self.lookat += right * speed
            if keys.get("a"):
                self.lookat -= right * speed
            if keys.get("e"):
                self.lookat[2] += speed
            if keys.get("q"):
                self.lookat[2] -= speed
            return

        if not self.follow or not duck_positions:
            return
        pts = np.stack(duck_positions, axis=0)
        if self.mode == "population" or self.mode == "top":
            target = pts.mean(axis=0)
            span = float(np.linalg.norm(pts - target, axis=-1).max()) if len(pts) > 1 else 0.0
            desired = mode_distance(self.mode, len(pts), span)
        else:
            target = np.asarray(duck_positions[self.selected], dtype=np.float64)
            desired = mode_distance(self.mode, 1)
        alpha = min(1.0, 8.0 * max(dt, 1e-3))
        self.lookat = (1.0 - alpha) * self.lookat + alpha * target
        if self.auto_distance:
            self.distance = (1.0 - alpha) * self.distance + alpha * desired

    def apply(self, cam) -> None:
        cam.lookat[:] = self.lookat
        cam.azimuth = self.azimuth
        cam.elevation = self.elevation
        cam.distance = self.distance


def pick_duck_index(
    click_xy: tuple[float, float],
    viewport: tuple[float, float, float, float],
    cam: ViewerCamera,
    duck_positions: list[np.ndarray],
    max_px: float = 48.0,
) -> int | None:
    """Pick the duck whose projected root is closest to the click."""
    if not duck_positions:
        return None
    left, bottom, width, height = viewport
    if width <= 1 or height <= 1:
        return None
    cx, cy = click_xy
    forward, right, up = camera_basis(cam.azimuth, cam.elevation)
    eye = cam.lookat - forward * cam.distance
    best_i = None
    best_d = max_px
    aspect = width / height
    fov = math.radians(45.0)
    for i, pos in enumerate(duck_positions):
        rel = np.asarray(pos, dtype=np.float64) - eye
        z = float(np.dot(rel, forward))
        if z <= 0.05:
            continue
        x = float(np.dot(rel, right))
        y = float(np.dot(rel, up))
        ndc_x = (x / z) / (math.tan(fov / 2.0) * aspect)
        ndc_y = (y / z) / math.tan(fov / 2.0)
        sx = left + (ndc_x * 0.5 + 0.5) * width
        sy = bottom + (ndc_y * 0.5 + 0.5) * height
        dist = math.hypot(sx - cx, sy - cy)
        if dist < best_d:
            best_d = dist
            best_i = i
    return best_i
