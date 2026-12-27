"""Viewer camera, compact layout, and shortcut tests. No GPU training."""

from __future__ import annotations

import numpy as np

from mjlab_microduck.research_baseline.camera import (
    VISUAL_SPACING_M,
    ViewerCamera,
    camera_distance_for_visible,
    compact_qpos,
    visual_origin,
)
from mjlab_microduck.research_baseline.constants import CHECKPOINT_INTERVAL, DEFAULT_MAX_ITERATIONS


def test_default_training_budget_and_checkpoint_interval():
    assert DEFAULT_MAX_ITERATIONS == 10_000
    assert CHECKPOINT_INTERVAL == 250


def test_visual_spacing_is_tighter_than_physical_grid():
    a = visual_origin(0, 4)
    b = visual_origin(1, 4)
    assert abs(float(np.linalg.norm(a[:2] - b[:2])) - VISUAL_SPACING_M) < 1e-9
    assert VISUAL_SPACING_M < 2.0


def test_compact_qpos_preserves_local_pose():
    qpos = np.array([2.1, -0.2, 0.12, 1.0], dtype=np.float64)
    origin = np.array([2.0, 0.0, 0.0], dtype=np.float64)
    out = compact_qpos(qpos, origin, 1, 4)
    visual = visual_origin(1, 4)
    assert np.allclose(out[:3] - visual, qpos[:3] - origin)
    assert out[3] == 1.0


def test_camera_distance_tracks_visible_count():
    assert camera_distance_for_visible(100) > camera_distance_for_visible(32)
    assert camera_distance_for_visible(70) > camera_distance_for_visible(32)


def test_shortcuts_select_focus_population_and_reset():
    cam = ViewerCamera()
    cam.reset(8)
    assert cam.handle_key(ord("N")) == "next"
    assert cam.selected == 1
    assert cam.handle_key(ord("B")) == "prev"
    assert cam.selected == 0
    assert cam.handle_key(ord("F")) == "focus"
    assert cam.mode == "closeup"
    assert cam.handle_key(ord("G")) == "population"
    assert cam.mode == "population"
    cam.lookat[:] = 3.0
    assert cam.handle_key(ord("R")) == "reset"
    assert cam.mode == "population"
    assert np.allclose(cam.lookat, 0.0)
    assert cam.handle_key(ord("1")) == "closeup"
    assert cam.handle_key(ord("2")) == "third_person"
    assert cam.handle_key(ord("3")) == "top"
    assert cam.handle_key(ord("4")) == "population"


def test_wasd_and_qe_move_camera_and_shift_is_faster():
    cam = ViewerCamera()
    cam.reset(4)
    ducks = [visual_origin(i, 4) + np.array([0.0, 0.0, 0.12]) for i in range(4)]
    start = cam.lookat.copy()
    cam.update(0.1, keys={"w": True}, duck_positions=ducks, shift=False)
    slow = float(np.linalg.norm(cam.lookat - start))
    cam.lookat[:] = start
    cam.update(0.1, keys={"w": True}, duck_positions=ducks, shift=True)
    fast = float(np.linalg.norm(cam.lookat - start))
    assert slow > 0.0
    assert fast > slow
    z0 = float(cam.lookat[2])
    cam.update(0.1, keys={"e": True}, duck_positions=ducks)
    assert cam.lookat[2] > z0
    cam.update(0.1, keys={"q": True}, duck_positions=ducks)
    assert cam.lookat[2] < z0 + 1e-6
