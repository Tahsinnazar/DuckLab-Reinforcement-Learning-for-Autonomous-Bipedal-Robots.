"""Live training dashboard.

The native MuJoCo viewer is used in passive mode: it copies snapshot
qpos/qvel and calls mj_forward. It never calls env.step, never writes
actions, and never resets environments.

mjlab's NativeMujocoViewer and ViserPlayViewer both step the environment
from BaseViewer._step_physics; they are play tools, not training observers.
"""

from __future__ import annotations

import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

from mjlab_microduck.research_baseline.snapshot import SnapshotHub, TrainingSnapshot

CAMERA_PRESETS = {
    "front": dict(azimuth=90.0, elevation=-10.0, distance=1.2),
    "rear": dict(azimuth=270.0, elevation=-10.0, distance=1.2),
    "side": dict(azimuth=0.0, elevation=-10.0, distance=1.2),
    "top": dict(azimuth=90.0, elevation=-89.0, distance=1.6),
}


class LiveDashboard:
    def __init__(self, mj_model: mujoco.MjModel, hub: SnapshotHub, frame_rate: float = 30.0):
        self.mjm = mj_model
        self.hub = hub
        self.frame_rate = frame_rate
        self.mjd = mujoco.MjData(mj_model)
        self.vd = mujoco.MjData(mj_model)
        self.vopt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.catmask = mujoco.mjtCatBit.mjCAT_DYNAMIC.value
        self.viewer = None
        self._follow = True
        self._preset = "side"
        self.env_idx = 0
        self.display_count = 1
        self._thread: threading.Thread | None = None
        self._closed = threading.Event()

    def start(self) -> None:
        # Metrics live in the MuJoCo overlay. A Tk window on a side thread
        # aborted the process with Tcl_AsyncDelete after training finished.
        self._thread = threading.Thread(target=self._run_viewer, name="rb-viewer", daemon=True)
        self._thread.start()

    def close(self) -> None:
        # Close the GLFW viewer on the viewer thread. Closing it from the
        # training thread caused a SIGSEGV after an otherwise successful run.
        self._closed.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _key_callback(self, key: int) -> None:
        # GLFW keys: do not touch the training env.
        # 49-56 = '1'-'8' display counts / env; letters for presets.
        if key in (ord("F"), ord("f")):
            self._apply_preset("front")
        elif key in (ord("B"), ord("b")):
            self._apply_preset("rear")
        elif key in (ord("G"), ord("g")):
            self._apply_preset("side")
        elif key in (ord("T"), ord("t")):
            self._apply_preset("top")
        elif key in (ord("C"), ord("c")):
            self._follow = not self._follow
        elif key == 262:  # RIGHT
            self.env_idx += 1
        elif key == 263:  # LEFT
            self.env_idx = max(0, self.env_idx - 1)
        elif key in (ord("1"), ord("4"), ord("8")):
            self.display_count = int(chr(key))
        elif key in (ord("Q"), ord("q"), 256):  # ESC
            self.hub.request_stop()

    def _apply_preset(self, name: str) -> None:
        self._preset = name
        if self.viewer is None:
            return
        p = CAMERA_PRESETS[name]
        self.viewer.cam.azimuth = p["azimuth"]
        self.viewer.cam.elevation = p["elevation"]
        self.viewer.cam.distance = p["distance"]

    def _run_viewer(self) -> None:
        try:
            self.viewer = mujoco.viewer.launch_passive(
                self.mjm,
                self.mjd,
                key_callback=self._key_callback,
                show_left_ui=True,
                show_right_ui=True,
            )
            if self.viewer is None:
                return
            self._apply_preset(self._preset)
            dt = 1.0 / self.frame_rate
            while not self._closed.is_set() and self.viewer.is_running():
                snap = self.hub.read()
                if not snap.alive:
                    break
                try:
                    self._sync(snap)
                except Exception:
                    pass
                time.sleep(dt)
            if not self._closed.is_set():
                self.hub.request_stop()
        finally:
            if self.viewer is not None:
                try:
                    self.viewer.close()
                except Exception:
                    pass
                self.viewer = None

    def _sync(self, snap: TrainingSnapshot) -> None:
        if snap.qpos is None or self.viewer is None:
            return
        nq = min(self.mjm.nq, snap.qpos.shape[0])
        nv = min(self.mjm.nv, snap.qvel.shape[0] if snap.qvel is not None else 0)
        self.mjd.qpos[:nq] = snap.qpos[:nq]
        if snap.qvel is not None:
            self.mjd.qvel[:nv] = snap.qvel[:nv]
        mujoco.mj_forward(self.mjm, self.mjd)
        if self._follow:
            # Track trunk if present, else look at first body.
            body = 1 if self.mjm.nbody > 1 else 0
            self.viewer.cam.lookat[:] = self.mjd.xpos[body]
        # Extra robots: render-only geoms, no physics step.
        self.viewer.user_scn.ngeom = 0
        extras = snap.extra_qpos[1 : self.display_count]
        extra_v = snap.extra_qvel[1 : self.display_count]
        for qpos, qvel in zip(extras, extra_v):
            self.vd.qpos[:nq] = qpos[:nq]
            if qvel is not None:
                self.vd.qvel[:nv] = qvel[: min(nv, qvel.shape[0])]
            mujoco.mj_forward(self.mjm, self.vd)
            mujoco.mjv_addGeoms(
                self.mjm, self.vd, self.vopt, self.pert, self.catmask, self.viewer.user_scn
            )
        overlay_l = (
            "Iter\nTransitions\nFPS\nElapsed\nETA\nGPU MiB\n"
            "Height\nTilt\nHold\nALI\nALI|fail\nStand\nRecoveries\nFalls\nResets\nEpisode"
        )
        m = snap.metrics
        overlay_r = (
            f"{snap.iteration}/{snap.total_iterations}\n"
            f"{snap.transitions}\n"
            f"{snap.fps:.0f}\n"
            f"{snap.elapsed_s:.1f} s\n"
            f"{snap.eta_s:.1f} s\n"
            f"{snap.gpu_mem_mb:.0f}\n"
            f"{m.get('height_mean', 0):.3f} m\n"
            f"{m.get('tilt_mean_deg', 0):.1f} deg\n"
            f"{m.get('stand_hold_s_max', 0):.2f} s\n"
            f"{m.get('ali', 0):.3f}\n"
            f"{m.get('ali_given_unsuccessful', 0):.3f}\n"
            f"{m.get('standing_frac', 0):.3f}\n"
            f"{int(m.get('recovery_events', 0))}\n"
            f"{int(m.get('fall_events', 0))}\n"
            f"{int(m.get('reset_events', 0))}\n"
            f"{m.get('episode_time_s', 0):.2f} s"
        )
        self.viewer.set_texts(
            (
                mujoco.mjtFontScale.mjFONTSCALE_150.value,
                mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
                overlay_l,
                overlay_r,
            )
        )
        self.viewer.sync()
