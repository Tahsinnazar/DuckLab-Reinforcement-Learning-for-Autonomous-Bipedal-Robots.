"""Live training dashboard.

The native MuJoCo viewer is used in passive mode: it copies snapshot
qpos/qvel and calls mj_forward. It never calls env.step, never writes
actions, and never resets environments.

mjlab's NativeMujocoViewer and ViserPlayViewer both step the environment
from BaseViewer._step_physics; they are play tools, not training observers.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import subprocess
import threading
import time

from mjlab_microduck.research_baseline.glfw_backend import prefer_x11_glfw

# Wayland GLFW fell back to an undecorated window here (no maximize button).
# The X11 library lets the desktop draw a normal title bar.
prefer_x11_glfw()

import mujoco
import mujoco.viewer
import numpy as np

from mjlab_microduck.research_baseline.camera import (
    ViewerCamera,
    compact_qpos,
    pick_duck_index,
)
from mjlab_microduck.research_baseline.snapshot import SnapshotHub, TrainingSnapshot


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
        self.camera = ViewerCamera()
        self.env_idx = 0
        self.display_count = 4
        self._thread: threading.Thread | None = None
        self._closed = threading.Event()
        self._window_prepared = False
        self._maximize_attempts = 0
        self._last_frame = time.time()
        self._mouse_down = False
        self._mouse_dragged = False
        self._mouse_press_xy = (0.0, 0.0)
        self._duck_positions: list[np.ndarray] = []
        self._duck_ids: list[int] = []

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

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._closed.is_set()

    def wait_until_closed(self) -> None:
        if self._thread is not None:
            self._thread.join()

    def _key_callback(self, key: int) -> None:
        # GLFW keys: do not touch the training env.
        action = self.camera.handle_key(key)
        if action in {"next", "prev", "focus"}:
            self.env_idx = self._duck_ids[self.camera.selected] if self._duck_ids else self.camera.selected
        elif key in (ord("P"), ord("p")):
            self.hub.request_pause(not self.hub.pause_requested())
        elif key in (ord("M"), ord("m")):
            self._maximize_window()
        elif key == 256:  # ESC stops training and saves; Q is camera down.
            self.hub.request_stop()

    def _poll_keys(self) -> tuple[dict[str, bool], bool]:
        # launch_passive owns the GLFW window on another thread, so key hold
        # state is read from the X11 keymap instead of glfw.get_current_context().
        keys, shift, mouse = _x11_input_state()
        self._poll_mouse(mouse)
        return keys, shift

    def _poll_mouse(self, mouse: dict[str, float | bool] | None) -> None:
        if not mouse:
            return
        pressed = bool(mouse["left"])
        x = float(mouse["x"])
        y = float(mouse["y"])
        if pressed and not self._mouse_down:
            self._mouse_down = True
            self._mouse_dragged = False
            self._mouse_press_xy = (x, y)
        elif pressed and self._mouse_down:
            dx = x - self._mouse_press_xy[0]
            dy = y - self._mouse_press_xy[1]
            if (dx * dx + dy * dy) > 16.0:
                self._mouse_dragged = True
        elif (not pressed) and self._mouse_down:
            self._mouse_down = False
            if not self._mouse_dragged:
                self._select_clicked_duck(x, y, float(mouse["width"]), float(mouse["height"]))

    def _select_clicked_duck(self, x: float, y: float, width: float, height: float) -> None:
        picked = pick_duck_index(
            (x, height - y),
            (0.0, 0.0, width, height),
            self.camera,
            self._duck_positions,
        )
        if picked is None:
            return
        self.camera.select(picked, len(self._duck_positions) or self.display_count)
        self.camera.focus_selected()
        if self._duck_ids:
            self.env_idx = self._duck_ids[self.camera.selected]

    def _run_viewer(self) -> None:
        last_snap = TrainingSnapshot()
        try:
            self.viewer = mujoco.viewer.launch_passive(
                self.mjm,
                self.mjd,
                key_callback=self._key_callback,
                show_left_ui=False,
                show_right_ui=False,
            )
            if self.viewer is None:
                return
            self.camera.reset(self.display_count)
            self.camera.apply(self.viewer.cam)
            self._maximize_window()
            dt = 1.0 / self.frame_rate
            while not self._closed.is_set() and self.viewer.is_running():
                snap = self.hub.read()
                if snap.qpos is not None:
                    last_snap = snap
                # Keep rendering the last real snapshot after training ends.
                if last_snap.qpos is None and not snap.alive:
                    break
                try:
                    self._sync(last_snap if last_snap.qpos is not None else snap)
                except Exception:
                    pass
                time.sleep(dt)
            if last_snap.status in {"running", "paused"} and not self._closed.is_set():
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
        visible = max(1, int(snap.display_count or self.display_count))
        extras_q = snap.extra_qpos[:visible] or [snap.qpos]
        extras_v = snap.extra_qvel[:visible] or [snap.qvel]
        origins = snap.extra_origins[:visible]
        ids = snap.extra_ids[:visible] or list(range(len(extras_q)))
        visual_q = []
        for k, qpos in enumerate(extras_q):
            origin = origins[k] if k < len(origins) else None
            visual_q.append(compact_qpos(qpos, origin, k, len(extras_q)))
        self.camera.visible_count = len(visual_q)
        self.camera.selected %= max(len(visual_q), 1)
        selected_q = visual_q[self.camera.selected]
        selected_v = extras_v[self.camera.selected] if self.camera.selected < len(extras_v) else snap.qvel
        self.mjd.qpos[:nq] = selected_q[:nq]
        if selected_v is not None:
            self.mjd.qvel[:nv] = selected_v[: min(nv, selected_v.shape[0])]
        mujoco.mj_forward(self.mjm, self.mjd)
        # Extra robots: render-only geoms, no physics step.
        self.viewer.user_scn.ngeom = 0
        roots = []
        maxgeom = int(getattr(self.viewer.user_scn, "maxgeom", 0) or 0)
        for k, qpos in enumerate(visual_q):
            roots.append(qpos[:3].copy())
            if k == self.camera.selected:
                continue
            if maxgeom and self.viewer.user_scn.ngeom >= maxgeom:
                break
            qvel = extras_v[k] if k < len(extras_v) else None
            self.vd.qpos[:nq] = qpos[:nq]
            if qvel is not None:
                self.vd.qvel[:nv] = qvel[: min(nv, qvel.shape[0])]
            mujoco.mj_forward(self.mjm, self.vd)
            mujoco.mjv_addGeoms(
                self.mjm, self.vd, self.vopt, self.pert, self.catmask, self.viewer.user_scn
            )
        self._duck_positions = roots
        self._duck_ids = ids
        now = time.time()
        dt = max(now - self._last_frame, 1e-3)
        self._last_frame = now
        previous_distance = self.camera.distance
        self.camera.sync_from_viewer(self.viewer.cam)
        if abs(self.camera.distance - previous_distance) > 0.03:
            self.camera.auto_distance = False
        keys, shift = self._poll_keys()
        self.camera.update(dt, keys=keys, duck_positions=roots, shift=shift)
        self.camera.apply(self.viewer.cam)
        selected_id = ids[self.camera.selected] if ids else self.camera.selected
        overlay_l = (
            "Status\nDuck\nCamera\nIter\nTransitions\nFPS\nElapsed\nETA\nGPU MiB\n"
            "Height\nTilt\nHold\nALI\nALI|fail\nStand\nRecoveries\nFalls\nResets\nEpisode"
        )
        m = snap.metrics
        overlay_r = (
            f"{snap.status}{(' — ' + snap.status_reason) if snap.status_reason else ''}\n"
            f"{selected_id}\n"
            f"{self.camera.mode}\n"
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
        if not self._window_prepared and self._maximize_attempts < 45:
            self._maximize_attempts += 1
            self._maximize_window()
        self.viewer.sync()

    def _maximize_window(self) -> None:
        """Ask the desktop to maximize the MuJoCo window."""
        wid = _find_mujoco_x11_window()
        if wid is None:
            return
        if _x11_maximize(wid):
            self._window_prepared = True


def _x11_input_state() -> tuple[dict[str, bool], bool, dict[str, float | bool] | None]:
    keys = {name: False for name in ("w", "a", "s", "d", "q", "e")}
    shift = False
    mouse = None
    wid = _find_mujoco_x11_window()
    lib_name = ctypes.util.find_library("X11") or "libX11.so.6"
    try:
        x11 = ctypes.cdll.LoadLibrary(lib_name)
    except OSError:
        return keys, shift, mouse
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    x11.XKeysymToKeycode.restype = ctypes.c_ubyte
    x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x11.XQueryPointer.restype = ctypes.c_int
    x11.XQueryPointer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint),
    ]
    x11.XGetGeometry.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_uint),
    ]
    display_name = os.environ.get("DISPLAY", ":0").encode()
    dpy = x11.XOpenDisplay(display_name)
    if not dpy:
        return keys, shift, mouse
    try:
        keymap = ctypes.create_string_buffer(32)
        x11.XQueryKeymap(dpy, keymap)

        def down(keysym: int) -> bool:
            code = int(x11.XKeysymToKeycode(dpy, keysym))
            return bool(keymap.raw[code >> 3] & (1 << (code & 7)))

        keys = {
            "w": down(ord("w")),
            "a": down(ord("a")),
            "s": down(ord("s")),
            "d": down(ord("d")),
            "q": down(ord("q")),
            "e": down(ord("e")),
        }
        shift = down(0xFFE1) or down(0xFFE2)  # Shift_L / Shift_R
        if wid is not None:
            root = ctypes.c_ulong()
            child = ctypes.c_ulong()
            root_x = ctypes.c_int()
            root_y = ctypes.c_int()
            win_x = ctypes.c_int()
            win_y = ctypes.c_int()
            mask = ctypes.c_uint()
            x11.XQueryPointer(
                dpy,
                wid,
                ctypes.byref(root),
                ctypes.byref(child),
                ctypes.byref(root_x),
                ctypes.byref(root_y),
                ctypes.byref(win_x),
                ctypes.byref(win_y),
                ctypes.byref(mask),
            )
            geom_root = ctypes.c_ulong()
            gx = ctypes.c_int()
            gy = ctypes.c_int()
            gw = ctypes.c_uint()
            gh = ctypes.c_uint()
            bw = ctypes.c_uint()
            depth = ctypes.c_uint()
            x11.XGetGeometry(
                dpy,
                wid,
                ctypes.byref(geom_root),
                ctypes.byref(gx),
                ctypes.byref(gy),
                ctypes.byref(gw),
                ctypes.byref(gh),
                ctypes.byref(bw),
                ctypes.byref(depth),
            )
            mouse = {
                "left": bool(mask.value & 0x100),
                "x": float(win_x.value),
                "y": float(win_y.value),
                "width": float(gw.value),
                "height": float(gh.value),
            }
    except Exception:
        pass
    finally:
        x11.XCloseDisplay(dpy)
    return keys, shift, mouse


def _find_mujoco_x11_window() -> int | None:
    env = os.environ.copy()
    env.setdefault("DISPLAY", ":0")
    try:
        tree = subprocess.check_output(
            ["xwininfo", "-root", "-tree"],
            text=True,
            env=env,
            timeout=0.8,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None
    for line in tree.splitlines():
        if "MuJoCo" not in line and "mujoco" not in line.lower():
            continue
        token = line.strip().split()[0]
        if token.startswith("0x"):
            return int(token, 16)
    return None


class _XClientMessageEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("window", ctypes.c_ulong),
        ("message_type", ctypes.c_ulong),
        ("format", ctypes.c_int),
        ("data", ctypes.c_long * 5),
    ]


class _XEvent(ctypes.Union):
    _fields_ = [("type", ctypes.c_int), ("xclient", _XClientMessageEvent), ("pad", ctypes.c_long * 24)]


def _x11_maximize(wid: int) -> bool:
    lib_name = ctypes.util.find_library("X11") or "libX11.so.6"
    try:
        x11 = ctypes.cdll.LoadLibrary(lib_name)
    except OSError:
        return False
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x11.XDefaultRootWindow.restype = ctypes.c_ulong
    x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x11.XInternAtom.restype = ctypes.c_ulong
    x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    x11.XSendEvent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_long,
        ctypes.c_void_p,
    ]
    x11.XMapRaised.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x11.XFlush.argtypes = [ctypes.c_void_p]
    display_name = os.environ.get("DISPLAY", ":0").encode()
    dpy = x11.XOpenDisplay(display_name)
    if not dpy:
        return False
    try:
        root = x11.XDefaultRootWindow(dpy)
        wm_state = x11.XInternAtom(dpy, b"_NET_WM_STATE", False)
        max_horz = x11.XInternAtom(dpy, b"_NET_WM_STATE_MAXIMIZED_HORZ", False)
        max_vert = x11.XInternAtom(dpy, b"_NET_WM_STATE_MAXIMIZED_VERT", False)
        event = _XEvent()
        event.xclient.type = 33  # ClientMessage
        event.xclient.serial = 0
        event.xclient.send_event = 1
        event.xclient.display = dpy
        event.xclient.window = wid
        event.xclient.message_type = wm_state
        event.xclient.format = 32
        event.xclient.data[0] = 1  # _NET_WM_STATE_ADD
        event.xclient.data[1] = max_horz
        event.xclient.data[2] = max_vert
        event.xclient.data[3] = 1
        mask = (1 << 20) | (1 << 19)  # Redirect | Notify
        x11.XSendEvent(dpy, root, False, mask, ctypes.byref(event))
        x11.XMapRaised(dpy, wid)
        x11.XFlush(dpy)
        return True
    except Exception:
        return False
    finally:
        x11.XCloseDisplay(dpy)
