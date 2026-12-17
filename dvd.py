"""DVD bounce, multi-hand pinch grab/fling physics, and X11 floating window control."""

from __future__ import annotations

import ctypes
import math
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from hand_tracker import compute_hand_scale
from visuals import CustomFontRenderer


def detect_grab_gesture(pts: np.ndarray, was_grabbed: str | None = None) -> str | None:
    """Return 'pinch' or None based on thumb-index pinch."""
    scale = compute_hand_scale(pts)
    pinch_dist = float(np.linalg.norm(pts[4] - pts[8]))
    pinch_thresh = (0.36 if was_grabbed == "pinch" else 0.28) * scale
    if pinch_dist < pinch_thresh:
        return "pinch"
    return None


@dataclass
class WindowFlingPhysics:
    """DVD screensaver bounce + hand grab/stop/fling physics with adjustable friction."""

    x: float = 120.0
    y: float = 120.0
    vx: float = 260.0
    vy: float = 210.0
    friction: float = 0.4
    active_grabs: dict[int, tuple[str, np.ndarray]] = field(default_factory=dict)
    grab_history: list[tuple[float, float, float]] = field(default_factory=list)
    cum_drag: tuple[float, float] = (0.0, 0.0)
    regrab_until: float = 0.0

    def reset_motion(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.vx = 260.0
        self.vy = 210.0
        self.active_grabs.clear()
        self.grab_history.clear()
        self.cum_drag = (0.0, 0.0)
        self.regrab_until = 0.0

    def adjust_friction(self, delta: float) -> None:
        self.friction = max(0.0, min(4.0, round(self.friction + delta, 1)))

    def step(
        self,
        observed_hands: list[tuple[int, np.ndarray]],
        now: float,
        dt: float,
        frame_w: int,
        frame_h: int,
        win_w: int,
        win_h: int,
        screen_w: int,
        screen_h: int,
    ) -> tuple[int, int, dict[int, str]]:
        """Update window position/velocity from hand grab/fling or DVD edge bouncing."""
        dt_s = max(1e-3, min(0.15, dt))
        max_x = max(0.0, float(screen_w - win_w))
        max_y = max(0.0, float(screen_h - win_h))
        # Match X/Y drag sensitivity to each axis's screen travel vs camera aspect ratio
        gain_x = max(0.8, min(2.4, max_x / max(1.0, 0.70 * float(frame_w))))
        gain_y = max(0.8, min(2.4, max_y / max(1.0, 0.70 * float(frame_h))))
        hands_by_tid = dict(observed_hands)

        next_grabs: dict[int, tuple[str, np.ndarray | None]] = {}
        for tid, (prev_mode, prev_pos) in self.active_grabs.items():
            pts_arr = hands_by_tid.get(tid)
            if pts_arr is None:
                continue
            gesture = detect_grab_gesture(pts_arr, was_grabbed=prev_mode)
            if gesture is not None:
                next_grabs[tid] = (gesture, prev_pos)

        if now >= self.regrab_until:
            for tid, pts_arr in observed_hands:
                if tid in next_grabs:
                    continue
                gesture = detect_grab_gesture(pts_arr, was_grabbed=None)
                if gesture is not None:
                    next_grabs[tid] = (gesture, None)

        if next_grabs:
            deltas: list[np.ndarray] = []
            updated_grabs: dict[int, tuple[str, np.ndarray]] = {}
            for tid, (mode, prev_pos) in next_grabs.items():
                pts_arr = hands_by_tid[tid]
                hand_c = 0.5 * (pts_arr[0] + pts_arr[9])
                if prev_pos is not None:
                    deltas.append(hand_c - prev_pos)
                updated_grabs[tid] = (mode, hand_c)

            if deltas:
                mean_delta = np.mean(deltas, axis=0)
                dx = float(mean_delta[0]) * gain_x
                dy = float(mean_delta[1]) * gain_y
                self.x = max(0.0, min(max_x, self.x + dx))
                self.y = max(0.0, min(max_y, self.y + dy))
                self.cum_drag = (self.cum_drag[0] + dx, self.cum_drag[1] + dy)

            self.grab_history.append((now, self.cum_drag[0], self.cum_drag[1]))
            self.grab_history = [
                (t, x, y) for t, x, y in self.grab_history if now - t <= 0.12
            ]
            self.active_grabs = updated_grabs
            self.vx = 0.0
            self.vy = 0.0
            return (
                int(round(self.x)),
                int(round(self.y)),
                {tid: mode for tid, (mode, _) in self.active_grabs.items()},
            )

        if self.active_grabs:
            recent = [(t, x, y) for t, x, y in self.grab_history if now - t <= 0.10]
            if len(recent) < 2 and len(self.grab_history) >= 2:
                recent = self.grab_history[-2:]
            if len(recent) >= 2:
                t0, x0, y0 = recent[0]
                t1, x1, y1 = recent[-1]
                span = max(1e-3, t1 - t0)
                self.vx = float(np.clip((x1 - x0) / span, -3200.0, 3200.0))
                self.vy = float(np.clip((y1 - y0) / span, -3200.0, 3200.0))
            else:
                self.vx = 0.0
                self.vy = 0.0
            self.active_grabs.clear()
            self.grab_history.clear()
            self.cum_drag = (0.0, 0.0)
            self.regrab_until = now + 0.25

        # Free-flying / DVD bounce with adjustable friction
        if self.friction > 0.0:
            decay = math.exp(-self.friction * dt_s)
            self.vx *= decay
            self.vy *= decay
            if math.hypot(self.vx, self.vy) < 5.0:
                self.vx = 0.0
                self.vy = 0.0

        self.x += self.vx * dt_s
        self.y += self.vy * dt_s

        if self.x <= 0.0:
            self.x = 0.0
            self.vx = abs(self.vx)
        elif self.x >= max_x:
            self.x = max_x
            self.vx = -abs(self.vx)

        if self.y <= 0.0:
            self.y = 0.0
            self.vy = abs(self.vy)
        elif self.y >= max_y:
            self.y = max_y
            self.vy = -abs(self.vy)

        return int(round(self.x)), int(round(self.y)), {}


class X11WindowController:
    """Finds the OpenCV X11 window, floats it on dwm, and moves it without subprocess lag."""

    def __init__(self, win_title: str) -> None:
        self.win_title = win_title
        self._x11: Any = None
        self._dpy: int | None = None
        self._wid: int | None = None
        self._last_pos: tuple[int, int] | None = None
        self.screen_w: int = 1920
        self.screen_h: int = 1080
        self.win_w: int = 640
        self.win_h: int = 480
        self._init_x11()

    def _init_x11(self) -> None:
        try:
            lib = ctypes.cdll.LoadLibrary("libX11.so.6")
            lib.XOpenDisplay.argtypes = [ctypes.c_char_p]
            lib.XOpenDisplay.restype = ctypes.c_void_p
            lib.XCloseDisplay.argtypes = [ctypes.c_void_p]
            lib.XDefaultScreen.argtypes = [ctypes.c_void_p]
            lib.XDisplayWidth.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.XDisplayHeight.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.XMoveWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int]
            lib.XMoveResizeWindow.argtypes = [
                ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint
            ]
            lib.XRaiseWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            lib.XFlush.argtypes = [ctypes.c_void_p]
            lib.XGetGeometry.argtypes = [
                ctypes.c_void_p, ctypes.c_ulong,
                ctypes.POINTER(ctypes.c_ulong),
                ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint),
            ]
            lib.XGetGeometry.restype = ctypes.c_int

            dpy = lib.XOpenDisplay(None)
            if dpy:
                scr = lib.XDefaultScreen(dpy)
                self.screen_w = max(640, int(lib.XDisplayWidth(dpy, scr)))
                self.screen_h = max(480, int(lib.XDisplayHeight(dpy, scr)))
                self._x11 = lib
                self._dpy = dpy
        except Exception:
            self._x11 = None
            self._dpy = None

    def _find_wid(self) -> int | None:
        if self._wid is not None:
            return self._wid
        try:
            out = subprocess.check_output(
                ["xdotool", "search", "--name", f"^{re.escape(self.win_title)}$"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            lines = [ln.strip() for ln in out.splitlines() if ln.strip().isdigit()]
            if lines:
                self._wid = int(lines[-1])
        except Exception:
            pass
        return self._wid

    def enter_floating(self, frame_w: int, frame_h: int) -> tuple[int, int]:
        """Tell dwm to float the window, pick a bounceable size, and return starting (x, y)."""
        self.win_w = min(frame_w, max(420, int(round(self.screen_w * 0.42))))
        self.win_h = max(260, int(round(self.win_w * frame_h / max(1, frame_w))))
        start_x = max(0, (self.screen_w - self.win_w) // 2)
        start_y = max(0, (self.screen_h - self.win_h) // 2)

        wid = self._find_wid()
        if wid is not None:
            try:
                subprocess.run(
                    [
                        "xprop", "-id", str(wid),
                        "-f", "_NET_WM_WINDOW_TYPE", "32a",
                        "-set", "_NET_WM_WINDOW_TYPE", "_NET_WM_WINDOW_TYPE_DIALOG",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                # brief pause so dwm processes the floating hint before the move/resize arrives
                time.sleep(0.03)
            except Exception:
                pass

        if self._x11 is not None and self._dpy is not None and wid is not None:
            self._x11.XMoveResizeWindow(self._dpy, wid, start_x, start_y, self.win_w, self.win_h)
            self._x11.XRaiseWindow(self._dpy, wid)
            self._x11.XFlush(self._dpy)
        else:
            try:
                cv2.resizeWindow(self.win_title, self.win_w, self.win_h)
                cv2.moveWindow(self.win_title, start_x, start_y)
            except cv2.error:
                pass
        self._last_pos = (start_x, start_y)
        return start_x, start_y

    def exit_floating(self) -> None:
        """Clear the floating dialog window-type hint when leaving DVD mode."""
        self._last_pos = None
        wid = self._find_wid()
        if wid is not None:
            try:
                subprocess.run(
                    ["xprop", "-id", str(wid), "-remove", "_NET_WM_WINDOW_TYPE"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            except Exception:
                pass

    def move(self, x: int, y: int) -> None:
        pos = (x, y)
        if pos == self._last_pos:
            return
        self._last_pos = pos
        if self._x11 is not None and self._dpy is not None and self._wid is not None:
            self._x11.XMoveWindow(self._dpy, self._wid, x, y)
            self._x11.XFlush(self._dpy)
        else:
            try:
                cv2.moveWindow(self.win_title, x, y)
            except cv2.error:
                pass

    def get_window_rect(self) -> tuple[int, int, int, int] | None:
        """Return the actual X11 window (x, y, width, height) assigned by the WM."""
        wid = self._find_wid()
        if self._x11 is None or self._dpy is None or wid is None:
            return None
        root = ctypes.c_ulong()
        x = ctypes.c_int()
        y = ctypes.c_int()
        w = ctypes.c_uint()
        h = ctypes.c_uint()
        bw = ctypes.c_uint()
        depth = ctypes.c_uint()
        ok = self._x11.XGetGeometry(
            self._dpy,
            wid,
            ctypes.byref(root),
            ctypes.byref(x),
            ctypes.byref(y),
            ctypes.byref(w),
            ctypes.byref(h),
            ctypes.byref(bw),
            ctypes.byref(depth),
        )
        if ok and w.value > 0 and h.value > 0:
            return int(x.value), int(y.value), int(w.value), int(h.value)
        return None

    def get_window_size(self) -> tuple[int, int] | None:
        """Return the actual X11 window (width, height) assigned by the WM."""
        rect = self.get_window_rect()
        return (rect[2], rect[3]) if rect is not None else None

    def close(self) -> None:
        if self._x11 is not None and self._dpy is not None:
            try:
                self._x11.XCloseDisplay(self._dpy)
            except Exception:
                pass
            self._dpy = None


def draw_grab_indicators(
    frame: np.ndarray,
    active_grabs: dict[int, str],
    observed_pts_by_tid: dict[int, list[tuple[int, int]]],
    text_renderer: CustomFontRenderer,
) -> None:
    """Draw pinch circles and GRAB labels at the thumb-index pinch point for all active grabs."""
    for tid, g_mode in active_grabs.items():
        if tid not in observed_pts_by_tid:
            continue
        g_pts = observed_pts_by_tid[tid]
        gx = (g_pts[4][0] + g_pts[8][0]) // 2
        gy = (g_pts[4][1] + g_pts[8][1]) // 2
        cv2.circle(frame, (gx, gy), 16, (0, 220, 255), 2, lineType=cv2.LINE_AA)
        text_renderer.add(f"GRAB:{g_mode.upper()}", (gx + 20, gy - 8), (0, 220, 255), size=14)
