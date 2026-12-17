"""Auto-pan and zoom camera follower for 1 or 2 hands."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hand_tracker import compute_hand_scale


@dataclass
class CameraFollower:
    """Smoothly pans and zooms the view to keep 1 or 2 hands framed cleanly."""

    cx: float | None = None
    cy: float | None = None
    view_w: float | None = None
    max_zoom: float = 3.2

    def reset(self) -> None:
        self.cx = None
        self.cy = None
        self.view_w = None

    def compute_target(
        self,
        hand_pts_list: list[np.ndarray],
        w: int,
        h: int,
    ) -> tuple[float, float, float]:
        """Find target (cx, cy, view_w) matching the camera aspect ratio around all active hands."""
        if not hand_pts_list:
            return w * 0.5, h * 0.5, float(w)

        aspect = w / max(1.0, float(h))
        min_x = min(float(np.min(pts[:, 0])) for pts in hand_pts_list)
        max_x = max(float(np.max(pts[:, 0])) for pts in hand_pts_list)
        min_y = min(float(np.min(pts[:, 1])) for pts in hand_pts_list)
        max_y = max(float(np.max(pts[:, 1])) for pts in hand_pts_list)

        # Base padding on hand size rather than gap between hands so 2 distant hands don't over-pad
        max_scale = max(compute_hand_scale(pts) for pts in hand_pts_list)
        pad_x = max(36.0, 0.48 * max_scale)
        pad_top = max(44.0, 0.58 * max_scale)
        pad_bot = max(36.0, 0.48 * max_scale)

        req_w = max(1.0, (max_x - min_x) + 2.0 * pad_x)
        req_h = max(1.0, (max_y - min_y) + pad_top + pad_bot)

        # Pick the tightest box in the camera's aspect ratio that fits both width and height
        min_view_w = float(w) / self.max_zoom
        target_w = min(float(w), max(min_view_w, req_w, req_h * aspect))
        target_h = target_w / aspect

        raw_cx = 0.5 * (min_x + max_x)
        raw_cy = 0.5 * ((min_y - pad_top) + (max_y + pad_bot))

        half_w = target_w * 0.5
        half_h = target_h * 0.5
        cx = max(half_w, min(float(w) - half_w, raw_cx))
        cy = max(half_h, min(float(h) - half_h, raw_cy))
        return cx, cy, target_w

    def update(
        self,
        hand_pts_list: list[np.ndarray],
        w: int,
        h: int,
        dt: float,
    ) -> tuple[float, float, float]:
        """Step smooth pan/zoom and return (x0, y0, zoom) for rendering."""
        tcx, tcy, tw = self.compute_target(hand_pts_list, w, h)
        if self.cx is None or self.cy is None or self.view_w is None:
            self.cx, self.cy, self.view_w = tcx, tcy, tw
        else:
            dt_clamped = max(1e-3, min(0.2, dt))
            if not hand_pts_list:
                tau_pan, tau_zoom = 0.45, 0.45
            else:
                tau_pan = 0.16
                # zoom out quickly if a second hand enters, zoom back in gently
                tau_zoom = 0.14 if tw > self.view_w else 0.35
            a_pan = 1.0 - math.exp(-dt_clamped / tau_pan)
            a_zoom = 1.0 - math.exp(-dt_clamped / tau_zoom)
            self.cx += (tcx - self.cx) * a_pan
            self.cy += (tcy - self.cy) * a_pan
            self.view_w += (tw - self.view_w) * a_zoom

        aspect = w / max(1.0, float(h))
        vw = max(float(w) / self.max_zoom, min(float(w), self.view_w))
        vh = vw / aspect
        x0 = max(0.0, min(float(w) - vw, self.cx - vw * 0.5))
        y0 = max(0.0, min(float(h) - vh, self.cy - vh * 0.5))
        zoom = float(w) / vw
        return x0, y0, zoom
