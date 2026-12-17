"""Visual rendering for hand bones, finger wiremesh, colorblind palettes, and joint labels."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hand_tracker import (
    FINGER_CHAINS,
    KNUCKLE_INDICES,
    KNUCKLE_LABELS,
    LANDMARK_NAMES,
    SHORT_LABELS,
    TIP_INDICES,
    compute_finger_radii,
)

# 5 evenly spaced ribs across the front half of a round finger tube (-90 to +90 deg)
_MESH_SIN_THETA = np.array([-1.0, -0.70710678, 0.0, 0.70710678, 1.0], dtype=float)
_MESH_COS_THETA = np.array([0.0, 0.70710678, 1.0, 0.70710678, 0.0], dtype=float)

# colorblind-safe palette (BGR) for per-finger mode
FINGER_COLORS_CB: dict[str, tuple[int, int, int]] = {
    "palm":   (220, 220, 220),  # Light gray
    "thumb":  (0, 159, 230),    # Orange (#E69F00)
    "index":  (233, 180, 86),   # Sky blue (#56B4E9)
    "middle": (115, 158, 0),    # Bluish green (#009E73)
    "ring":   (66, 228, 240),   # Yellow (#F0E442)
    "pinky":  (167, 121, 204),  # Reddish purple (#CC79A7)
}

COLOR_MODES = ("cb-hands", "cb-cividis", "cb-fingers", "cb-tiers", "cb-tiers-cw")

# base shades (BGR): K1=red, K2=orange, K3=amber, Tip=yellow, varied per finger
_TIER_SHADES: dict[str, list[tuple[int, int, int]]] = {
    "k1": [
        (30, 30, 195),    # thumb K1: deep red
        (40, 60, 225),    # index K1: crimson-red
        (55, 80, 245),    # middle K1: bright red
        (85, 95, 255),    # ring K1: coral-red
        (120, 110, 255),  # pinky K1: light coral
    ],
    "k2": [
        (0, 95, 215),     # thumb K2: burnt orange
        (10, 125, 235),   # index K2: deep orange
        (25, 150, 250),   # middle K2: orange
        (45, 170, 255),   # ring K2: warm orange
        (75, 185, 255),   # pinky K2: peach-orange
    ],
    "k3": [
        (20, 165, 220),   # thumb base: dark amber
        (35, 190, 235),   # index K3: amber
        (55, 210, 245),   # middle K3: gold
        (80, 225, 250),   # ring K3: warm gold
        (110, 235, 255),  # pinky K3: light gold
    ],
    "tip": [
        (40, 210, 240),   # thumb tip: deep yellow
        (65, 225, 245),   # index tip: yellow
        (95, 240, 250),   # middle tip: bright yellow
        (130, 248, 255),  # ring tip: pale yellow
        (165, 255, 255),  # pinky tip: cream yellow
    ],
}

# tier shades (BGR) for second hand in cb-tiers-cw: K1=violet, K2=blue, K3=cyan, Tip=mint
_TIER_SHADES_COOL: dict[str, list[tuple[int, int, int]]] = {
    "k1": [
        (185, 30, 110),   # thumb K1: deep violet
        (205, 50, 130),   # index K1: purple-indigo
        (225, 70, 150),   # middle K1: violet
        (240, 95, 175),   # ring K1: orchid
        (250, 125, 195),  # pinky K1: lavender
    ],
    "k2": [
        (195, 85, 15),    # thumb K2: deep cobalt
        (220, 115, 30),   # index K2: royal blue
        (240, 145, 50),   # middle K2: azure blue
        (250, 170, 80),   # ring K2: sky blue
        (255, 195, 115),  # pinky K2: light blue
    ],
    "k3": [
        (190, 155, 10),   # thumb base: deep teal-cyan
        (215, 185, 25),   # index K3: cyan
        (235, 210, 50),   # middle K3: bright cyan
        (245, 225, 85),   # ring K3: aqua
        (255, 240, 125),  # pinky K3: pale aqua
    ],
    "tip": [
        (170, 210, 60),   # thumb tip: seafoam
        (185, 225, 95),   # index tip: mint
        (205, 240, 130),  # middle tip: bright mint
        (220, 250, 165),  # ring tip: ice mint
        (235, 255, 195),  # pinky tip: pale ice
    ],
}


def _tier_finger_bgr(idx: int, hand_idx: int, cool_warm: bool = False) -> tuple[int, int, int]:
    """Color by joint tier with per-finger variation; optional cool/warm split per hand."""
    if idx == 0:
        return (220, 220, 220)
    finger_idx = (idx - 1) // 4  # 0=thumb .. 4=pinky
    if idx in (2, 5, 9, 13, 17):
        tier = "k1"
    elif idx in (3, 6, 10, 14, 18):
        tier = "k2"
    elif idx in (4, 8, 12, 16, 20):
        tier = "tip"
    else:
        tier = "k3"

    if cool_warm and hand_idx % 2 == 1:
        return _TIER_SHADES_COOL[tier][finger_idx]

    b, g, r = _TIER_SHADES[tier][finger_idx]
    if not cool_warm and hand_idx % 2 == 1:
        return (min(255, b + 35), int(g * 0.85), int(r * 0.85))
    return (b, g, r)


def _lerp_bgr(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def _confidence_bgr(conf: float, hand_idx: int, mode: str) -> tuple[int, int, int]:
    """Map confidence [0.0, 1.0] to a colorblind-friendly BGR ramp."""
    c = max(0.0, min(1.0, conf))

    if mode == "cb-cividis":
        # safe even for severe CVD / monochromacy
        if hand_idx % 2 == 0:
            # Dark Navy (#00204C) -> Slate (#7C7B78) -> Bright Yellow (#FFE945)
            return _lerp_bgr((76, 32, 0), (120, 123, 124), c * 2.0) if c < 0.5 else _lerp_bgr((120, 123, 124), (69, 233, 255), (c - 0.5) * 2.0)
        # Deep Purple (#3B0F70) -> Coral (#DE4968) -> Pale Cyan (#F0F921 / #E5FFCC)
        return _lerp_bgr((112, 15, 59), (104, 73, 222), c * 2.0) if c < 0.5 else _lerp_bgr((104, 73, 222), (245, 245, 160), (c - 0.5) * 2.0)

    # distinct ramps per hand (red-green & blue-yellow safe)
    if hand_idx % 2 == 0:
        # Vermilion (#D55E00) -> Off-white (#EAEAEA) -> Blue (#0072B2)
        return _lerp_bgr((0, 94, 213), (234, 234, 234), c * 2.0) if c < 0.5 else _lerp_bgr((234, 234, 234), (178, 114, 0), (c - 0.5) * 2.0)
    # Magenta (#CC79A7) -> Pale Yellow (#F0E442) -> Teal (#009E73)
    return _lerp_bgr((167, 121, 204), (66, 228, 240), c * 2.0) if c < 0.5 else _lerp_bgr((66, 228, 240), (115, 158, 0), (c - 0.5) * 2.0)


def _finger_for_idx(idx: int) -> str:
    if idx == 0:
        return "palm"
    if 1 <= idx <= 4:
        return "thumb"
    if 5 <= idx <= 8:
        return "index"
    if 9 <= idx <= 12:
        return "middle"
    if 13 <= idx <= 16:
        return "ring"
    return "pinky"


def find_custom_font(explicit: str | None = None) -> str | None:
    """Locate a custom .ttf/.otf font (defaults to an installed Font)."""
    if explicit and Path(explicit).exists():
        return explicit
    try:
        out = subprocess.check_output(
            ["fc-list", ":", "file"], text=True, stderr=subprocess.DEVNULL
        )
        candidates = [
            line.split(":", 1)[0].strip()
            for line in out.splitlines()
            if "nerdfont" in line.lower() and line.split(":", 1)[0].strip().endswith((".ttf", ".otf"))
        ]
        for p in candidates:
            low = Path(p).name.lower()
            if ("regular" in low or "text" in low) and "italic" not in low and "symbols" not in low:
                return p
        if candidates:
            return candidates[0]
        mono = subprocess.check_output(
            ["fc-match", "-f", "%{file}", "monospace"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        if mono and Path(mono).exists():
            return mono
    except Exception:
        pass
    return None


class CustomFontRenderer:
    """Caches Pillow TrueType/OpenType fonts and queues text draws for one fast pass per frame."""

    def __init__(self, font_path: str | None) -> None:
        self.font_path = font_path
        self._cache: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
        self._queue: list[tuple[str, tuple[int, int], tuple[int, int, int], int]] = []

    def _get(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        if size not in self._cache:
            if self.font_path:
                self._cache[size] = ImageFont.truetype(self.font_path, size=size)
            else:
                self._cache[size] = ImageFont.load_default()
        return self._cache[size]

    def add(self, text: str, org: tuple[int, int], bgr: tuple[int, int, int], size: int = 13) -> None:
        self._queue.append((text, org, bgr, size))

    def flush(self, frame: np.ndarray) -> None:
        if not self._queue:
            return
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for text, (x, y), (b, g, r), size in self._queue:
            font = self._get(size)
            rgb = (r, g, b)
            # Crisp 1px dark outline for readability over any background
            draw.text((x, y), text, font=font, fill=rgb, stroke_width=2, stroke_fill=(15, 15, 15))
        frame[:] = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        self._queue.clear()


def _joint_bgr(
    idx: int,
    conf: float,
    hand_idx: int,
    color_mode: str,
) -> tuple[int, int, int]:
    """Pick the right color for a joint based on the active color mode."""
    if color_mode == "cb-fingers":
        return FINGER_COLORS_CB[_finger_for_idx(idx)]
    if color_mode in ("cb-tiers", "cb-tiers-cw"):
        return _tier_finger_bgr(idx, hand_idx, cool_warm=(color_mode == "cb-tiers-cw"))
    return _confidence_bgr(conf, hand_idx, color_mode)


def _scale_bgr(bgr: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """Brighten or darken a color by a multiplier."""
    return (
        max(0, min(255, int(round(bgr[0] * factor)))),
        max(0, min(255, int(round(bgr[1] * factor)))),
        max(0, min(255, int(round(bgr[2] * factor)))),
    )


def _compute_finger_mesh_stations(
    pts_arr: np.ndarray,
    z_px: np.ndarray | None,
    radii: np.ndarray,
    chain: tuple[int, int, int, int],
) -> list[tuple[np.ndarray, np.ndarray | None, int, float]]:
    """Build cross-section rings from base to rounded fingertip to wrap a finger in a 3D tube."""
    p = pts_arr[list(chain)]
    segs = np.diff(p, axis=0)
    seg_lens = np.linalg.norm(segs, axis=1)

    # if a bone looks super short (pointing at camera), borrow direction from another segment
    fallback_dir = pts_arr[9] - pts_arr[0]
    for s_i in range(3):
        if seg_lens[s_i] > 2.0:
            fallback_dir = segs[s_i]
            break
    fb_norm = float(np.linalg.norm(fallback_dir))
    fallback_unit = (fallback_dir / fb_norm) if fb_norm > 1e-4 else np.array([0.0, -1.0], dtype=float)

    dirs = [
        (segs[s_i] / float(seg_lens[s_i])) if seg_lens[s_i] > 1.5 else fallback_unit
        for s_i in range(3)
    ]

    # smooth the direction across each knuckle so the sleeve bends cleanly without pinching
    t_joints: list[np.ndarray] = [dirs[0], dirs[1], dirs[2], dirs[2]]
    for k in (1, 2):
        s_vec = dirs[k - 1] + dirs[k]
        s_norm = float(np.linalg.norm(s_vec))
        t_joints[k] = (s_vec / s_norm) if s_norm > 0.35 else dirs[k]
    n_joints = [np.array([-t[1], t[0]], dtype=float) for t in t_joints]

    # tilt each ring based on depth (z) so pointing toward/away from the camera looks round
    tilts: list[float] = []
    for s_i in range(3):
        r_mid = 0.5 * float(radii[s_i] + radii[s_i + 1])
        if z_px is not None:
            dz = float(z_px[chain[s_i + 1]] - z_px[chain[s_i]])
            seg_3d = math.hypot(float(seg_lens[s_i]), dz)
            raw_tilt = -dz / max(seg_3d, 1.0)
            if abs(raw_tilt) < 0.18:
                raw_tilt = math.copysign(0.18, raw_tilt if abs(raw_tilt) > 1e-3 else 1.0)
        else:
            raw_tilt = 0.20
        foreshort = min(1.0, float(seg_lens[s_i]) / max(1.0, 2.0 * r_mid))
        mag = abs(raw_tilt) * foreshort + 0.90 * (1.0 - foreshort)
        tilts.append(max(-0.92, min(0.92, math.copysign(mag, raw_tilt))))

    def make_ring(
        center: np.ndarray,
        t_vec: np.ndarray,
        n_vec: np.ndarray,
        radius: float,
        tilt: float,
        is_joint: bool,
        joint_idx: int,
    ) -> tuple[np.ndarray, np.ndarray | None, int, float]:
        lat = np.outer(_MESH_SIN_THETA, n_vec * radius)
        ax = np.outer(_MESH_COS_THETA, t_vec * (tilt * radius))
        front = center + lat + ax
        back = (center + lat - ax) if is_joint else None
        return front, back, joint_idx, radius

    stations: list[tuple[np.ndarray, np.ndarray | None, int, float]] = [
        make_ring(p[0], t_joints[0], n_joints[0], float(radii[0]), tilts[0], True, chain[0])
    ]
    for s_i in range(3):
        # add a gently tapered ring halfway along each bone
        if seg_lens[s_i] > 2.1 * float(radii[s_i]):
            mid_c = 0.5 * (p[s_i] + p[s_i + 1])
            mid_t = dirs[s_i]
            mid_n = np.array([-mid_t[1], mid_t[0]], dtype=float)
            mid_r = 0.97 * 0.5 * float(radii[s_i] + radii[s_i + 1])
            stations.append(make_ring(mid_c, mid_t, mid_n, mid_r, tilts[s_i], False, chain[s_i + 1]))
        if s_i < 2:
            # slight bump at the knuckles
            stations.append(
                make_ring(
                    p[s_i + 1],
                    t_joints[s_i + 1],
                    n_joints[s_i + 1],
                    1.02 * float(radii[s_i + 1]),
                    0.5 * (tilts[s_i] + tilts[s_i + 1]),
                    True,
                    chain[s_i + 1],
                )
            )

    # round off the fingertip right around the tip landmark so it doesn't stick out past the finger
    r3 = float(radii[3])
    tip_ext = min(1.0, float(seg_lens[2]) / max(1.0, 1.5 * r3))
    stations.append(
        make_ring(p[3] - t_joints[3] * (0.45 * r3 * tip_ext), t_joints[3], n_joints[3], 0.96 * r3, tilts[2], True, chain[3])
    )
    stations.append(
        make_ring(p[3] - t_joints[3] * (0.12 * r3 * tip_ext), t_joints[3], n_joints[3], 0.74 * r3, tilts[2], False, chain[3])
    )
    stations.append(
        make_ring(p[3] + t_joints[3] * (0.08 * r3 * tip_ext), t_joints[3], n_joints[3], 0.0, tilts[2], False, chain[3])
    )
    return stations


def draw_finger_wiremesh(
    target: np.ndarray,
    pts_arr: np.ndarray,
    z_px: np.ndarray | None,
    confidences: list[float] | None,
    hand_score: float,
    hand_idx: int,
    color_mode: str,
) -> None:
    """Draw a rounded, tapered wiremesh sleeve around each finger to match its real shape."""
    _scale, radii_all = compute_finger_radii(pts_arr)
    overlay = target.copy()

    for f_idx, chain in enumerate(FINGER_CHAINS):
        stations = _compute_finger_mesh_stations(pts_arr, z_px, radii_all[f_idx], chain)
        rings_px = [np.round(front).astype(np.int32) for front, _back, _j, _r in stations]

        for r_i, (front, back, j_idx, _r) in enumerate(stations):
            conf = confidences[j_idx] if confidences is not None else hand_score
            base_col = _joint_bgr(j_idx, conf, hand_idx, color_mode)
            ring_col = _scale_bgr(base_col, 0.90)
            cv2.polylines(overlay, [rings_px[r_i]], False, ring_col, 1, lineType=cv2.LINE_AA)
            if back is not None:
                back_px = np.round(back).astype(np.int32)
                cv2.polylines(overlay, [back_px], False, _scale_bgr(base_col, 0.52), 1, lineType=cv2.LINE_AA)

        for r_i in range(len(stations) - 1):
            curr_px = rings_px[r_i]
            next_px = rings_px[r_i + 1]
            j_idx = stations[r_i + 1][2]
            r_rad = stations[r_i][3]
            conf = confidences[j_idx] if confidences is not None else hand_score
            base_col = _joint_bgr(j_idx, conf, hand_idx, color_mode)
            rib_col = _scale_bgr(base_col, 0.72)
            diag_col = _scale_bgr(base_col, 0.55)

            # Outer left/right edges of the finger
            cv2.line(overlay, tuple(curr_px[0]), tuple(next_px[0]), base_col, 1, lineType=cv2.LINE_AA)
            cv2.line(overlay, tuple(curr_px[4]), tuple(next_px[4]), base_col, 1, lineType=cv2.LINE_AA)

            # Center ribs running along the length of the finger
            for col in (1, 2, 3):
                cv2.line(overlay, tuple(curr_px[col]), tuple(next_px[col]), rib_col, 1, lineType=cv2.LINE_AA)

            # Criss-cross triangle struts (skipped when hand is too small/far away)
            if r_rad >= 7.0:
                if r_i % 2 == 0:
                    pairs = ((0, 1), (2, 1), (2, 3), (4, 3))
                else:
                    pairs = ((1, 0), (1, 2), (3, 2), (3, 4))
                for c_a, c_b in pairs:
                    cv2.line(overlay, tuple(curr_px[c_a]), tuple(next_px[c_b]), diag_col, 1, lineType=cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.55, target, 0.45, 0, dst=target)


def draw_hand_wireframe(
    frame: np.ndarray,
    pts: list[tuple[int, int]],
    confidences: list[float] | None,
    hand_score: float,
    hand_label: str,
    hand_idx: int,
    text_renderer: CustomFontRenderer,
    other_pts: list[tuple[int, int]] | None = None,
    show_bones: bool = True,
    show_mesh: bool = True,
    z_px: np.ndarray | None = None,
    label_mode: str = "off",
    color_mode: str = "cb-hands",
    is_predicted: bool = False,
    vel_wrist: tuple[float, float] | None = None,
    acc_wrist: tuple[float, float] | None = None,
) -> None:
    """Draw finger wiremeshes, bone lines, and palm-scaled 21-point landmarks."""
    target = frame.copy() if is_predicted else frame
    hand_color = _confidence_bgr(hand_score, hand_idx, "cb-hands" if color_mode == "cb-fingers" else color_mode)

    # Scale dots & bones to palm length (wrist -> middle_knuckle_1)
    palm_px = max(30.0, math.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]))
    base_r = max(2, min(4, int(round(palm_px * 0.025))))
    knuckle_r = base_r + 1
    tip_r = base_r + 1
    bone_w = max(1, min(2, int(round(palm_px * 0.013))))
    overlap_dist = max(18.0, palm_px * 0.22)
    label_px = max(11, min(14, int(round(palm_px * 0.085))))

    def is_overlapping(px: int, py: int) -> bool:
        if not other_pts:
            return False
        return any(math.hypot(px - ox, py - oy) < overlap_dist for ox, oy in other_pts)

    # 0. Finger shape wiremesh (drawn underneath the bones and joint dots)
    if show_mesh:
        pts_arr = np.asarray(pts, dtype=float)
        draw_finger_wiremesh(target, pts_arr, z_px, confidences, hand_score, hand_idx, color_mode)

    # 1. Bone wireframe with dark contrast
    if show_bones:
        for a_idx, b_idx in mp.solutions.hands.HAND_CONNECTIONS:
            finger = _finger_for_idx(b_idx) if a_idx != 0 else "palm"
            if color_mode == "cb-fingers":
                bone_color = FINGER_COLORS_CB[finger]
            elif color_mode in ("cb-tiers", "cb-tiers-cw"):
                bone_color = _tier_finger_bgr(b_idx, hand_idx, cool_warm=(color_mode == "cb-tiers-cw"))
            else:
                bone_color = hand_color
            cv2.line(target, pts[a_idx], pts[b_idx], (15, 15, 15), bone_w + 2, lineType=cv2.LINE_AA)
            cv2.line(target, pts[a_idx], pts[b_idx], bone_color, bone_w, lineType=cv2.LINE_AA)

    # 2. All 21 joint points (scaled to palm size)
    for idx, (px, py) in enumerate(pts):
        conf = confidences[idx] if confidences is not None else hand_score
        dot_color = _joint_bgr(idx, conf, hand_idx, color_mode)
        overlap = is_overlapping(px, py)

        if overlap:
            cv2.circle(target, (px, py), knuckle_r + 4, (255, 255, 255), 1, lineType=cv2.LINE_AA)
            cv2.circle(target, (px, py), knuckle_r + 2, (15, 15, 15), 1, lineType=cv2.LINE_AA)
        elif idx in KNUCKLE_INDICES:
            cv2.circle(target, (px, py), knuckle_r + 2, (255, 255, 255), 1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(target, (px, py), base_r + 1, (15, 15, 15), -1, lineType=cv2.LINE_AA)

        radius = knuckle_r if idx in KNUCKLE_INDICES else (tip_r if idx in TIP_INDICES else base_r)
        cv2.circle(target, (px, py), radius, dot_color, -1, lineType=cv2.LINE_AA)

        if label_mode != "off":
            if label_mode == "short":
                lbl = SHORT_LABELS[idx]
            elif label_mode == "knuckle":
                lbl = KNUCKLE_LABELS[idx]
            elif label_mode == "num":
                lbl = str(idx)
            else:
                lbl = LANDMARK_NAMES[idx]
            if lbl:
                text_renderer.add(lbl, (px + radius + 5, py - label_px // 2), dot_color, size=label_px)

    # Motion vectors when predicted: velocity (hand color) + acceleration (yellow/amber)
    wx, wy = pts[0]
    if is_predicted and vel_wrist is not None:
        vx, vy = vel_wrist
        v_tip = (int(round(wx + vx * 0.35)), int(round(wy + vy * 0.35)))
        if math.hypot(v_tip[0] - wx, v_tip[1] - wy) >= 4.0:
            cv2.arrowedLine(target, (wx, wy), v_tip, hand_color, max(2, bone_w + 1), line_type=cv2.LINE_AA, tipLength=0.25)
        if acc_wrist is not None:
            ax, ay = acc_wrist
            a_tip = (int(round(wx + ax * 0.12)), int(round(wy + ay * 0.12)))
            if math.hypot(a_tip[0] - wx, a_tip[1] - wy) >= 4.0:
                cv2.arrowedLine(target, (wx, wy), a_tip, (0, 220, 255), max(1, bone_w), line_type=cv2.LINE_AA, tipLength=0.25)

    if is_predicted:
        cv2.addWeighted(target, 0.55, frame, 0.45, 0, dst=frame)

    # Label hand near wrist
    tag = f"{hand_label}#{hand_idx + 1} [P] ({hand_score:.2f})" if is_predicted else f"{hand_label}#{hand_idx + 1} ({hand_score:.2f})"
    text_renderer.add(tag, (wx - 20, wy + 12), hand_color, size=14)


def fit_frame_to_window(
    frame: np.ndarray,
    win_title: str,
    win_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Scale and center-crop frame to fill the entire window without stretching or borders."""
    if win_size is not None:
        win_w, win_h = win_size
    else:
        try:
            _wx, _wy, win_w, win_h = cv2.getWindowImageRect(win_title)
        except cv2.error:
            return frame
    fh, fw = frame.shape[:2]
    if win_w <= 0 or win_h <= 0 or (win_w == fw and win_h == fh):
        return frame
    scale = max(win_w / float(fw), win_h / float(fh))
    new_w = max(win_w, int(round(fw * scale)))
    new_h = max(win_h, int(round(fh * scale)))
    interp = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
    ox = (new_w - win_w) // 2
    oy = (new_h - win_h) // 2
    return resized[oy : oy + win_h, ox : ox + win_w]
