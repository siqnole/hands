"""Hand landmark constants, scale/radii helpers, and kinematic motion tracker."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# 21 MediaPipe landmark names
LANDMARK_NAMES: tuple[str, ...] = (
    "wrist",
    "thumb_base", "thumb_knuckle_2", "thumb_knuckle_1", "thumb_tip",
    "index_knuckle_1", "index_knuckle_2", "index_knuckle_3", "index_tip",
    "middle_knuckle_1", "middle_knuckle_2", "middle_knuckle_3", "middle_tip",
    "ring_knuckle_1", "ring_knuckle_2", "ring_knuckle_3", "ring_tip",
    "pinky_knuckle_1", "pinky_knuckle_2", "pinky_knuckle_3", "pinky_tip",
)

SHORT_LABELS: tuple[str, ...] = (
    "W",
    "TB", "T2", "T1", "TT",
    "I1", "I2", "I3", "IT",
    "M1", "M2", "M3", "MT",
    "R1", "R2", "R3", "RT",
    "P1", "P2", "P3", "PT",
)

KNUCKLE_LABELS: tuple[str, ...] = (
    "W",
    "", "K2", "K1", "T",
    "K1", "K2", "", "T",
    "K1", "K2", "", "T",
    "K1", "K2", "", "T",
    "K1", "K2", "", "T",
)

LABEL_MODES = ("off", "short", "knuckle", "num", "full")

# Knuckles highlighted as switch targets
KNUCKLE_INDICES = {2, 3, 5, 6, 9, 10, 13, 14, 17, 18}
TIP_INDICES = {4, 8, 12, 16, 20}

# The 4 joint landmarks for each finger, from base to tip
FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
FINGER_CHAINS: tuple[tuple[int, int, int, int], ...] = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)
PALM_ANCHOR_INDICES = (0, 5, 9, 13, 17)
PALM_ALL_INDICES = (0, 1, 5, 9, 13, 17)

# How thick each finger is at its base, middle knuckles, and tip (relative to hand size)
FINGER_RADII_FACTORS = np.array(
    [
        [0.165, 0.128, 0.110, 0.088],  # thumb (wide fleshy base tapering to thumb pad)
        [0.115, 0.102, 0.090, 0.072],  # index
        [0.118, 0.105, 0.092, 0.074],  # middle
        [0.110, 0.096, 0.084, 0.068],  # ring
        [0.096, 0.084, 0.072, 0.058],  # pinky
    ],
    dtype=float,
)

# Max realistic length for each finger bone so noisy frames can't stretch a finger out
MAX_SEG_FACTORS = np.array(
    [
        [0.42, 0.36, 0.30],  # thumb
        [0.52, 0.34, 0.28],  # index
        [0.56, 0.38, 0.30],  # middle
        [0.52, 0.36, 0.28],  # ring
        [0.44, 0.30, 0.26],  # pinky
    ],
    dtype=float,
)


def _rotate_2d(pts: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate (N, 2) points around (0, 0) by angle_rad."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[c, -s], [s, c]], dtype=float)
    return pts @ rot.T


def _wrap_pi(angle_rad: float) -> float:
    """Keep an angle between -180 and +180 degrees (in radians) so turns don't jump."""
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def compute_hand_scale(pts: np.ndarray) -> float:
    """Measure overall hand size so it stays steady even if you tilt your hand sideways or toward the camera."""
    palm_len = float(np.linalg.norm(pts[9] - pts[0]))
    palm_width = (
        float(np.linalg.norm(pts[9] - pts[5]))
        + float(np.linalg.norm(pts[13] - pts[9]))
        + float(np.linalg.norm(pts[17] - pts[13]))
    )
    return max(30.0, palm_len, palm_width * 1.45)


def compute_finger_radii(pts: np.ndarray) -> tuple[float, np.ndarray]:
    """Return hand size and how thick each finger is (in pixels) at every joint."""
    scale = compute_hand_scale(pts)
    return scale, FINGER_RADII_FACTORS * scale


@dataclass
class HandMotionTracker:
    """
    Tracks where the hand is moving and rotating, plus each finger's bone lengths,
    bend angles, and thickness so hidden-hand guesses keep a natural finger shape.
    """

    last_wrist: np.ndarray | None = None
    last_angle: float = 0.0
    local_shape: np.ndarray | None = None  # (21, 2) wrist-centered, angle-aligned
    palm_local: np.ndarray | None = None  # (6, 2) wrist + knuckle bases that move together
    seg_lens: np.ndarray | None = None  # (5, 3) smoothed finger bone lengths
    joint_angles: np.ndarray | None = None  # (5, 3) [base direction, middle bend, tip bend]
    joint_ang_vel: np.ndarray = field(default_factory=lambda: np.zeros((5, 3), dtype=float))
    finger_radii: np.ndarray | None = None  # (5, 4) finger thickness in px
    hand_scale: float = 100.0
    last_z: np.ndarray | None = None
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    acc: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    ang_vel: float = 0.0
    last_t: float = 0.0
    last_score: float = 0.0
    hand_idx: int = 0
    was_missing: bool = False

    def _estimate_palm_angle(self, pts: np.ndarray) -> float:
        wrist = pts[0]
        if self.palm_local is not None:
            # Line up the main palm knuckles to find how much the whole hand rotated
            obs_palm = pts[list(PALM_ANCHOR_INDICES)] - wrist
            ref_palm = self.palm_local[[0, 2, 3, 4, 5]]
            dot = float(np.sum(ref_palm[:, 0] * obs_palm[:, 0] + ref_palm[:, 1] * obs_palm[:, 1]))
            cross = float(np.sum(ref_palm[:, 0] * obs_palm[:, 1] - ref_palm[:, 1] * obs_palm[:, 0]))
            if abs(dot) + abs(cross) > 1e-4:
                return math.atan2(cross, dot)
        palm_vec = (
            0.45 * (pts[9] - wrist)
            + 0.25 * (pts[5] - wrist)
            + 0.20 * (pts[13] - wrist)
            + 0.10 * (pts[17] - wrist)
        )
        return math.atan2(float(palm_vec[1]), float(palm_vec[0]))

    def _reconstruct_local_shape(self, angles_override: np.ndarray | None = None) -> np.ndarray:
        """Rebuild all 21 hand points from the palm base plus each finger's bone lengths and bend angles."""
        assert self.palm_local is not None and self.seg_lens is not None and self.joint_angles is not None
        out = np.zeros((21, 2), dtype=float)
        for p_i, lm_idx in enumerate(PALM_ALL_INDICES):
            out[lm_idx] = self.palm_local[p_i]
        angs = self.joint_angles if angles_override is None else angles_override
        for f_idx, chain in enumerate(FINGER_CHAINS):
            pos = out[chain[0]].copy()
            cum_ang = 0.0
            for s_idx in range(3):
                cum_ang = float(angs[f_idx, 0]) if s_idx == 0 else (cum_ang + float(angs[f_idx, s_idx]))
                pos = pos + np.array([math.cos(cum_ang), math.sin(cum_ang)], dtype=float) * float(self.seg_lens[f_idx, s_idx])
                out[chain[s_idx + 1]] = pos
        return out

    def update(
        self,
        pts: np.ndarray,
        now: float,
        score: float,
        hand_idx: int,
        z_px: np.ndarray | None = None,
    ) -> None:
        wrist = pts[0]
        angle = self._estimate_palm_angle(pts)
        local = _rotate_2d(pts - wrist, -angle)
        scale, radii = compute_finger_radii(pts)
        self.hand_scale = 0.6 * self.hand_scale + 0.4 * scale if self.last_wrist is not None else scale
        self.finger_radii = radii if self.finger_radii is None else (0.6 * self.finger_radii + 0.4 * radii)

        dt = 0.0
        if self.was_missing:
            # just re-entered view: clear old velocity/accel so re-entry doesn't spike
            self.vel = np.zeros(2, dtype=float)
            self.acc = np.zeros(2, dtype=float)
            self.ang_vel = 0.0
            self.joint_ang_vel.fill(0.0)
            self.was_missing = False
        elif self.last_wrist is not None and now > self.last_t:
            dt = max(1e-3, min(0.25, now - self.last_t))
            inst_vel = np.clip((wrist - self.last_wrist) / dt, -2500.0, 2500.0)
            new_vel = 0.65 * self.vel + 0.35 * inst_vel
            inst_acc = np.clip((new_vel - self.vel) / dt, -6000.0, 6000.0)
            self.acc = 0.7 * self.acc + 0.3 * inst_acc
            self.vel = new_vel

            d_ang = _wrap_pi(angle - self.last_angle)
            self.ang_vel = 0.7 * self.ang_vel + 0.3 * max(-6.0, min(6.0, d_ang / dt))

        obs_palm = local[list(PALM_ALL_INDICES)]
        if self.palm_local is None:
            self.palm_local = obs_palm.copy()
        else:
            # cap sudden single-frame jumps so shaky detections don't warp the palm
            delta = obs_palm - self.palm_local
            max_jump = max(12.0, 0.35 * self.hand_scale)
            norms = np.linalg.norm(delta, axis=1, keepdims=True)
            clamp_scale = np.minimum(1.0, max_jump / np.maximum(norms, 1e-6))
            self.palm_local = 0.55 * self.palm_local + 0.45 * (self.palm_local + delta * clamp_scale)

        obs_lens = np.zeros((5, 3), dtype=float)
        obs_angs = np.zeros((5, 3), dtype=float)
        valid_angs = np.zeros((5, 3), dtype=bool)

        for f_idx, chain in enumerate(FINGER_CHAINS):
            prev_dir = 0.0
            for s_idx in range(3):
                seg = local[chain[s_idx + 1]] - local[chain[s_idx]]
                seg_l = float(np.linalg.norm(seg))
                max_anat = float(MAX_SEG_FACTORS[f_idx, s_idx] * self.hand_scale)
                min_valid = max(2.5, 0.25 * float(self.finger_radii[f_idx, s_idx + 1]))

                if self.seg_lens is not None:
                    # keep finger bone lengths realistic even if a joint glitches right before disappearing
                    prev_l = float(self.seg_lens[f_idx, s_idx])
                    seg_l_clamped = max(0.62 * prev_l, min(max_anat * 1.15, max(prev_l * 1.32, 6.0), seg_l))
                    obs_lens[f_idx, s_idx] = 0.6 * prev_l + 0.4 * seg_l_clamped
                else:
                    obs_lens[f_idx, s_idx] = min(max_anat * 1.15, seg_l)

                if seg_l >= min_valid:
                    seg_dir = math.atan2(float(seg[1]), float(seg[0]))
                    obs_angs[f_idx, s_idx] = seg_dir if s_idx == 0 else _wrap_pi(seg_dir - prev_dir)
                    valid_angs[f_idx, s_idx] = True
                    prev_dir = seg_dir
                elif self.joint_angles is not None:
                    # finger is pointing straight at the camera, so keep the last clean angle
                    obs_angs[f_idx, s_idx] = float(self.joint_angles[f_idx, s_idx])
                    prev_dir = obs_angs[f_idx, s_idx] if s_idx == 0 else _wrap_pi(prev_dir + obs_angs[f_idx, s_idx])

        if self.seg_lens is None or self.joint_angles is None:
            self.seg_lens = obs_lens
            self.joint_angles = obs_angs
        else:
            self.seg_lens = obs_lens
            for f_idx in range(5):
                for s_idx in range(3):
                    if not valid_angs[f_idx, s_idx]:
                        self.joint_ang_vel[f_idx, s_idx] *= 0.5
                        continue
                    prev_a = float(self.joint_angles[f_idx, s_idx])
                    d_a = max(-0.6, min(0.6, _wrap_pi(float(obs_angs[f_idx, s_idx]) - prev_a)))
                    self.joint_angles[f_idx, s_idx] = _wrap_pi(prev_a + 0.72 * d_a)
                    if dt > 0.0:
                        inst_w = max(-7.0, min(7.0, d_a / dt))
                        self.joint_ang_vel[f_idx, s_idx] = 0.7 * float(self.joint_ang_vel[f_idx, s_idx]) + 0.3 * inst_w

        self.local_shape = self._reconstruct_local_shape()
        if z_px is not None:
            self.last_z = z_px.copy() if self.last_z is None else (0.5 * self.last_z + 0.5 * z_px)
        self.last_wrist = wrist.copy()
        self.last_angle = angle
        self.last_t = now
        self.last_score = score
        self.hand_idx = hand_idx

    def predict(self, now: float, max_predict_sec: float) -> tuple[np.ndarray, float] | None:
        """Guess where all 21 points go while hidden, letting fingers keep curling smoothly without overlapping."""
        if self.last_wrist is None or self.palm_local is None or self.joint_angles is None:
            return None
        dt = now - self.last_t
        if dt <= 0.0 or dt > max_predict_sec:
            return None
        damp = math.exp(-dt / 0.35)
        pred_wrist = (
            self.last_wrist
            + (self.vel * damp) * dt
            + 0.5 * (self.acc * damp) * (dt * dt)
        )
        pred_angle = self.last_angle + (self.ang_vel * damp) * dt

        # carry on finger curl/open motion, ignoring tiny jitter and fading out quickly
        f_damp = math.exp(-dt / 0.22)
        pred_angs = self.joint_angles.copy()
        for f_idx in range(5):
            for s_idx in range(3):
                w_j = float(self.joint_ang_vel[f_idx, s_idx])
                if abs(w_j) > 0.30:
                    eff_w = math.copysign(abs(w_j) - 0.20, w_j)
                    delta = max(-0.65, min(0.65, eff_w * f_damp * dt))
                    pred_angs[f_idx, s_idx] = _wrap_pi(pred_angs[f_idx, s_idx] + delta)

        local_pred = self._reconstruct_local_shape(pred_angs)

        # stop neighboring fingers from drifting into each other's space if they were separate before
        if self.finger_radii is not None and self.local_shape is not None:
            for f_a in (1, 2, 3):
                f_b = f_a + 1
                tip_a, tip_b = FINGER_CHAINS[f_a][3], FINGER_CHAINS[f_b][3]
                prev_d = float(np.linalg.norm(self.local_shape[tip_a] - self.local_shape[tip_b]))
                min_clear = 0.85 * float(self.finger_radii[f_a, 3] + self.finger_radii[f_b, 3])
                if prev_d >= min_clear:
                    pred_d = float(np.linalg.norm(local_pred[tip_a] - local_pred[tip_b]))
                    if pred_d < min_clear:
                        pred_angs[f_a] = 0.5 * pred_angs[f_a] + 0.5 * self.joint_angles[f_a]
                        pred_angs[f_b] = 0.5 * pred_angs[f_b] + 0.5 * self.joint_angles[f_b]
                        local_pred = self._reconstruct_local_shape(pred_angs)

        pred_pts = pred_wrist + _rotate_2d(local_pred, pred_angle)
        conf = max(0.15, self.last_score * (1.0 - dt / max_predict_sec))
        return pred_pts, conf
