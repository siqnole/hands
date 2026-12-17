#!/usr/bin/env python3
"""
Real-time hand-tracking & bone visualizer.

Uses MediaPipe Hands in real-time video tracking mode
to highlight all 21 hand landmarks, draw the bones, and show live FPS,
handedness, and colorblind-friendly confidence variations.

Controls (while window is focused):
  b       : Toggle bones
  c       : Cycle colorblind-friendly modes (cb-hands -> cb-cividis -> cb-fingers -> cb-tiers -> cb-tiers-cw)
  d       : Toggle DVD bounce & hand grab/fling window movement
  h       : Toggle HUD / keybinds overlay
  l       : Cycle joint label modes (off -> short -> knuckle -> num -> full)
  m       : Toggle horizontal mirror flip
  p       : Toggle kinematic motion prediction when a hand is occluded/out of view
  q / Esc : Quit
  r       : Toggle recording hand movement dataset to recordings/
  w       : Toggle finger wiremesh
  z       : Toggle auto-follow & zoom on hands
  - / +   : Decrease / increase window fling friction (0.0 = pure DVD bounce)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from dvd import WindowFlingPhysics, X11WindowController, draw_grab_indicators
from hand_tracker import LABEL_MODES, HandMotionTracker
from visuals import COLOR_MODES, CustomFontRenderer, draw_hand_wireframe, find_custom_font, fit_frame_to_window
from zoom import CameraFollower

WIN_TITLE = "hands - live hand tracker"


def _open_capture(source: str) -> cv2.VideoCapture:
    """Open a specific camera/file, or auto-probe /dev/video0..9 for a working feed."""
    if source != "auto":
        src: int | str = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if isinstance(src, int) else cv2.VideoCapture(src)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {source}")
        return cap

    for idx in range(10):
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            ok, _frame = cap.read()
            if ok:
                print(f"Using camera index {idx} (/dev/video{idx})")
                return cap
            cap.release()
    raise RuntimeError(
        "No active camera found on /dev/video0..9. Pass --source <index_or_video_path>."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live hand tracking and bones viewer.")
    parser.add_argument(
        "--source",
        default="auto",
        help="Camera index (e.g. 1), video file path, or 'auto' to pick the first working camera (default: auto).",
    )
    parser.add_argument("--max-hands", type=int, default=2, help="Max hands to track (default: 2).")
    parser.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Flip image horizontally (selfie view, enabled by default; pass --no-mirror to disable).",
    )
    parser.add_argument("--labels", action="store_true", help="Start with 'short' joint labels enabled.")
    parser.add_argument(
        "--label-mode",
        choices=LABEL_MODES,
        default=None,
        help="Initial label mode (off, short, knuckle, num, full).",
    )
    parser.add_argument(
        "--predict-sec",
        type=float,
        default=0.6,
        help="Seconds to predict hand motion when occluded/out of view (default: 0.6).",
    )
    parser.add_argument(
        "--font",
        type=str,
        default=None,
        help="Path to a custom .ttf/.otf font (auto-detected if omitted).",
    )
    args = parser.parse_args()

    cap = _open_capture(args.source)
    font_path = find_custom_font(args.font)
    if font_path:
        print(f"Using font: {Path(font_path).name}")
    text_renderer = CustomFontRenderer(font_path)

    show_bones = True
    show_mesh = True
    follow_zoom = False
    cam_follower = CameraFollower()
    dvd_mode = False
    needs_initial_float = True
    dvd_physics = WindowFlingPhysics()
    win_ctrl = X11WindowController(WIN_TITLE)
    cv2.namedWindow(WIN_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    init_label_mode = args.label_mode or ("short" if args.labels else "off")
    label_mode_idx = LABEL_MODES.index(init_label_mode)
    predict_enabled = True
    recording = False
    record_file: Any = None
    color_mode_idx = 0
    mirror = args.mirror
    show_hud = True
    prev_t = time.perf_counter()
    fps = 0.0
    trackers: dict[int, HandMotionTracker] = {}

    with mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=args.max_hands,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if mirror:
                frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = hands.process(rgb)
            rgb.flags.writeable = True

            h, w = frame.shape[:2]
            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            mode = COLOR_MODES[color_mode_idx]
            lbl_mode = LABEL_MODES[label_mode_idx]
            matched_tids: set[int] = set()
            observed_records: list[tuple[int, str, float, Any, np.ndarray, np.ndarray]] = []
            predicted_records: list[tuple[int, HandMotionTracker, np.ndarray, float]] = []

            if result.multi_hand_landmarks:
                handedness = result.multi_handedness or []
                for i, hand_lms in enumerate(result.multi_hand_landmarks):
                    score = 1.0
                    label = f"Hand{i}"
                    if i < len(handedness) and handedness[i].classification:
                        cls = handedness[i].classification[0]
                        score = float(cls.score)
                        label = cls.label

                    pts_arr = np.array(
                        [[lm.x * w, lm.y * h] for lm in hand_lms.landmark], dtype=float
                    )
                    z_arr = np.array([lm.z * w for lm in hand_lms.landmark], dtype=float)
                    wrist_xy = pts_arr[0]

                    # Match to closest existing tracker by proximity to wrist (prevents flickering somewhat
                    best_tid: int | None = None
                    best_dist = 240.0
                    for tid, tr in trackers.items():
                        if tid in matched_tids or tr.last_wrist is None:
                            continue
                        d = float(np.linalg.norm(wrist_xy - tr.last_wrist))
                        if d < best_dist:
                            best_dist = d
                            best_tid = tid

                    if best_tid is None:
                        best_tid = max(trackers.keys(), default=-1) + 1
                        trackers[best_tid] = HandMotionTracker()

                    matched_tids.add(best_tid)
                    tracker = trackers[best_tid]
                    tracker.update(pts_arr, now, score, hand_idx=best_tid % 2, z_px=z_arr)
                    if recording and record_file is not None:
                        record_file.write(
                            json.dumps({
                                "t": round(now, 4),
                                "hand": f"{label}_{best_tid}",
                                "score": round(score, 4),
                                "pts_px": [[round(float(x), 2), round(float(y), 2)] for x, y in pts_arr],
                            }) + "\n"
                        )
                    observed_records.append((best_tid, label, score, hand_lms, pts_arr, z_arr))

            # Gather missing/occluded predictions before zooming so the camera follows them too
            if predict_enabled:
                expired_tids: list[int] = []
                for tid, tracker in trackers.items():
                    if tid in matched_tids:
                        continue
                    pred = tracker.predict(now, args.predict_sec)
                    if pred is None:
                        expired_tids.append(tid)
                        continue
                    pred_arr, pred_conf = pred
                    tracker.was_missing = True
                    predicted_records.append((tid, tracker, pred_arr, pred_conf))
                for tid in expired_tids:
                    del trackers[tid]

            # Pan and zoom camera smoothly around all active hands (1 or 2)
            if follow_zoom:
                active_pts = [pts_arr for _tid, _lbl, _sc, _lms, pts_arr, _z in observed_records]
                active_pts.extend(pred_arr for _tid, _tr, pred_arr, _conf in predicted_records)
                x0, y0, zoom = cam_follower.update(active_pts, w, h, dt)
                if zoom > 1.001:
                    warp_mat = np.array(
                        [[zoom, 0.0, -x0 * zoom], [0.0, zoom, -y0 * zoom]], dtype=float
                    )
                    frame = cv2.warpAffine(
                        frame, warp_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                    )
            else:
                x0, y0, zoom = 0.0, 0.0, 1.0

            def to_view_pts(pts_arr: np.ndarray) -> list[tuple[int, int]]:
                mapped = (pts_arr - np.array([x0, y0], dtype=float)) * zoom
                return [(int(round(x)), int(round(y))) for x, y in mapped]

            observed_pts_by_tid = {
                tid: to_view_pts(pts_arr)
                for tid, _lbl, _sc, _lms, pts_arr, _z in observed_records
            }

            for tid, label, score, hand_lms, _pts_arr, z_arr in observed_records:
                confs = [
                    score * (
                        max(
                            float(getattr(lm, "visibility", 0.0) or 0.0),
                            float(getattr(lm, "presence", 0.0) or 0.0),
                        )
                        or 1.0
                    )
                    for lm in hand_lms.landmark
                ]
                other_pts = [
                    pt for k, pts_k in observed_pts_by_tid.items() if k != tid for pt in pts_k
                ]
                draw_hand_wireframe(
                    frame,
                    observed_pts_by_tid[tid],
                    confs,
                    score,
                    label,
                    hand_idx=tid % 2,
                    text_renderer=text_renderer,
                    other_pts=other_pts,
                    show_bones=show_bones,
                    show_mesh=show_mesh,
                    z_px=z_arr * zoom,
                    label_mode=lbl_mode,
                    color_mode=mode,
                )

            if predicted_records:
                all_obs = [pt for pts_k in observed_pts_by_tid.values() for pt in pts_k]
                for _tid, tracker, pred_arr, pred_conf in predicted_records:
                    draw_hand_wireframe(
                        frame,
                        to_view_pts(pred_arr),
                        None,
                        pred_conf,
                        "Hand",
                        hand_idx=tracker.hand_idx,
                        text_renderer=text_renderer,
                        other_pts=all_obs,
                        show_bones=show_bones,
                        show_mesh=show_mesh,
                        z_px=(tracker.last_z * zoom) if tracker.last_z is not None else None,
                        label_mode=lbl_mode,
                        color_mode=mode,
                        is_predicted=True,
                        vel_wrist=(float(tracker.vel[0] * zoom), float(tracker.vel[1] * zoom)),
                        acc_wrist=(float(tracker.acc[0] * zoom), float(tracker.acc[1] * zoom)),
                    )

            # Move/bounce/grab/fling the window across the desktop when DVD mode is on
            active_grabs: dict[int, str] = {}
            if dvd_mode:
                obs_for_fling = [
                    (tid, pts_arr) for tid, _lbl, _sc, _lms, pts_arr, _z in observed_records
                ]
                wx, wy, active_grabs = dvd_physics.step(
                    obs_for_fling,
                    now,
                    dt,
                    w,
                    h,
                    win_ctrl.win_w,
                    win_ctrl.win_h,
                    win_ctrl.screen_w,
                    win_ctrl.screen_h,
                )
                win_ctrl.move(wx, wy)

            draw_grab_indicators(frame, active_grabs, observed_pts_by_tid, text_renderer)
            text_renderer.flush(frame)

            display_frame = fit_frame_to_window(frame, WIN_TITLE, win_size=win_ctrl.get_window_size())
            if show_hud:
                hud_lines: list[tuple[str, tuple[int, int, int]]] = [
                    (f"FPS: {fps:.1f}", (255, 255, 255)),
                    (f"[b] bones: {int(show_bones)}", (255, 255, 255)),
                    (f"[c] color: {mode}", (255, 255, 255)),
                    (f"[d] dvd: {int(dvd_mode)}", (255, 255, 255)),
                    ("[h] hide hud", (255, 255, 255)),
                    (f"[l] lbl: {lbl_mode}", (255, 255, 255)),
                    (f"[m] mirror: {int(mirror)}", (255, 255, 255)),
                    (f"[p] pred: {int(predict_enabled)}", (255, 255, 255)),
                    ("[q] quit", (255, 255, 255)),
                    (f"[r] rec: {int(recording)}", (255, 255, 255)),
                    (f"[w] mesh: {int(show_mesh)}", (255, 255, 255)),
                    (f"[z] zoom: {int(follow_zoom)}", (255, 255, 255)),
                ]
                if dvd_mode:
                    speed = int(round(math.hypot(dvd_physics.vx, dvd_physics.vy)))
                    if len(active_grabs) > 1:
                        state_txt = f"GRAB:{len(active_grabs)}x PINCH"
                    elif active_grabs:
                        state_txt = f"GRAB:{next(iter(active_grabs.values())).upper()}"
                    else:
                        state_txt = f"DVD {speed}px/s"
                    hud_lines.append((state_txt, (0, 220, 255)))
                    hud_lines.append((f"[-/+] fric: {dvd_physics.friction:.1f}", (0, 220, 255)))

                disp_h = display_frame.shape[0]
                x_cur, y_cur = 12, 10
                line_h = 18
                col_w = 165
                for text, col in hud_lines:
                    if y_cur + line_h > disp_h - 8 and y_cur > 10:
                        y_cur = 10
                        x_cur += col_w
                    text_renderer.add(text, (x_cur, y_cur), col, size=13)
                    y_cur += line_h
                text_renderer.flush(display_frame)

            cv2.imshow(WIN_TITLE, display_frame)
            key = cv2.waitKey(1) & 0xFF
            if needs_initial_float:
                sx, sy = win_ctrl.enter_floating(w, h)
                dvd_physics.reset_motion(float(sx), float(sy))
                needs_initial_float = False
            if key in (ord("q"), 27):
                break
            elif key == ord("b"):
                show_bones = not show_bones
            elif key == ord("w"):
                show_mesh = not show_mesh
            elif key == ord("z"):
                follow_zoom = not follow_zoom
                if not follow_zoom:
                    cam_follower.reset()
            elif key == ord("d"):
                dvd_mode = not dvd_mode
                if dvd_mode:
                    rect = win_ctrl.get_window_rect()
                    if rect is not None:
                        rx, ry, rw, rh = rect
                        win_ctrl.win_w = rw
                        win_ctrl.win_h = rh
                        dvd_physics.reset_motion(float(rx), float(ry))
                    else:
                        sx, sy = win_ctrl.enter_floating(w, h)
                        dvd_physics.reset_motion(float(sx), float(sy))
            elif key in (ord("-"), ord("_")):
                dvd_physics.adjust_friction(-0.2)
            elif key in (ord("+"), ord("=")):
                dvd_physics.adjust_friction(0.2)
            elif key == ord("l"):
                label_mode_idx = (label_mode_idx + 1) % len(LABEL_MODES)
            elif key == ord("c"):
                color_mode_idx = (color_mode_idx + 1) % len(COLOR_MODES)
            elif key == ord("p"):
                predict_enabled = not predict_enabled
            elif key == ord("r"):
                if not recording:
                    rec_dir = Path("recordings")
                    rec_dir.mkdir(exist_ok=True)
                    rec_path = rec_dir / f"session_{int(time.time())}.jsonl"
                    record_file = rec_path.open("w", encoding="utf-8")
                    recording = True
                    print(f"Recording hand movement to {rec_path}")
                else:
                    recording = False
                    if record_file is not None:
                        record_file.close()
                        record_file = None
                    print("Stopped recording")
            elif key == ord("m"):
                mirror = not mirror
            elif key == ord("h"):
                show_hud = not show_hud

    if record_file is not None:
        record_file.close()
    win_ctrl.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
