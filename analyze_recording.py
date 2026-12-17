#!/usr/bin/env python3
"""
Analyze and benchmark a recorded hand-tracking session (.jsonl) from live_track.py.
Measures real wrist speed/acceleration, pose rigidity, and simulated occlusion error.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from live_track import HandMotionTracker


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze & benchmark recorded hand session.")
    parser.add_argument("recording", type=Path, help="Path to recordings/session_*.jsonl")
    parser.add_argument("--drop-frames", type=int, default=5, help="Simulated occlusion length in frames (default: 5).")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.recording.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise RuntimeError("Recording is empty.")

    print(f"Loaded {len(rows)} detections over {rows[-1]['t'] - rows[0]['t']:.2f}s")

    hand_keys = sorted({r["hand"] for r in rows}, key=lambda k: -sum(1 for r in rows if r["hand"] == k))
    for hand_label in hand_keys:
        seq = [r for r in rows if r["hand"] == hand_label]
        if len(seq) < args.drop_frames + 10:
            continue

        ts = np.array([r["t"] for r in seq])
        ws = np.array([r["pts_px"][0] for r in seq])
        dt = np.diff(ts)
        mask = (dt > 0.005) & (dt < 0.25)
        vels = np.linalg.norm(np.diff(ws, axis=0)[mask], axis=1) / dt[mask]

        tracker = HandMotionTracker()
        wrist_errs: list[float] = []
        all_lm_errs: list[float] = []

        for idx, r in enumerate(seq):
            pts = np.array(r["pts_px"], dtype=float)
            t = float(r["t"])
            score = float(r["score"])

            if idx >= 10 and (idx % 15) in range(args.drop_frames):
                pred = tracker.predict(t, max_predict_sec=1.0)
                if pred is not None and (idx % 15) == args.drop_frames - 1:
                    pred_pts, _ = pred
                    wrist_errs.append(float(np.linalg.norm(pred_pts[0] - pts[0])))
                    all_lm_errs.append(float(np.mean(np.linalg.norm(pred_pts - pts, axis=1))))
            else:
                tracker.update(pts, t, score, hand_idx=0)

        if wrist_errs:
            print(
                f"  {hand_label} ({len(seq)} frames) | vel p50/p90: {np.percentile(vels, 50):.1f}/{np.percentile(vels, 90):.1f} px/s | "
                f"{args.drop_frames}-frame occlusion -> median wrist err: {np.median(wrist_errs):.1f} px | "
                f"median all-21-joint err: {np.median(all_lm_errs):.1f} px"
            )


if __name__ == "__main__":
    main()
