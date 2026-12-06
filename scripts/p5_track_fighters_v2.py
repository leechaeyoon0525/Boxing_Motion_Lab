import argparse
import csv
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from p5_track_fighters import (
    ROOT, POSE, COLORS, NAMES, create_tracker, overlap,
    extract_pose, acceptable, draw_pose,
)


def select_fighters(frame, idx, fps):
    print(f"\nSelect the SAME fighters at frame {idx} ({idx/fps:.2f}s).", flush=True)
    while True:
        boxes = []
        for name in NAMES:
            print(f"Select {name}: full-body box, then ENTER.", flush=True)
            box = tuple(map(int, cv2.selectROI(name, frame, showCrosshair=True, fromCenter=False)))
            cv2.destroyWindow(name)
            if min(box[2:]) < 20:
                raise RuntimeError("ROI cancelled or too small.")
            boxes.append(box)
        if overlap(*boxes) <= 0.35:
            break
        print("Boxes overlap too much. Please select them again.", flush=True)
    trackers = []
    for box in boxes:
        tracker = create_tracker()
        if tracker.init(frame, box) is False:
            raise RuntimeError("Cannot initialize tracker.")
        trackers.append(tracker)
    return boxes, trackers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=ROOT / "data/match_videos/Match_02.mp4")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--reset-frame", type=int, action="append", default=[],
                        help="Zero-based frame for manual fighter reselection; can be repeated.")
    args = parser.parse_args()
    if not 2 <= args.seconds <= 15:
        raise ValueError("Use a 2-15 second clip.")
    cap = cv2.VideoCapture(str(args.video), cv2.CAP_FFMPEG)
    writer = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {args.video}")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")
        limit = int(np.floor(args.seconds * fps))
        reset_frames = set(args.reset_frame)
        if any(not 0 < i < limit for i in reset_frames):
            raise ValueError("Reset frames must be inside the requested clip.")
        ok, first = cap.read()
        if not ok:
            raise RuntimeError("Cannot read first frame")
        H, W = first.shape[:2]
        scale = min(1.0, 1100/W, 680/H)
        size = (max(2, int(W*scale)//2*2), max(2, int(H*scale)//2*2))
        W, H = size
        frame = cv2.resize(first, size)
        out = ROOT / "results/match_analysis" / (
            args.video.stem + "_v2_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        out.mkdir(parents=True)
        writer = cv2.VideoWriter(str(out / "tracking_review.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError("Cannot create review video")

        all_world, all_xy, all_vis, all_valid, all_boxes = [], [], [], [], []
        rows = []
        suspended = False
        boxes, trackers, poses = [], [], []
        applied = []
        with ExitStack() as pose_stack:
            for idx in range(limit):
                if idx:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame = cv2.resize(frame, size)

                if idx == 0 or idx in reset_frames:
                    boxes, trackers = select_fighters(frame, idx, fps)
                    pose_stack.close()
                    poses = [
                        pose_stack.enter_context(POSE.Pose(
                            model_complexity=2, smooth_landmarks=True,
                            min_detection_confidence=0.5, min_tracking_confidence=0.5
                        )) for _ in NAMES
                    ]
                    suspended = False
                    if idx:
                        applied.append(idx)
                        print(f"Tracking manually reinitialized at frame {idx}.", flush=True)
                    active = [True, True]
                elif not suspended:
                    active = []
                    for i in range(2):
                        ok, box = trackers[i].update(frame)
                        good = bool(ok and min(box[2:]) >= 20)
                        active.append(good)
                        if good:
                            boxes[i] = tuple(map(int, box))
                else:
                    active = [False, False]

                world = np.full((2, 33, 3), np.nan, np.float32)
                xy = np.full((2, 33, 2), np.nan, np.float32)
                vis = np.full((2, 33), np.nan, np.float32)
                valid = np.zeros(2, dtype=bool)
                detected = [False, False]
                status = ["WAITING FOR RESET"] * 2
                show_boxes = not suspended

                if not suspended:
                    for i in range(2):
                        if not active[i]:
                            continue
                        result = extract_pose(frame, boxes[i], poses[i])
                        if result is not None:
                            detected[i] = True
                            world[i], xy[i], vis[i] = result
                            valid[i] = acceptable(boxes[i], xy[i], vis[i], W, H)

                    ambiguous = all(active) and overlap(*boxes) > 0.35
                    if all(detected):
                        hips = xy[:, [23, 24]].mean(axis=1)
                        ambiguous |= bool(np.linalg.norm(hips[0]-hips[1]) <
                                          0.15*min(boxes[0][3], boxes[1][3]))

                    if ambiguous or not all(active):
                        suspended = True
                        valid[:] = False
                        reason = "OVERLAP - REVIEW" if ambiguous else "TRACK LOST - REVIEW"
                        status = [reason] * 2
                        world[:] = np.nan
                        xy[:] = np.nan
                        vis[:] = np.nan
                        print(f"Frame {idx}: {reason}. Waiting for manual reset.", flush=True)
                    else:
                        status = [
                            "NO POSE" if not detected[i] else
                            "OK" if valid[i] else "LOW QUALITY - REVIEW"
                            for i in range(2)
                        ]

                annotated = frame.copy()
                for i, name in enumerate(NAMES):
                    if show_boxes and active[i]:
                        x, y, w, h = boxes[i]
                        color = COLORS[i] if valid[i] else (130, 130, 130)
                        cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)
                        if detected[i] and not suspended:
                            draw_pose(annotated, xy[i], vis[i], color)
                    cv2.putText(annotated, f"{name}: {status[i]}", (10, 25+28*i),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.62, COLORS[i], 2, cv2.LINE_AA)
                    rows.append([idx, idx/fps, name, int(active[i]),
                                 int(detected[i]), int(valid[i]), status[i]])
                writer.write(annotated)
                all_world.append(world)
                all_xy.append(xy)
                all_vis.append(vis)
                all_valid.append(valid)
                all_boxes.append([boxes[i] if show_boxes and active[i] else (np.nan,)*4
                                  for i in range(2)])
                if (idx+1) % 30 == 0:
                    print(f"Processed {idx+1} frames", flush=True)

        np.savez_compressed(out / "fighter_keypoints.npz",
                            world=np.asarray(all_world), xy=np.asarray(all_xy),
                            visibility=np.asarray(all_vis), valid=np.asarray(all_valid),
                            boxes=np.asarray(all_boxes), fps=fps,
                            frame_index=np.arange(len(all_valid)), source=args.video.name,
                            fighters=NAMES, image_size=np.array(size))
        with (out / "tracking_quality.csv").open("w", newline="", encoding="utf-8") as f:
            cw = csv.writer(f)
            cw.writerow(["frame", "time_sec", "fighter", "track_ok",
                         "pose_detected", "usable", "status"])
            cw.writerows(rows)
        n = len(all_valid)
        print("\n===== MATCH TRACKING REVIEW V2 =====")
        print(f"FPS: {fps:.2f} | Frames: {n}")
        print(f"Manual reset frames: {applied}")
        for i, name in enumerate(NAMES):
            k = int(np.asarray(all_valid)[:, i].sum())
            print(f"{name}: usable {k}/{n} ({k/n:.1%})")
        print("Saved:", out)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
