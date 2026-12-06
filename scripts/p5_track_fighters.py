import argparse
import csv
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POSE = mp.solutions.pose
COLORS = [(60, 80, 240), (240, 160, 60)]
NAMES = ["Fighter A", "Fighter B"]
JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
LOWER = [25, 26, 27, 28, 31, 32]


def create_tracker():
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
        return cv2.legacy.TrackerCSRT_create()
    raise RuntimeError("CSRT unavailable. Check opencv-contrib-python.")


def overlap(a, b):
    x, y, w, h = a
    u, v, p, q = b
    intersection = max(0, min(x+w, u+p)-max(x, u)) * max(0, min(y+h, v+q)-max(y, v))
    return intersection / max(w*h + p*q - intersection, 1)


def extract_pose(frame, box, pose):
    x, y, w, h = box
    H, W = frame.shape[:2]
    x1 = max(0, int(x - 0.20*w))
    x2 = min(W, int(x + 1.20*w))
    y1 = max(0, int(y - 0.10*h))
    y2 = min(H, int(y + 1.10*h))
    if x2-x1 < 20 or y2-y1 < 20:
        return None
    crop = frame[y1:y2, x1:x2]
    result = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    if not result.pose_world_landmarks or not result.pose_landmarks:
        return None
    world = np.array([[p.x, -p.y, p.z] for p in result.pose_world_landmarks.landmark], dtype=np.float32)
    xy = np.array([[x1+p.x*(x2-x1), y1+p.y*(y2-y1)] for p in result.pose_landmarks.landmark], dtype=np.float32)
    vis = np.array([p.visibility for p in result.pose_landmarks.landmark], dtype=np.float32)
    if world.shape != (33, 3) or xy.shape != (33, 2) or vis.shape != (33,):
        return None
    if not all(np.isfinite(a).all() for a in (world, xy, vis)):
        return None
    return world, xy, vis


def acceptable(box, xy, vis, width, height):
    x, y, w, h = box
    hip = xy[[23, 24]].mean(axis=0)
    inside = x <= hip[0] <= x+w and y <= hip[1] <= y+h
    feet = xy[[27, 28, 31, 32]]
    feet_inside = ((feet[:, 0] >= 0) & (feet[:, 0] < width) &
                   (feet[:, 1] >= 0) & (feet[:, 1] < height)).all()
    return bool(inside and feet_inside and vis[JOINTS].mean() >= 0.50
                and vis[LOWER].mean() >= 0.40)


def draw_pose(frame, xy, vis, color):
    for a, b in POSE.POSE_CONNECTIONS:
        if vis[a] >= 0.5 and vis[b] >= 0.5:
            cv2.line(frame, tuple(xy[a].astype(int)), tuple(xy[b].astype(int)), color, 2, cv2.LINE_AA)
    for i in range(33):
        if vis[i] >= 0.5:
            cv2.circle(frame, tuple(xy[i].astype(int)), 3, color, -1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=ROOT / "data/match_videos/Match_01.mp4")
    parser.add_argument("--seconds", type=float, default=8.0)
    args = parser.parse_args()
    if not 2 <= args.seconds <= 15:
        raise ValueError("Use a 2-15 second clip for the first experiment.")
    cap = cv2.VideoCapture(str(args.video), cv2.CAP_FFMPEG)
    writer = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {args.video}")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")
        ok, first = cap.read()
        if not ok:
            raise RuntimeError("Cannot read first frame")
        H, W = first.shape[:2]
        scale = min(1.0, 1100/W, 680/H)
        size = (max(2, int(W*scale)//2*2), max(2, int(H*scale)//2*2))
        first = cv2.resize(first, size)
        W, H = size
        boxes, trackers = [], []
        for name in NAMES:
            print(f"Select {name}: draw a full-body box and press ENTER.", flush=True)
            box = tuple(map(int, cv2.selectROI(name, first, showCrosshair=True, fromCenter=False)))
            cv2.destroyWindow(name)
            if min(box[2:]) < 20:
                raise ValueError("Selection cancelled or too small")
            boxes.append(box)
            tracker = create_tracker()
            if tracker.init(first, box) is False:
                raise RuntimeError(f"Cannot initialize {name}")
            trackers.append(tracker)
        if overlap(*boxes) > 0.35:
            raise ValueError("Initial boxes overlap too much. Choose a clearer clip.")

        out = ROOT / "results/match_analysis" / (args.video.stem + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        out.mkdir(parents=True)
        writer = cv2.VideoWriter(str(out / "tracking_review.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not writer.isOpened():
            raise RuntimeError("Cannot create tracking review video")
        all_world, all_xy, all_vis, all_valid, all_boxes = [], [], [], [], []
        rows = []
        active = [True, True]
        frame = first
        limit = int(np.floor(args.seconds*fps))
        if limit < 1:
            raise ValueError("No frames requested")
        with ExitStack() as stack:
            poses = [stack.enter_context(POSE.Pose(model_complexity=2, smooth_landmarks=True,
                      min_detection_confidence=0.5, min_tracking_confidence=0.5)) for _ in NAMES]
            for idx in range(limit):
                if idx:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    frame = cv2.resize(frame, size)
                    for i in range(2):
                        if active[i]:
                            ok, box = trackers[i].update(frame)
                            active[i] = bool(ok and min(box[2:]) >= 20)
                            if active[i]:
                                boxes[i] = tuple(map(int, box))
                world = np.full((2, 33, 3), np.nan, np.float32)
                xy = np.full((2, 33, 2), np.nan, np.float32)
                vis = np.full((2, 33), np.nan, np.float32)
                valid = np.zeros(2, dtype=bool)
                detected = [False, False]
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
                    distance = np.linalg.norm(hips[0]-hips[1])
                    ambiguous |= bool(distance < 0.15*min(boxes[0][3], boxes[1][3]))
                if ambiguous:
                    valid[:] = False
                annotated = frame.copy()
                for i, name in enumerate(NAMES):
                    status = ("TRACK LOST" if not active[i] else "OVERLAP - REVIEW" if ambiguous else
                              "NO POSE" if not detected[i] else "OK" if valid[i] else "LOW QUALITY - REVIEW")
                    if active[i]:
                        x, y, w, h = boxes[i]
                        color = COLORS[i] if valid[i] else (130, 130, 130)
                        cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 2)
                        if detected[i]:
                            draw_pose(annotated, xy[i], vis[i], color)
                    cv2.putText(annotated, f"{name}: {status}", (10, 25+28*i), cv2.FONT_HERSHEY_SIMPLEX, 0.62, COLORS[i], 2, cv2.LINE_AA)
                    rows.append([idx, idx/fps, name, int(active[i]), int(detected[i]), int(valid[i]), status])
                writer.write(annotated)
                all_world.append(world)
                all_xy.append(xy)
                all_vis.append(vis)
                all_valid.append(valid)
                all_boxes.append([boxes[i] if active[i] else (np.nan,)*4 for i in range(2)])
                if (idx+1) % 30 == 0:
                    print(f"Processed {idx+1} frames", flush=True)
        np.savez_compressed(out / "fighter_keypoints.npz", world=np.asarray(all_world), xy=np.asarray(all_xy),
                            visibility=np.asarray(all_vis), valid=np.asarray(all_valid), boxes=np.asarray(all_boxes),
                            fps=fps, frame_index=np.arange(len(all_valid)), source=args.video.name, fighters=NAMES,
                            image_size=np.array(size))
        with (out / "tracking_quality.csv").open("w", newline="", encoding="utf-8") as f:
            cw = csv.writer(f)
            cw.writerow(["frame", "time_sec", "fighter", "track_ok", "pose_detected", "usable", "status"])
            cw.writerows(rows)
        n = len(all_valid)
        print("\n===== MATCH TRACKING REVIEW =====")
        print(f"FPS: {fps:.2f} | Frames: {n}")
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