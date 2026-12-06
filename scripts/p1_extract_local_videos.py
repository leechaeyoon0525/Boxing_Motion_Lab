
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


# ==========================================
# 1. Project Settings
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"

CLASS_NAMES = ["attack", "defense", "footwork"]

mp_pose = mp.solutions.pose


# ==========================================
# 2. Extract 3D Keypoints
# ==========================================

def extract_3d_keypoints(video_path, output_path):

    print("\n" + "=" * 60)
    print("VIDEO:", video_path.name)
    print("=" * 60)

    cap = cv2.VideoCapture(
        str(video_path),
        cv2.CAP_FFMPEG
    )

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open video.")

    rows = []
    frame_idx = 0

    try:

        # ----------------------------------
        # Automatic Video Rotation
        # ----------------------------------

        rotation_metadata = cap.get(
            cv2.CAP_PROP_ORIENTATION_META
        )

        orientation_supported = cap.set(
            cv2.CAP_PROP_ORIENTATION_AUTO,
            1
        )

        orientation_enabled = cap.get(
            cv2.CAP_PROP_ORIENTATION_AUTO
        )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = cap.get(cv2.CAP_PROP_FPS)

        print("Total frames:", total_frames)
        print(f"FPS: {fps:.2f}")
        print("Rotation metadata:", rotation_metadata)
        print("Auto rotation supported:", orientation_supported)
        print("Auto rotation enabled:", orientation_enabled)

        if (
            not orientation_supported
            or orientation_enabled != 1
        ):
            raise RuntimeError(
                "Automatic video rotation is not enabled."
            )

        # ----------------------------------
        # MediaPipe Pose
        # ----------------------------------

        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose_model:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                if frame_idx == 0:

                    height, width = frame.shape[:2]

                    print(
                        f"Actual frame size: "
                        f"{width} x {height}"
                    )

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                result = pose_model.process(rgb)

                if result.pose_world_landmarks:

                    landmarks = (
                        result.pose_world_landmarks.landmark
                    )

                    if len(landmarks) == 33:

                        for landmark_idx, lm in enumerate(
                            landmarks
                        ):

                            rows.append([
                                frame_idx,
                                landmark_idx,
                                lm.x,
                                -lm.y,
                                lm.z,
                                lm.visibility
                            ])

                frame_idx += 1

                if frame_idx % 30 == 0:

                    print(
                        f"Processing: "
                        f"{frame_idx}/{total_frames}"
                    )

    finally:

        cap.release()

    # ======================================
    # 3. Validate Extracted Data
    # ======================================

    if frame_idx == 0 or not rows:

        raise RuntimeError(
            "No pose landmarks detected."
        )

    data = np.asarray(
        rows,
        dtype=np.float64
    )

    if data.ndim != 2 or data.shape[1] != 6:

        raise ValueError(
            f"Invalid data shape: {data.shape}"
        )

    if not np.isfinite(data).all():

        raise ValueError(
            "NaN or Inf detected."
        )

    frame_ids, counts = np.unique(
        data[:, 0],
        return_counts=True
    )

    if not np.all(counts == 33):

        raise ValueError(
            "Invalid landmark count."
        )

    detected_frames = len(frame_ids)

    detection_rate = (
        detected_frames / frame_idx * 100
    )

    visibility = data[:, 5].reshape(-1, 33)

    # ======================================
    # 4. Save Raw Keypoints
    # ======================================

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez_compressed(
        output_path,
        data=data
    )

    # ======================================
    # 5. Extraction Summary
    # ======================================

    print("\n===== EXTRACTION RESULT =====")
    print("Video:", video_path.name)
    print("Read frames:", frame_idx)
    print("Detected frames:", detected_frames)
    print(f"Detection rate: {detection_rate:.2f}%")
    print("Data shape:", data.shape)
    print("Saved:", output_path)

    print("\n===== LANDMARK VISIBILITY =====")

    groups = {
        "Shoulders": [11, 12],
        "Elbows": [13, 14],
        "Wrists": [15, 16],
        "Hips": [23, 24],
        "Knees": [25, 26],
        "Ankles": [27, 28],
        "Heels": [29, 30],
        "Feet": [31, 32]
    }

    for name, indices in groups.items():

        mean_visibility = np.mean(
            visibility[:, indices]
        )

        print(
            f"{name:12s}: "
            f"{mean_visibility:.3f}"
        )

    if detected_frames != frame_idx:

        print(
            "[WARNING] Missing pose frames detected."
        )

    if detected_frames < 30:

        print(
            "[WARNING] Fewer than 30 detected frames."
        )

    return {
        "frames": frame_idx,
        "detected_frames": detected_frames,
        "detection_rate": detection_rate
    }


# ==========================================
# 6. Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--classes",
        nargs="+",
        choices=CLASS_NAMES,
        default=["defense", "footwork"]
    )

    parser.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    success = []
    skipped = []
    failed = []

    print("=" * 60)
    print("BOXING 3D KEYPOINT EXTRACTION")
    print("Classes:", ", ".join(args.classes))
    print("=" * 60)

    for class_name in args.classes:

        video_dir = RAW_VIDEO_DIR / class_name

        output_dir = RAW_KEYPOINT_DIR / class_name

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        videos = sorted(
            video_dir.glob("*.mp4")
        )

        print("\n" + "-" * 60)
        print("CLASS:", class_name.upper())
        print("Videos found:", len(videos))
        print("-" * 60)

        if not videos:

            failed.append(
                f"{class_name}: No videos found"
            )

            continue

        if len(videos) != 6:

            print(
                "[WARNING] Expected 6 development videos."
            )

        for video_path in videos:

            output_path = (
                output_dir
                / f"{video_path.stem}.npz"
            )

            if (
                output_path.exists()
                and not args.overwrite
            ):

                print(
                    "[SKIPPED] Existing NPZ:",
                    output_path.name
                )

                skipped.append(video_path.name)

                continue

            try:

                extract_3d_keypoints(
                    video_path,
                    output_path
                )

                success.append(
                    video_path.name
                )

            except Exception as error:

                print(
                    "[FAILED]",
                    video_path.name,
                    error
                )

                failed.append(
                    video_path.name
                )

    # ======================================
    # 7. Final Summary
    # ======================================

    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETE")
    print("=" * 60)

    print("Success:", len(success))
    print("Skipped:", len(skipped))
    print("Failed:", len(failed))

    if success:

        print("\nSuccessful videos:")

        for name in success:
            print("  -", name)

    if skipped:

        print("\nSkipped videos:")

        for name in skipped:
            print("  -", name)

    if failed:

        print("\nFailed videos:")

        for name in failed:
            print("  -", name)

        raise SystemExit(1)


if __name__ == "__main__":
    main()