
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


# ==========================================
# 1. Project Settings
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.viser_test import PoseViser

RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"

CLASS_NAMES = ["attack", "defense", "footwork"]


# ==========================================
# 2. Get Original Video FPS
# ==========================================

def get_video_fps(video_path):

    cap = cv2.VideoCapture(
        str(video_path),
        cv2.CAP_FFMPEG
    )

    try:

        if cap.isOpened():

            fps = cap.get(cv2.CAP_PROP_FPS)

            if np.isfinite(fps) and fps > 0:
                return fps

    finally:

        cap.release()

    print("[WARNING] FPS unavailable. Using 30 FPS.")

    return 30.0


# ==========================================
# 3. Load and Validate Raw Keypoints
# ==========================================

def load_raw_keypoints(npz_path):

    if not npz_path.exists():

        raise FileNotFoundError(
            f"NPZ file not found: {npz_path}"
        )

    with np.load(
        npz_path,
        allow_pickle=False
    ) as npz:

        data = np.asarray(
            npz["data"],
            dtype=np.float64
        )

    if (
        data.ndim != 2
        or data.shape[1] != 6
        or len(data) == 0
    ):

        raise ValueError(
            f"Invalid data shape: {data.shape}"
        )

    if not np.isfinite(data).all():

        raise ValueError(
            "NaN or Inf detected."
        )

    if not np.all(
        data[:, :2] == np.floor(data[:, :2])
    ):

        raise ValueError(
            "Invalid frame or landmark IDs."
        )

    frame_ids = np.unique(
        data[:, 0].astype(int)
    )

    sequence = []
    visibility_sequence = []

    for frame_id in frame_ids:

        rows = data[data[:, 0] == frame_id]

        rows = rows[
            np.argsort(rows[:, 1])
        ]

        landmark_ids = rows[:, 1].astype(int)

        if (
            len(rows) != 33
            or not np.array_equal(
                landmark_ids,
                np.arange(33)
            )
        ):

            raise ValueError(
                f"Invalid landmarks in frame {frame_id}"
            )

        sequence.append(rows[:, 2:5])

        visibility_sequence.append(rows[:, 5])

    sequence = np.asarray(
        sequence,
        dtype=np.float32
    )

    visibility_sequence = np.asarray(
        visibility_sequence,
        dtype=np.float32
    )

    if (
        frame_ids[0] != 0
        or not np.all(np.diff(frame_ids) == 1)
    ):

        print(
            "[WARNING] Missing frame IDs detected."
        )

    print("\n===== RAW KEYPOINT DATA =====")
    print("File:", npz_path.name)
    print("Data shape:", data.shape)
    print("Sequence shape:", sequence.shape)
    print("Frame count:", len(sequence))

    return sequence, visibility_sequence


# ==========================================
# 4. Coordinate Quality Check
# ==========================================

def check_coordinate_direction(sequence):

    head = sequence[:, 0, :]

    feet = sequence[:, [31, 32], :].mean(
        axis=1
    )

    difference = head - feet

    axis_mean = np.mean(
        np.abs(difference),
        axis=0
    )

    dominant_axis = ["X", "Y", "Z"][
        np.argmax(axis_mean)
    ]

    upright_ratio = np.mean(
        difference[:, 1] > 0
    ) * 100

    print("\n===== COORDINATE CHECK =====")

    print(
        "Mean absolute head-to-foot:",
        np.round(axis_mean, 4)
    )

    print("Dominant axis:", dominant_axis)

    print(
        f"Head above feet: "
        f"{upright_ratio:.2f}%"
    )

    if dominant_axis != "Y":

        print(
            "[WARNING] Check coordinate direction."
        )


# ==========================================
# 5. Landmark Visibility
# ==========================================

def check_landmark_visibility(visibility):

    groups = {
        "Head": [0, 7, 8],
        "Shoulders": [11, 12],
        "Elbows": [13, 14],
        "Wrists": [15, 16],
        "Hips": [23, 24],
        "Knees": [25, 26],
        "Ankles": [27, 28],
        "Heels": [29, 30],
        "Feet": [31, 32]
    }

    print("\n===== LANDMARK VISIBILITY =====")

    for name, indices in groups.items():

        score = np.mean(
            visibility[:, indices]
        )

        print(f"{name:12s}: {score:.3f}")


# ==========================================
# 6. Visualization-only Height Correction
# ==========================================

def create_height_corrected_sequence(raw_seq):

    seq = raw_seq.copy()

    foot_y = np.minimum(
        seq[:, 31, 1],
        seq[:, 32, 1]
    )

    seq[:, :, 1] -= foot_y[:, None]

    seq[:, :, 1] = np.maximum(
        seq[:, :, 1],
        0
    )

    return seq


# ==========================================
# 7. Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "video",
        nargs="?",
        default="Defense_01",
        help="Example: Defense_01"
    )

    parser.add_argument(
        "--raw",
        action="store_true",
        help="Disable visualization height correction"
    )

    args = parser.parse_args()

    video_name = Path(args.video).stem

    class_name = video_name.split("_")[0].lower()

    if class_name not in CLASS_NAMES:

        raise ValueError(
            f"Unknown class: {class_name}"
        )

    npz_path = (
        RAW_KEYPOINT_DIR
        / class_name
        / f"{video_name}.npz"
    )

    video_path = (
        RAW_VIDEO_DIR
        / class_name
        / f"{video_name}.mp4"
    )

    fps = get_video_fps(video_path)

    print("=" * 60)
    print("BOXING 3D KEYPOINT VISUALIZATION")
    print("=" * 60)

    print("Class:", class_name.upper())
    print("Video:", video_name)
    print(f"Playback FPS: {fps:.2f}")

    raw_seq, visibility = load_raw_keypoints(
        npz_path
    )

    check_coordinate_direction(raw_seq)

    check_landmark_visibility(visibility)

    if args.raw:

        visual_seq = raw_seq.copy()

        print("\nVisualization mode: RAW")

    else:

        visual_seq = create_height_corrected_sequence(
            raw_seq
        )

        print("\nVisualization mode: HEIGHT CORRECTED")

    print("Coordinate system: Y-up")
    print("Ground plane: XZ")
    print("Original NPZ remains unchanged.")

    viewer = PoseViser(
        fps=fps,
        grid_size=1.5,
        grid_spacing=0.15,
        port=8080
    )

    print("\nBrowser: http://localhost:8080")

    viewer.play_sequence(visual_seq)


if __name__ == "__main__":
    main()