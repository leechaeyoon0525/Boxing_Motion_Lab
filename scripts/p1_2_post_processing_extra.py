
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from p1_2_post_processing import (
    load_motion,
    get_source_fps,
    nominal_fps,
    resample_motion,
    height_correct
)


# ==========================================
# 1. Project Settings
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "data" / "extra_videos" / "attack"
RAW_DIR = ROOT / "data" / "extra_keypoints" / "attack"

OUT_DIR = (
    ROOT / "data" / "extra_processed" / "fps30" / "attack"
)

FPS_PATH = ROOT / "data" / "extra_video_fps.json"
RESULTS_DIR = ROOT / "results"

VIDEO_NAMES = [
    "Attack_Extra_01",
    "Attack_Extra_02",
    "Attack_Extra_03",
    "Attack_Extra_04"
]

SEQ_LENGTH = 30
STRIDE = 15


# ==========================================
# 2. Load FPS Information
# ==========================================

def load_fps_info():

    if FPS_PATH.exists():

        return json.loads(
            FPS_PATH.read_text(encoding="utf-8")
        )

    return {}


# ==========================================
# 3. Visualize Extra Keypoints
# ==========================================

def visualize(name, raw_mode):

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from utils.viser_test import PoseViser

    npz_path = RAW_DIR / f"{name}.npz"
    video_path = VIDEO_DIR / f"{name}.mp4"

    motion = load_motion(npz_path)

    fps = get_source_fps(
        video_path,
        f"attack/{name}",
        load_fps_info()
    )

    if raw_mode:

        visual_motion = motion.copy()
        mode = "RAW"

    else:

        visual_motion = height_correct(motion)
        mode = "HEIGHT CORRECTED"

    print("===== EXTRA KEYPOINT VISUALIZATION =====")
    print("Video:", name)
    print("Shape:", motion.shape)
    print("FPS:", fps)
    print("Mode:", mode)

    viewer = PoseViser(
        fps=fps,
        grid_size=1.5,
        grid_spacing=0.15,
        port=8080
    )

    print("Browser: http://localhost:8080")

    viewer.play_sequence(visual_motion)


# ==========================================
# 4. Extra Data Preprocessing
# ==========================================

def preprocess():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fps_info = load_fps_info()

    summary = []

    print("===== EXTRA ATTACK PREPROCESSING =====")

    for name in VIDEO_NAMES:

        npz_path = RAW_DIR / f"{name}.npz"
        video_path = VIDEO_DIR / f"{name}.mp4"

        raw = load_motion(npz_path)

        original_fps = get_source_fps(
            video_path,
            f"attack/{name}",
            fps_info
        )

        used_fps = nominal_fps(original_fps)

        motion = resample_motion(
            raw,
            used_fps
        )

        if not np.isfinite(motion).all():

            raise ValueError(
                f"Invalid motion data: {name}"
            )

        windows = max(
            0,
            (len(motion) - SEQ_LENGTH) // STRIDE + 1
        )

        if windows == 0:

            raise ValueError(
                f"Video too short: {name}"
            )

        np.save(
            OUT_DIR / f"{name}.npy",
            motion.astype(np.float32)
        )

        summary.append({
            "class": "attack",
            "video": name,
            "original_fps": original_fps,
            "used_source_fps": used_fps,
            "target_fps": 30,
            "original_frames": len(raw),
            "resampled_frames": len(motion),
            "sequences": windows
        })

        print(
            f"{name}: "
            f"{original_fps:.2f} -> 30 FPS | "
            f"{len(raw)} -> {len(motion)} frames | "
            f"windows: {windows}"
        )

    FPS_PATH.write_text(
        json.dumps(fps_info, indent=2),
        encoding="utf-8"
    )

    summary_path = (
        RESULTS_DIR / "extra_preprocessing_summary.csv"
    )

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0])
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\n===== PREPROCESSING COMPLETE =====")

    print("Total videos:", len(summary))

    print(
        "Total frames:",
        sum(r["resampled_frames"] for r in summary)
    )

    print(
        "Total sequences:",
        sum(r["sequences"] for r in summary)
    )

    print("Saved to:", OUT_DIR)
    print("FPS info:", FPS_PATH)
    print("Summary:", summary_path)

    print("Original datasets were not modified.")


# ==========================================
# 5. Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--view",
        choices=VIDEO_NAMES
    )

    parser.add_argument(
        "--raw",
        action="store_true"
    )

    args = parser.parse_args()

    if args.view:

        visualize(
            args.view,
            args.raw
        )

    else:

        if args.raw:
            parser.error("--raw requires --view")

        preprocess()


if __name__ == "__main__":
    main()