
import csv
import json
from pathlib import Path

import numpy as np

from p1_extract_local_videos import extract_3d_keypoints

from p1_2_post_processing import (
    load_motion,
    get_source_fps,
    nominal_fps,
    resample_motion
)


ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "data" / "test_videos"
RAW_DIR = ROOT / "data" / "test_keypoints"

PROCESSED_DIR = (
    ROOT / "data" / "test_processed" / "fps30"
)

FPS_PATH = ROOT / "data" / "test_video_fps.json"

RESULTS_DIR = ROOT / "results" / "independent_test"

CLASS_NAMES = [
    "attack",
    "defense",
    "footwork"
]

SEQ_LENGTH = 30
STRIDE = 15


def main():

    fps_info = {}

    if FPS_PATH.exists():

        fps_info = json.loads(
            FPS_PATH.read_text(encoding="utf-8")
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = []
    failed = []

    print("=" * 60)
    print("INDEPENDENT TEST DATA PREPARATION")
    print("=" * 60)

    for class_name in CLASS_NAMES:

        raw_out = RAW_DIR / class_name

        processed_out = PROCESSED_DIR / class_name

        raw_out.mkdir(
            parents=True,
            exist_ok=True
        )

        processed_out.mkdir(
            parents=True,
            exist_ok=True
        )

        print(f"\nCLASS: {class_name.upper()}")

        for number in (1, 2):

            name = (
                f"{class_name.capitalize()}"
                f"_Test_{number:02d}"
            )

            video_path = (
                VIDEO_DIR
                / class_name
                / f"{name}.mp4"
            )

            npz_path = (
                raw_out / f"{name}.npz"
            )

            npy_path = (
                processed_out / f"{name}.npy"
            )

            key = f"{class_name}/{name}"

            try:

                if not npz_path.exists():

                    if not video_path.is_file():

                        raise FileNotFoundError(
                            f"Video not found: {video_path}"
                        )

                    extract_3d_keypoints(
                        video_path,
                        npz_path
                    )

                else:

                    print(
                        "[SKIPPED EXTRACTION]",
                        npz_path.name
                    )

                raw = load_motion(npz_path)

                source_fps = get_source_fps(
                    video_path,
                    key,
                    fps_info
                )

                used_fps = nominal_fps(
                    source_fps
                )

                motion = resample_motion(
                    raw,
                    used_fps
                )

                if not np.isfinite(motion).all():

                    raise ValueError(
                        "NaN or Inf detected"
                    )

                windows = max(
                    0,
                    (len(motion) - SEQ_LENGTH)
                    // STRIDE + 1
                )

                if windows == 0:

                    raise ValueError(
                        "Fewer than 30 frames"
                    )

                np.save(
                    npy_path,
                    motion.astype(np.float32)
                )

                summary.append({
                    "class": class_name,
                    "video": name,
                    "original_fps": source_fps,
                    "target_fps": 30,
                    "original_frames": len(raw),
                    "resampled_frames": len(motion),
                    "sequences": windows
                })

                print(
                    f"[SUCCESS] {name} | "
                    f"{source_fps:.2f} -> 30 FPS | "
                    f"{len(raw)} -> {len(motion)} frames | "
                    f"windows: {windows}"
                )

            except Exception as error:

                failed.append(name)

                print(
                    "[FAILED]",
                    name,
                    error
                )

    FPS_PATH.write_text(
        json.dumps(fps_info, indent=2),
        encoding="utf-8"
    )

    if summary:

        summary_path = (
            RESULTS_DIR
            / "test_preprocessing_summary.csv"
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

    print("\n" + "=" * 60)
    print("TEST DATA PREPARATION COMPLETE")
    print("=" * 60)

    print("Success:", len(summary))
    print("Failed:", len(failed))

    print(
        "Total original frames:",
        sum(
            r["original_frames"]
            for r in summary
        )
    )

    print(
        "Total processed frames:",
        sum(
            r["resampled_frames"]
            for r in summary
        )
    )

    print(
        "Total sequences:",
        sum(
            r["sequences"]
            for r in summary
        )
    )

    print("Raw keypoints:", RAW_DIR)

    print("Processed data:", PROCESSED_DIR)

    print(
        "Training datasets and models "
        "were not modified."
    )

    if failed:

        print("Failed videos:", failed)

        raise SystemExit(1)


if __name__ == "__main__":
    main()