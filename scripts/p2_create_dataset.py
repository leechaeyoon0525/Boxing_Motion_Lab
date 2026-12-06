
import argparse
import csv
import json
from pathlib import Path

import numpy as np


# ==========================================
# 1. Project Settings
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"

CLASS_NAMES = ["attack", "defense", "footwork"]

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42
FPS = 30


# ==========================================
# 2. Load and Validate Motion Data
# ==========================================

def load_motion(path):

    motion = np.load(
        path,
        allow_pickle=False
    )

    if (
        motion.ndim != 3
        or motion.shape[1:] != (33, 3)
    ):

        raise ValueError(
            f"Invalid shape: {path}: {motion.shape}"
        )

    if len(motion) < SEQ_LENGTH:

        raise ValueError(
            f"Too short: {path}"
        )

    if not np.isfinite(motion).all():

        raise ValueError(
            f"NaN or Inf: {path}"
        )

    return motion.astype(np.float32)


# ==========================================
# 3. Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["fps30", "height_corrected"],
        default="fps30"
    )

    args = parser.parse_args()

    input_dir = PROCESSED_DIR / args.mode

    output_dir = ROOT / "data" / (
        "dataset"
        if args.mode == "fps30"
        else "dataset_height_corrected"
    )

    rng = np.random.default_rng(SEED)

    labels = {
        name: i
        for i, name in enumerate(CLASS_NAMES)
    }

    X = {
        "train": [],
        "val": []
    }

    y = {
        "train": [],
        "val": []
    }

    manifest = []
    splits = {}

    print("=" * 60)
    print("BOXING DATASET CREATION")
    print("=" * 60)

    print("Mode:", args.mode)
    print("Seed:", SEED)
    print("Sequence length:", SEQ_LENGTH)
    print("Stride:", STRIDE)

    # ======================================
    # 4. Video-level Data Split
    # ======================================

    for class_name in CLASS_NAMES:

        reference_dir = (
            PROCESSED_DIR
            / "fps30"
            / class_name
        )

        names = sorted(
            p.name
            for p in reference_dir.glob("*.npy")
        )

        current = sorted(
            p.name
            for p in (
                input_dir / class_name
            ).glob("*.npy")
        )

        if names != current:

            raise ValueError(
                f"Video lists do not match: {class_name}"
            )

        if len(names) < 2:

            raise ValueError(
                f"At least 2 videos required: {class_name}"
            )

        if len(names) != 6:

            print(
                f"[WARNING] {class_name}: "
                f"expected 6 videos, found {len(names)}"
            )

        rng.shuffle(names)

        n_val = min(
            len(names) - 1,
            max(
                1,
                round(len(names) * VAL_RATIO)
            )
        )

        splits[class_name] = {
            "train": names[n_val:],
            "val": names[:n_val]
        }

        print("\n" + "-" * 60)
        print("CLASS:", class_name.upper())
        print("-" * 60)

        # ==================================
        # 5. Sliding Window
        # ==================================

        for split in ("train", "val"):

            for name in splits[class_name][split]:

                motion = load_motion(
                    input_dir / class_name / name
                )

                if args.mode != "fps30":

                    reference = load_motion(
                        reference_dir / name
                    )

                    if motion.shape != reference.shape:

                        raise ValueError(
                            f"Frame counts do not match: {name}"
                        )

                count = 0

                for start in range(
                    0,
                    len(motion) - SEQ_LENGTH + 1,
                    STRIDE
                ):

                    end = start + SEQ_LENGTH

                    manifest.append({
                        "split": split,
                        "index": len(X[split]),
                        "class": class_name,
                        "label": labels[class_name],
                        "video": (
                            f"{class_name}/{Path(name).stem}"
                        ),
                        "start_frame": start,
                        "end_frame_exclusive": end
                    })

                    sequence = motion[start:end]

                    sequence = sequence.reshape(
                        SEQ_LENGTH,
                        99
                    )

                    X[split].append(sequence)

                    y[split].append(
                        labels[class_name]
                    )

                    count += 1

                print(
                    f"  {split:5s} | "
                    f"{name:18s} | "
                    f"{count:3d} sequences"
                )

    # ======================================
    # 6. Save Dataset
    # ======================================

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print("DATASET COMPLETE")
    print("=" * 60)

    for split in ("train", "val"):

        features = np.asarray(
            X[split],
            dtype=np.float32
        )

        targets = np.asarray(
            y[split],
            dtype=np.int64
        )

        np.save(
            output_dir / f"X_{split}.npy",
            features
        )

        np.save(
            output_dir / f"y_{split}.npy",
            targets
        )

        print(f"\nX_{split}: {features.shape}")
        print(f"y_{split}: {targets.shape}")

        counts = np.bincount(
            targets,
            minlength=len(labels)
        )

        print(
            "Class counts:",
            dict(
                zip(
                    CLASS_NAMES,
                    counts.tolist()
                )
            )
        )

    # ======================================
    # 7. Save Labels
    # ======================================

    (output_dir / "labels.json").write_text(
        json.dumps(
            labels,
            indent=2
        ),
        encoding="utf-8"
    )

    # ======================================
    # 8. Save Dataset Information
    # ======================================

    info = {
        "mode": args.mode,
        "fps": FPS,
        "sequence_length": SEQ_LENGTH,
        "stride": STRIDE,
        "seed": SEED,
        "validation_ratio": VAL_RATIO,
        "video_splits": splits
    }

    (output_dir / "dataset_info.json").write_text(
        json.dumps(
            info,
            indent=2
        ),
        encoding="utf-8"
    )

    # ======================================
    # 9. Save Sequence Manifest
    # ======================================

    with (
        output_dir / "sequence_manifest.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(manifest[0])
        )

        writer.writeheader()
        writer.writerows(manifest)

    # ======================================
    # 10. Final Summary
    # ======================================

    print("\n===== FINAL SUMMARY =====")

    print("Labels:", labels)

    print(
        "Train sequences:",
        len(X["train"])
    )

    print(
        "Validation sequences:",
        len(X["val"])
    )

    print(
        "Total sequences:",
        len(manifest)
    )

    print("Saved to:", output_dir)

    print(
        "Original and processed "
        "keypoints were not modified."
    )


if __name__ == "__main__":

    print(
        "[START] p2_create_dataset.py",
        flush=True
    )

    print(
        "Script:",
        Path(__file__).resolve(),
        flush=True
    )

    main()