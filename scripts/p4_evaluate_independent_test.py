
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

from p3_train_mlp import ActionMLP, save_confusion

from p3_train_body_features import (
    make_features,
    FEATURE_NAMES
)


# ==========================================
# 1. Project Settings
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TEST = ROOT / "data" / "test_processed" / "fps30"

OUT = ROOT / "results" / "independent_test"

LABELS = {
    "attack": 0,
    "defense": 1,
    "footwork": 2
}

NAMES = list(LABELS)
IDS = list(LABELS.values())

DEVICE = torch.device("cpu")

EXPECTED = [73, 71, 82, 67, 67, 179]


# ==========================================
# 2. Load Independent Test Data
# ==========================================

def load_test():

    xs = []
    rows = []

    fps = json.loads(
        (ROOT / "data" / "test_video_fps.json").read_text(
            encoding="utf-8"
        )
    )

    for cls, label in LABELS.items():

        for i in (1, 2):

            name = f"{cls.capitalize()}_Test_{i:02d}"

            video = f"{cls}/{name}"

            motion = np.load(
                TEST / cls / f"{name}.npy",
                allow_pickle=False
            )

            expected = EXPECTED[
                label * 2 + i - 1
            ]

            if (
                motion.shape != (expected, 33, 3)
                or not np.isfinite(motion).all()
                or fps.get(video) != 30.0
            ):

                raise ValueError(
                    f"Unexpected test data: {video}"
                )

            for start in range(
                0,
                len(motion) - 30 + 1,
                15
            ):

                rows.append({
                    "index": len(xs),
                    "video": video,
                    "label": label,
                    "true_class": cls,
                    "start_frame": start,
                    "end_frame_exclusive": start + 30
                })

                xs.append(
                    motion[start:start + 30].reshape(
                        30, 99
                    )
                )

    X = np.asarray(
        xs,
        dtype=np.float32
    )

    if X.shape != (26, 30, 99):

        raise ValueError(
            f"Unexpected test shape: {X.shape}"
        )

    return X, pd.DataFrame(rows)


# ==========================================
# 3. Check Class Labels
# ==========================================

def check_labels(folder):

    labels = json.loads(
        (folder / "labels.json").read_text(
            encoding="utf-8"
        )
    )

    if labels != LABELS:

        raise ValueError(
            f"Label mismatch: {folder}"
        )


# ==========================================
# 4. Model Prediction
# ==========================================

def predict(model_path, X, input_size):

    model = ActionMLP(
        input_size=input_size,
        num_classes=3
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    with torch.inference_mode():

        probs = model(
            torch.tensor(
                X,
                dtype=torch.float32,
                device=DEVICE
            )
        ).softmax(dim=1).cpu().numpy()

    if not np.isfinite(probs).all():

        raise ValueError(
            "Invalid predictions"
        )

    return probs


# ==========================================
# 5. Evaluate Sequence and Video Predictions
# ==========================================

def evaluate(mode, rows, probs):

    folder = OUT / mode

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    seq = rows.copy()

    seq["predicted_label"] = probs.argmax(
        axis=1
    )

    seq["predicted_class"] = [
        NAMES[i]
        for i in seq["predicted_label"]
    ]

    seq["confidence"] = probs.max(axis=1)

    seq["correct"] = (
        seq["label"]
        == seq["predicted_label"]
    )

    for i, name in enumerate(NAMES):

        seq[f"prob_{name}"] = probs[:, i]

    videos = []

    for video, r in seq.groupby(
        "video",
        sort=False
    ):

        a = int(
            r["label"].iloc[0]
        )

        avg = probs[
            r["index"].to_numpy(dtype=int)
        ].mean(axis=0)

        b = int(avg.argmax())

        record = dict(
            video=video,
            windows=len(r),
            true_label=a,
            predicted_label=b,
            true_class=NAMES[a],
            predicted_class=NAMES[b],
            confidence=float(avg.max()),
            correct=a == b
        )

        record.update({
            f"prob_{n}": float(avg[i])
            for i, n in enumerate(NAMES)
        })

        videos.append(record)

    vid = pd.DataFrame(videos)

    seq.to_csv(
        folder / "sequence_predictions.csv",
        index=False
    )

    vid.to_csv(
        folder / "video_predictions.csv",
        index=False
    )

    metrics = {"mode": mode}

    reports = []

    for level, y, p in [

        (
            "sequence",
            seq["label"],
            seq["predicted_label"]
        ),

        (
            "video",
            vid["true_label"],
            vid["predicted_label"]
        )

    ]:

        acc = accuracy_score(y, p)

        f1 = f1_score(
            y,
            p,
            labels=IDS,
            average="macro",
            zero_division=0
        )

        metrics[f"{level}_accuracy"] = acc

        metrics[f"{level}_macro_f1"] = f1

        reports.append(
            f"{level}: accuracy={acc:.2%}, "
            f"macro F1={f1:.4f}\n"
            + classification_report(
                y,
                p,
                labels=IDS,
                target_names=NAMES,
                digits=4,
                zero_division=0
            )
        )

        filename = (
            "confusion_matrix.png"
            if level == "sequence"
            else "confusion_matrix_video.png"
        )

        save_confusion(
            y,
            p,
            NAMES,
            folder / filename,
            f"{mode} | Test {level} "
            f"(n={len(y)}) | {acc:.2%}"
        )

    report = "\n".join(reports)

    (folder / "metrics.txt").write_text(
        report,
        encoding="utf-8"
    )

    print(
        f"\n===== {mode.upper()} TEST RESULTS ====="
    )

    print(report)

    print(
        vid[[
            "video",
            "true_class",
            "predicted_class",
            "confidence",
            "correct"
        ]].to_string(index=False)
    )

    return metrics


# ==========================================
# 6. Main
# ==========================================

def main():

    torch.set_num_threads(1)

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    check_labels(
        ROOT / "data" / "dataset"
    )

    check_labels(
        ROOT / "data" / "dataset_extra_attack"
    )

    X, rows = load_test()

    rows.to_csv(
        OUT / "test_manifest.csv",
        index=False
    )

    print("===== INDEPENDENT TEST =====")

    print(
        "Videos:",
        rows["video"].nunique()
    )

    print("Sequences:", len(X))

    print(
        "Class counts:",
        rows.groupby("true_class").size().to_dict()
    )


    # ======================================
    # 7. Model Paths
    # ======================================

    baseline = (
        ROOT / "checkpoints" / "best_mlp.pth"
    )

    final_dir = (
        ROOT / "checkpoints" / "extra_attack"
    )


    # ======================================
    # 8. Final Model Feature Preparation
    # ======================================

    F = make_features(X)

    with np.load(
        final_dir / "feature_scaler.npz",
        allow_pickle=False
    ) as scaler:

        mean = scaler["mean"]

        std = scaler["std"]

        names = scaler["feature_names"].tolist()

    expected_names = [
        f"{stat}_{name}"
        for stat in ("mean", "std", "p90")
        for name in FEATURE_NAMES
    ]

    if (
        F.shape != (len(X), 45)
        or mean.shape != (45,)
        or std.shape != (45,)
        or names != expected_names
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or np.any(std <= 0)
    ):

        raise ValueError(
            "Feature scaler mismatch"
        )

    F = (
        (F - mean) / std
    ).astype(np.float32)

    if not np.isfinite(F).all():

        raise ValueError(
            "Invalid test features"
        )


    # ======================================
    # 9. Independent Test Predictions
    # ======================================

    a = predict(
        baseline,
        X,
        30 * 99
    )

    f = predict(
        final_dir / "best_mlp.pth",
        F,
        45
    )

    table = pd.DataFrame([

        evaluate(
            "baseline",
            rows,
            a
        ),

        evaluate(
            "extra_attack",
            rows,
            f
        )

    ])

    table.to_csv(
        OUT / "summary.csv",
        index=False
    )


    # ======================================
    # 10. Accuracy Comparison Graph
    # ======================================

    ax = table.set_index("mode")[
        [
            "sequence_accuracy",
            "video_accuracy"
        ]
    ].mul(100).plot.bar(
        rot=0,
        figsize=(7, 5)
    )

    ax.set(
        ylabel="Accuracy (%)",
        ylim=(0, 105),
        title="Independent Test Accuracy"
    )

    ax.legend([
        "Sequence",
        "Video"
    ])

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.figure.tight_layout()

    ax.figure.savefig(
        OUT / "accuracy_comparison.png",
        dpi=180
    )

    plt.close(ax.figure)


    # ======================================
    # 11. Final Summary
    # ======================================

    print(
        "\n===== INDEPENDENT TEST COMPLETE ====="
    )

    print(
        table.to_string(index=False)
    )

    print("Results:", OUT)

    print(
        "Model weights and training data "
        "were not modified."
    )


if __name__ == "__main__":
    main()