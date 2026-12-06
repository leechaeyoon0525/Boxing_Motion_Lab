
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

from p3_train_mlp import (
    ActionMLP,
    load_split,
    run_epoch,
    save_confusion,
    SEED,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE
)


# ==========================================
# 1. Project Settings
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "data" / "dataset"
DATA = ROOT / "data" / "dataset_body_features"
MODELS = ROOT / "checkpoints" / "body_features"
RESULTS = ROOT / "results" / "body_features"

FEATURE_NAMES = [
    "arm_extension_max",
    "arm_extension_mean",
    "elbow_angle_max",
    "head_horizontal_offset",
    "head_height",
    "torso_lean",
    "knee_angle_mean",
    "foot_spacing",
    "foot_height_difference",
    "wrist_speed_max",
    "head_speed",
    "shoulder_speed",
    "foot_speed_max",
    "knee_speed_max",
    "foot_spacing_speed"
]


# ==========================================
# 2. Geometry and Motion Functions
# ==========================================

def norm(a):

    return np.linalg.norm(a, axis=-1)


def angle(a, b, c):

    u = a - b
    v = c - b

    cosine = (
        np.sum(u * v, axis=-1)
        / np.maximum(norm(u) * norm(v), 1e-8)
    )

    return np.arccos(
        np.clip(cosine, -1, 1)
    ) / np.pi


def speed(a):

    s = np.empty(
        a.shape[:-1],
        dtype=np.float32
    )

    s[:, 3:] = norm(
        a[:, 3:] - a[:, :-3]
    ) * 10.0

    s[:, :3] = s[:, 3:4]

    return s


# ==========================================
# 3. Body Feature Extraction
# ==========================================

def make_features(X):

    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 3 or X.shape[1:] != (30, 99):

        raise ValueError(
            f"Invalid input shape: {X.shape}"
        )

    p = X.reshape(-1, 30, 33, 3)

    hip = p[:, :, [23, 24]].mean(axis=2)

    shoulder = p[:, :, [11, 12]].mean(axis=2)

    scale = np.median(
        norm(shoulder - hip),
        axis=1
    )

    if np.any(scale < 1e-6):

        raise ValueError("Invalid torso scale")

    p = (
        p - hip[:, :, None, :]
    ) / scale[:, None, None, None]

    head = p[:, :, 0]

    shoulder = p[:, :, [11, 12]].mean(axis=2)

    shoulders = p[:, :, [11, 12]]
    elbows = p[:, :, [13, 14]]
    wrists = p[:, :, [15, 16]]

    hips = p[:, :, [23, 24]]
    knees = p[:, :, [25, 26]]
    ankles = p[:, :, [27, 28]]
    feet = p[:, :, [31, 32]]

    extension = norm(wrists - shoulders)

    elbow_angle = angle(
        shoulders, elbows, wrists
    )

    knee_angle = angle(
        hips, knees, ankles
    )

    foot_gap = norm(
        (feet[:, :, 0] - feet[:, :, 1])[..., [0, 2]]
    )

    frame_features = np.stack([

        extension.max(axis=2),

        extension.mean(axis=2),

        elbow_angle.max(axis=2),

        norm(head[..., [0, 2]]),

        head[..., 1],

        norm(shoulder[..., [0, 2]]),

        knee_angle.mean(axis=2),

        foot_gap,

        np.abs(
            feet[:, :, 0, 1] - feet[:, :, 1, 1]
        ),

        speed(wrists).max(axis=2),

        speed(head),

        speed(shoulder),

        speed(feet).max(axis=2),

        speed(knees).max(axis=2),

        speed(foot_gap[..., None])

    ], axis=2)

    features = np.concatenate([

        frame_features.mean(axis=1),

        frame_features.std(axis=1),

        np.percentile(
            frame_features, 90, axis=1
        )

    ], axis=1).astype(np.float32)

    if not np.isfinite(features).all():

        raise ValueError("Invalid body features")

    return features


# ==========================================
# 4. Main
# ==========================================

def main():

    for folder in (DATA, MODELS, RESULTS):

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

    torch.manual_seed(SEED)

    np.random.seed(SEED)

    torch.set_num_threads(1)

    device = torch.device("cpu")

    labels = json.loads(
        (BASE / "labels.json").read_text(
            encoding="utf-8"
        )
    )

    info = json.loads(
        (BASE / "dataset_info.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        labels != {
            "attack": 0,
            "defense": 1,
            "footwork": 2
        }
        or info["mode"] != "fps30"
        or info["fps"] != 30
    ):

        raise ValueError(
            "Expected original fps30 dataset"
        )

    names = sorted(labels, key=labels.get)

    ids = list(range(len(names)))


    # ======================================
    # 5. Verify Video Split
    # ======================================

    manifest = pd.read_csv(
        BASE / "sequence_manifest.csv"
    )

    train_rows = manifest[
        manifest["split"] == "train"
    ].sort_values("index")

    val_rows = manifest[
        manifest["split"] == "val"
    ].sort_values("index").copy()

    if set(train_rows["video"]) & set(val_rows["video"]):

        raise ValueError("Video overlap")

    X_train, y_train = load_split(
        BASE, "train", len(names)
    )

    X_val, y_val = load_split(
        BASE, "val", len(names)
    )

    for rows, y in [
        (train_rows, y_train),
        (val_rows, y_val)
    ]:

        if (
            not np.array_equal(
                rows["index"].to_numpy(),
                np.arange(len(y))
            )
            or not np.array_equal(
                rows["label"].to_numpy(),
                y.numpy()
            )
        ):

            raise ValueError("Manifest mismatch")


    # ======================================
    # 6. Extract and Standardize Features
    # ======================================

    F_train = make_features(X_train.numpy())

    F_val = make_features(X_val.numpy())

    mean = F_train.mean(axis=0)

    std = F_train.std(axis=0)

    std = np.where(
        std > 1e-6,
        std,
        1.0
    ).astype(np.float32)

    F_train = (F_train - mean) / std

    F_val = (F_val - mean) / std

    feature_names = [
        f"{stat}_{name}"
        for stat in ("mean", "std", "p90")
        for name in FEATURE_NAMES
    ]

    np.savez(
        MODELS / "feature_scaler.npz",
        mean=mean,
        std=std,
        feature_names=feature_names
    )


    # ======================================
    # 7. Save Feature Dataset
    # ======================================

    for split, F, y in [

        ("train", F_train, y_train),

        ("val", F_val, y_val)

    ]:

        np.save(
            DATA / f"X_{split}.npy",
            F
        )

        np.save(
            DATA / f"y_{split}.npy",
            y.numpy()
        )

    for filename in (
        "labels.json",
        "sequence_manifest.csv"
    ):

        shutil.copy2(
            BASE / filename,
            DATA / filename
        )

    info.update(
        mode="body_features",
        source_mode="fps30",
        features=feature_names,
        input_size=45,
        speed_lag_frames=3,
        scaler="train_only"
    )

    (DATA / "dataset_info.json").write_text(
        json.dumps(info, indent=2),
        encoding="utf-8"
    )


    # ======================================
    # 8. Initialize Model
    # ======================================

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(F_train),
            y_train
        ),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(F_val),
            y_val
        ),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = ActionMLP(
        input_size=F_train.shape[1],
        num_classes=len(names)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    model_path = MODELS / "best_mlp.pth"

    best_acc = -1.0

    best_epoch = 0

    history = []

    print("===== BODY FEATURES MLP =====")

    print(
        "Device:", device,
        "Train:", F_train.shape,
        "Validation:", F_val.shape
    )

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )


    # ======================================
    # 9. Train Model
    # ======================================

    for epoch in range(1, EPOCHS + 1):

        tl, ta = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        vl, va = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        history.append(dict(
            epoch=epoch,
            train_loss=tl,
            train_accuracy=ta,
            val_loss=vl,
            val_accuracy=va
        ))

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {tl:.4f} | "
            f"Train Acc: {ta:.3f} | "
            f"Val Loss: {vl:.4f} | "
            f"Val Acc: {va:.3f}"
        )

        if va > best_acc:

            best_acc = va

            best_epoch = epoch

            torch.save(
                model.state_dict(),
                model_path
            )

    h = pd.DataFrame(history)

    h.to_csv(
        RESULTS / "training_history.csv",
        index=False
    )


    # ======================================
    # 10. Evaluate Best Model
    # ======================================

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    with torch.no_grad():

        probs = torch.softmax(
            model(
                torch.from_numpy(F_val).to(device)
            ),
            dim=1
        ).cpu().numpy()

    true = y_val.numpy()

    pred = probs.argmax(axis=1)

    val_rows["predicted_label"] = pred

    val_rows["predicted_class"] = [
        names[i] for i in pred
    ]

    val_rows["confidence"] = probs.max(axis=1)

    val_rows["correct"] = true == pred

    for i, name in enumerate(names):

        val_rows[f"prob_{name}"] = probs[:, i]

    val_rows.to_csv(
        RESULTS / "validation_predictions.csv",
        index=False
    )


    # ======================================
    # 11. Video-level Evaluation
    # ======================================

    videos = []

    for video, rows in val_rows.groupby(
        "video",
        sort=False
    ):

        if rows["label"].nunique() != 1:

            raise ValueError(
                f"Conflicting labels: {video}"
            )

        avg = probs[
            rows["index"].to_numpy(dtype=int)
        ].mean(axis=0)

        a = int(rows["label"].iloc[0])

        b = int(avg.argmax())

        videos.append(dict(
            video=video,
            windows=len(rows),
            true_label=a,
            predicted_label=b,
            true_class=names[a],
            predicted_class=names[b],
            confidence=float(avg.max()),
            correct=a == b
        ))

    video_df = pd.DataFrame(videos)

    video_df.to_csv(
        RESULTS / "video_predictions.csv",
        index=False
    )

    vt = video_df["true_label"].to_numpy()

    vp = video_df["predicted_label"].to_numpy()

    acc = accuracy_score(true, pred)

    vacc = accuracy_score(vt, vp)

    f1 = f1_score(
        true, pred,
        labels=ids,
        average="macro",
        zero_division=0
    )

    vf1 = f1_score(
        vt, vp,
        labels=ids,
        average="macro",
        zero_division=0
    )


    # ======================================
    # 12. Classification Report
    # ======================================

    report = classification_report(
        true, pred,
        labels=ids,
        target_names=names,
        digits=4,
        zero_division=0
    )

    vreport = classification_report(
        vt, vp,
        labels=ids,
        target_names=names,
        digits=4,
        zero_division=0
    )

    metrics = (
        f"Mode: body_features\n"
        f"Best epoch: {best_epoch}\n"
        f"Validation sequence accuracy: {acc:.4f}\n"
        f"Validation sequence macro F1: {f1:.4f}\n\n"
        f"{report}\n"
        f"Validation video accuracy: {vacc:.4f}\n"
        f"Validation video macro F1: {vf1:.4f}\n\n"
        f"{vreport}\n"
        "Validation results, not independent test results.\n"
    )

    (RESULTS / "validation_metrics.txt").write_text(
        metrics,
        encoding="utf-8"
    )


    # ======================================
    # 13. Accuracy Graph
    # ======================================

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        h["epoch"],
        h["train_accuracy"] * 100,
        label="Train"
    )

    ax.plot(
        h["epoch"],
        h["val_accuracy"] * 100,
        label="Validation"
    )

    ax.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        label=f"Best epoch: {best_epoch}"
    )

    ax.set(
        xlabel="Epoch",
        ylabel="Accuracy (%)",
        ylim=(0, 105),
        title=(
            f"Body Features MLP | "
            f"Best validation: {acc:.2%}"
        )
    )

    ax.legend()

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        RESULTS / "accuracy.png",
        dpi=180
    )

    plt.close(fig)


    # ======================================
    # 14. Confusion Matrices
    # ======================================

    cm = save_confusion(
        true,
        pred,
        names,
        RESULTS / "confusion_matrix.png",
        f"Validation sequences (n={len(true)}) "
        f"| Accuracy: {acc:.2%}"
    )

    save_confusion(
        vt,
        vp,
        names,
        RESULTS / "confusion_matrix_video.png",
        f"Validation videos (n={len(vt)}) "
        f"| Accuracy: {vacc:.2%}"
    )


    # ======================================
    # 15. Final Summary
    # ======================================

    print(
        "\n===== BEST MODEL: VALIDATION RESULTS ====="
    )

    print(metrics)

    print(
        video_df.to_string(index=False)
    )

    print("Confusion matrix:\n", cm)

    print("Saved model:", model_path)

    print("Saved results:", RESULTS)

    print("Training complete.")


if __name__ == "__main__":

    main()