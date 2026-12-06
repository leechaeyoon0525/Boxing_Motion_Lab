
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

BASE_DIR = ROOT / "data" / "dataset"

DATA_DIR = ROOT / "data" / "dataset_motion_delta"

MODEL_DIR = ROOT / "checkpoints" / "motion_delta"

RESULTS_DIR = ROOT / "results" / "motion_delta"

FPS = 30.0


# ==========================================
# 2. Motion Delta Features
# ==========================================

def make_features(X):

    X = np.asarray(
        X,
        dtype=np.float32
    )

    if X.ndim != 3 or X.shape[1:] != (30, 99):

        raise ValueError(
            f"Invalid input: {X.shape}"
        )

    delta = np.zeros_like(X)

    delta[:, 1:, :] = (
        X[:, 1:, :]
        - X[:, :-1, :]
    ) * FPS

    features = np.concatenate(
        [X, delta],
        axis=2
    )

    if not np.isfinite(features).all():

        raise ValueError(
            "Invalid motion features"
        )

    return features


# ==========================================
# 3. Main
# ==========================================

def main():

    for folder in (
        DATA_DIR,
        MODEL_DIR,
        RESULTS_DIR
    ):

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

    torch.manual_seed(SEED)

    np.random.seed(SEED)

    torch.set_num_threads(1)

    device = torch.device("cpu")

    labels = json.loads(
        (BASE_DIR / "labels.json").read_text(
            encoding="utf-8"
        )
    )

    info = json.loads(
        (BASE_DIR / "dataset_info.json").read_text(
            encoding="utf-8"
        )
    )

    if labels != {
        "attack": 0,
        "defense": 1,
        "footwork": 2
    }:

        raise ValueError(
            "Unexpected class labels"
        )

    if (
        info["mode"] != "fps30"
        or info["fps"] != FPS
    ):

        raise ValueError(
            "Expected fps30 baseline dataset"
        )

    names = sorted(
        labels,
        key=labels.get
    )

    ids = list(range(len(names)))


    # ======================================
    # 4. Validate Original Video Split
    # ======================================

    manifest = pd.read_csv(
        BASE_DIR / "sequence_manifest.csv"
    )

    train_rows = manifest[
        manifest["split"] == "train"
    ].sort_values("index")

    val_rows = manifest[
        manifest["split"] == "val"
    ].sort_values("index").copy()

    if set(train_rows["video"]) & set(val_rows["video"]):

        raise ValueError(
            "Video overlap"
        )


    # ======================================
    # 5. Create Motion Delta Dataset
    # ======================================

    tensors = {}

    print("===== MOTION DELTA DATASET =====")

    for split, rows in [
        ("train", train_rows),
        ("val", val_rows)
    ]:

        X, y = load_split(
            BASE_DIR,
            split,
            len(names)
        )

        if not np.array_equal(
            rows["index"].to_numpy(),
            np.arange(len(y))
        ):

            raise ValueError(
                "Manifest index mismatch"
            )

        if not np.array_equal(
            rows["label"].to_numpy(),
            y.numpy()
        ):

            raise ValueError(
                "Manifest label mismatch"
            )

        features = make_features(
            X.numpy()
        )

        np.save(
            DATA_DIR / f"X_{split}.npy",
            features
        )

        np.save(
            DATA_DIR / f"y_{split}.npy",
            y.numpy()
        )

        tensors[split] = TensorDataset(
            torch.from_numpy(features),
            y
        )

        print(
            f"X_{split}: {features.shape}, "
            f"y_{split}: {tuple(y.shape)}"
        )

    for name in (
        "labels.json",
        "sequence_manifest.csv"
    ):

        shutil.copy2(
            BASE_DIR / name,
            DATA_DIR / name
        )

    info.update(
        mode="motion_delta",
        source_mode="fps30",
        features="xyz_and_velocity",
        velocity_scale=FPS,
        first_delta="zero_per_window",
        features_per_frame=198
    )

    (DATA_DIR / "dataset_info.json").write_text(
        json.dumps(info, indent=2),
        encoding="utf-8"
    )


    # ======================================
    # 6. Initialize MLP Model
    # ======================================

    train_loader = DataLoader(
        tensors["train"],
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        tensors["val"],
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = ActionMLP(
        input_size=30 * 198,
        num_classes=len(names)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    model_path = MODEL_DIR / "best_mlp.pth"

    best_acc = -1.0

    best_epoch = 0

    history = []

    print("\n===== MOTION DELTA MLP TRAINING =====")

    print("Device:", device)

    print("Input:", (30, 198))


    # ======================================
    # 7. Model Training
    # ======================================

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_acc:

            best_acc = val_acc

            best_epoch = epoch

            torch.save(
                model.state_dict(),
                model_path
            )

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        RESULTS_DIR / "training_history.csv",
        index=False
    )


    # ======================================
    # 8. Evaluate Best Model
    # ======================================

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    X_val, y_val = tensors["val"].tensors

    with torch.no_grad():

        probs = torch.softmax(
            model(X_val.to(device)),
            dim=1
        ).cpu().numpy()

    true = y_val.numpy()

    pred = probs.argmax(axis=1)

    acc = accuracy_score(
        true,
        pred
    )

    macro_f1 = f1_score(
        true,
        pred,
        labels=ids,
        average="macro",
        zero_division=0
    )


    # ======================================
    # 9. Sequence-level Predictions
    # ======================================

    val_rows["predicted_label"] = pred

    val_rows["predicted_class"] = [
        names[i] for i in pred
    ]

    val_rows["confidence"] = probs.max(axis=1)

    val_rows["correct"] = true == pred

    for i, name in enumerate(names):

        val_rows[f"prob_{name}"] = probs[:, i]

    val_rows.to_csv(
        RESULTS_DIR / "validation_predictions.csv",
        index=False
    )


    # ======================================
    # 10. Video-level Evaluation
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

        actual = int(
            rows["label"].iloc[0]
        )

        predicted = int(
            avg.argmax()
        )

        videos.append({
            "video": video,
            "windows": len(rows),
            "true_label": actual,
            "predicted_label": predicted,
            "true_class": names[actual],
            "predicted_class": names[predicted],
            "confidence": float(avg.max()),
            "correct": actual == predicted
        })

    video_df = pd.DataFrame(videos)

    video_df.to_csv(
        RESULTS_DIR / "video_predictions.csv",
        index=False
    )

    video_true = video_df[
        "true_label"
    ].to_numpy()

    video_pred = video_df[
        "predicted_label"
    ].to_numpy()

    video_acc = accuracy_score(
        video_true,
        video_pred
    )

    video_f1 = f1_score(
        video_true,
        video_pred,
        labels=ids,
        average="macro",
        zero_division=0
    )


    # ======================================
    # 11. Classification Reports
    # ======================================

    report = classification_report(
        true,
        pred,
        labels=ids,
        target_names=names,
        digits=4,
        zero_division=0
    )

    video_report = classification_report(
        video_true,
        video_pred,
        labels=ids,
        target_names=names,
        digits=4,
        zero_division=0
    )

    metrics = (
        f"Mode: motion_delta\n"
        f"Best epoch: {best_epoch}\n"
        f"Validation sequence accuracy: {acc:.4f}\n"
        f"Validation sequence macro F1: {macro_f1:.4f}\n\n"
        f"{report}\n"
        f"Validation video accuracy: {video_acc:.4f}\n"
        f"Validation video macro F1: {video_f1:.4f}\n\n"
        f"{video_report}\n"
        "Validation results, not independent test results.\n"
    )

    (RESULTS_DIR / "validation_metrics.txt").write_text(
        metrics,
        encoding="utf-8"
    )


    # ======================================
    # 12. Accuracy Graph
    # ======================================

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        history_df["epoch"],
        history_df["train_accuracy"] * 100,
        label="Train"
    )

    ax.plot(
        history_df["epoch"],
        history_df["val_accuracy"] * 100,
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
            "Motion Delta MLP | "
            f"Best validation: {acc:.2%}"
        )
    )

    ax.legend()

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "accuracy.png",
        dpi=180
    )

    plt.close(fig)


    # ======================================
    # 13. Confusion Matrices
    # ======================================

    cm = save_confusion(
        true,
        pred,
        names,
        RESULTS_DIR / "confusion_matrix.png",
        f"Validation sequences (n={len(true)}) "
        f"| Accuracy: {acc:.2%}"
    )

    save_confusion(
        video_true,
        video_pred,
        names,
        RESULTS_DIR / "confusion_matrix_video.png",
        f"Validation videos (n={len(video_true)}) "
        f"| Accuracy: {video_acc:.2%}"
    )


    # ======================================
    # 14. Final Summary
    # ======================================

    print("\n===== BEST MODEL: VALIDATION RESULTS =====")

    print(metrics)

    print(
        video_df.to_string(index=False)
    )

    print("Confusion matrix:\n", cm)

    print("Saved model:", model_path)

    print("Saved results:", RESULTS_DIR)

    print("Training complete.")


if __name__ == "__main__":

    main()