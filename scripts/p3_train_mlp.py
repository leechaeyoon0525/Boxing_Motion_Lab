
import argparse
import json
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
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, f1_score
)


# ==========================================
# 1. Project Settings
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SEED = 42
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


# ==========================================
# 2. Baseline MLP Model
# ==========================================

class ActionMLP(nn.Module):

    def __init__(self, input_size=30 * 99, num_classes=3):

        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        return self.network(x)


# ==========================================
# 3. Load Dataset
# ==========================================

def load_split(data_dir, split, num_classes):

    X = np.load(
        data_dir / f"X_{split}.npy",
        allow_pickle=False
    )

    y = np.load(
        data_dir / f"y_{split}.npy",
        allow_pickle=False
    )

    if X.ndim != 3 or X.shape[1:] != (30, 99):

        raise ValueError(
            f"Invalid X_{split} shape: {X.shape}"
        )

    if y.shape != (len(X),) or len(X) == 0:

        raise ValueError(
            f"Invalid y_{split} shape: {y.shape}"
        )

    if not np.isfinite(X).all() or not np.isfinite(y).all():

        raise ValueError(
            f"NaN or Inf in {split}"
        )

    if set(y.tolist()) != set(range(num_classes)):

        raise ValueError(
            f"Missing or invalid labels in {split}"
        )

    return (
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long)
    )


# ==========================================
# 4. Training and Validation
# ==========================================

def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    correct = 0

    with torch.set_grad_enabled(training):

        for X, y in loader:

            X, y = X.to(device), y.to(device)

            if training:

                optimizer.zero_grad()

            logits = model(X)

            loss = criterion(logits, y)

            if training:

                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(y)

            correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

    n = len(loader.dataset)

    return total_loss / n, correct / n


# ==========================================
# 5. Save Confusion Matrix
# ==========================================

def save_confusion(
    y_true,
    y_pred,
    names,
    path,
    title
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(names)))
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=names
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(title)

    fig.tight_layout()

    fig.savefig(path, dpi=180)

    plt.close(fig)

    return cm


# ==========================================
# 6. Main
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["fps30", "height_corrected"],
        default="fps30"
    )

    args = parser.parse_args()

    if args.mode == "fps30":

        data_dir = ROOT / "data" / "dataset"

        model_dir = ROOT / "checkpoints"

        results_dir = ROOT / "results"

    else:

        data_dir = (
            ROOT / "data" / "dataset_height_corrected"
        )

        model_dir = (
            ROOT / "checkpoints" / "height_corrected"
        )

        results_dir = (
            ROOT / "results" / "height_corrected"
        )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    labels = json.loads(
        (data_dir / "labels.json").read_text(
            encoding="utf-8"
        )
    )

    if labels != {
        "attack": 0,
        "defense": 1,
        "footwork": 2
    }:

        raise ValueError(
            f"Unexpected labels: {labels}"
        )

    names = [
        name for name, _ in sorted(
            labels.items(),
            key=lambda x: x[1]
        )
    ]

    ids = list(range(len(names)))

    X_train, y_train = load_split(
        data_dir, "train", len(names)
    )

    X_val, y_val = load_split(
        data_dir, "val", len(names)
    )

    # ======================================
    # 7. Validate Video Split
    # ======================================

    manifest = pd.read_csv(
        data_dir / "sequence_manifest.csv"
    )

    train_rows = manifest[
        manifest["split"] == "train"
    ].sort_values("index")

    val_rows = manifest[
        manifest["split"] == "val"
    ].sort_values("index").copy()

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

            raise ValueError(
                "Manifest and labels do not match."
            )

    if set(train_rows["video"]) & set(val_rows["video"]):

        raise ValueError(
            "Video overlap between train and validation."
        )

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # ======================================
    # 8. Initialize Model
    # ======================================

    model = ActionMLP(
        num_classes=len(names)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    model_path = model_dir / "best_mlp.pth"

    best_acc = -1.0
    best_epoch = 0
    history = []

    print("===== BOXING MLP TRAINING =====")

    print("Mode:", args.mode)
    print("Device:", device)
    print("Labels:", labels)

    print("Train:", tuple(X_train.shape))
    print("Validation:", tuple(X_val.shape))

    # ======================================
    # 9. Train Model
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
        results_dir / "training_history.csv",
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
            model(X_val.to(device)),
            dim=1
        ).cpu().numpy()

    true = y_val.numpy()

    pred = probs.argmax(axis=1)

    acc = accuracy_score(true, pred)

    macro_f1 = f1_score(
        true,
        pred,
        labels=ids,
        average="macro",
        zero_division=0
    )

    # ======================================
    # 11. Save Sequence Predictions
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
        results_dir / "validation_predictions.csv",
        index=False
    )

    # ======================================
    # 12. Video-level Evaluation
    # ======================================

    video_results = []

    for video, rows in val_rows.groupby(
        "video",
        sort=False
    ):

        if rows["label"].nunique() != 1:

            raise ValueError(
                f"Conflicting labels: {video}"
            )

        avg_probs = probs[
            rows["index"].to_numpy(dtype=int)
        ].mean(axis=0)

        actual = int(rows["label"].iloc[0])

        predicted = int(avg_probs.argmax())

        video_results.append({
            "video": video,
            "windows": len(rows),
            "true_label": actual,
            "predicted_label": predicted,
            "true_class": names[actual],
            "predicted_class": names[predicted],
            "confidence": float(avg_probs.max()),
            "correct": actual == predicted
        })

    video_df = pd.DataFrame(video_results)

    video_df.to_csv(
        results_dir / "video_predictions.csv",
        index=False
    )

    video_true = video_df["true_label"].to_numpy()

    video_pred = video_df["predicted_label"].to_numpy()

    video_acc = accuracy_score(
        video_true,
        video_pred
    )

    # ======================================
    # 13. Classification Report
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

    print("\n===== BEST MODEL: VALIDATION RESULTS =====")

    print("Best epoch:", best_epoch)

    print(
        f"Sequence accuracy: {acc:.2%} "
        f"({sum(true == pred)}/{len(true)})"
    )

    print(
        f"Sequence macro F1: {macro_f1:.4f}"
    )

    print(report)

    print(
        f"Video accuracy: {video_acc:.2%} "
        f"({sum(video_true == video_pred)}/{len(video_true)})"
    )

    print(video_df.to_string(index=False))

    metrics = (
        f"Mode: {args.mode}\n"
        f"Best epoch: {best_epoch}\n"
        f"Validation sequence accuracy: {acc:.4f}\n"
        f"Validation sequence macro F1: {macro_f1:.4f}\n\n"
        f"Sequence classification report:\n{report}\n"
        f"Validation video accuracy: {video_acc:.4f}\n\n"
        f"Video classification report:\n{video_report}\n"
        "These are validation results, "
        "not independent test results.\n"
    )

    (
        results_dir / "validation_metrics.txt"
    ).write_text(
        metrics,
        encoding="utf-8"
    )

    # ======================================
    # 14. Save Accuracy Graph
    # ======================================

    fig, ax = plt.subplots(figsize=(8, 5))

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
        title=f"MLP Accuracy | Best validation: {acc:.2%}"
    )

    ax.legend()

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        results_dir / "accuracy.png",
        dpi=180
    )

    plt.close(fig)

    # ======================================
    # 15. Save Confusion Matrices
    # ======================================

    cm = save_confusion(
        true,
        pred,
        names,
        results_dir / "confusion_matrix.png",
        f"Validation sequences (n={len(true)}) | Accuracy: {acc:.2%}"
    )

    save_confusion(
        video_true,
        video_pred,
        names,
        results_dir / "confusion_matrix_video.png",
        f"Validation videos (n={len(video_true)}) | Accuracy: {video_acc:.2%}"
    )

    print("\nConfusion matrix (validation sequences):")

    print(cm)

    print("Saved model:", model_path)

    print("Saved results:", results_dir)

    print("Training complete.")


if __name__ == "__main__":
    main()