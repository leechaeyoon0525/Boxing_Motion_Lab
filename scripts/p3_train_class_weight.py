
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

from p3_train_mlp import (
    ActionMLP,
    run_epoch,
    save_confusion,
    SEED,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE
)

from p3_train_body_features import (
    make_features,
    FEATURE_NAMES
)

import matplotlib.pyplot as plt


# ==========================================
# 1. Project Settings
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "data" / "dataset"
OUT = ROOT / "results" / "class_weight"
MODELS = ROOT / "checkpoints" / "class_weight"

CV = ROOT / "results" / "cross_validation"

DEVICE = torch.device("cpu")

NAMES = ["attack", "defense", "footwork"]
IDS = list(range(3))


# ==========================================
# 2. Load Original Dataset
# ==========================================

def load_data():

    labels = json.loads(
        (BASE / "labels.json").read_text()
    )

    if labels != dict(zip(NAMES, IDS)):
        raise ValueError("Unexpected labels")

    info = json.loads(
        (BASE / "dataset_info.json").read_text()
    )

    if info["mode"] != "fps30" or info["fps"] != 30:
        raise ValueError("Expected fps30 data")

    manifest = pd.read_csv(
        BASE / "sequence_manifest.csv"
    )

    xs, ys, rs = [], [], []

    for split in ("train", "val"):

        x = np.load(
            BASE / f"X_{split}.npy",
            allow_pickle=False
        )

        y = np.load(
            BASE / f"y_{split}.npy",
            allow_pickle=False
        )

        r = manifest[
            manifest["split"] == split
        ].sort_values("index")

        if (
            x.shape != (len(y), 30, 99)
            or not np.isfinite(x).all()
            or not np.array_equal(
                r["index"], np.arange(len(y))
            )
            or not np.array_equal(r["label"], y)
        ):

            raise ValueError(
                "Dataset / manifest mismatch"
            )

        xs.append(x)
        ys.append(y)
        rs.append(r)

    if set(rs[0]["video"]) & set(rs[1]["video"]):
        raise ValueError("Video leakage")

    rows = pd.concat(rs, ignore_index=True)

    if rows.groupby("video")["label"].nunique().max() != 1:
        raise ValueError("Conflicting video labels")

    if (
        len(rows["video"].unique()) != 18
        or len(rows) != 123
    ):

        raise ValueError(
            "Experiment E requires the original 18 videos"
        )

    return (
        make_features(np.concatenate(xs)),
        np.concatenate(ys),
        rows
    )


# ==========================================
# 3. Train Weighted MLP
# ==========================================

def train_model(F, y, train, val, save_best=False):

    A = F[train].copy()
    B = F[val].copy()

    # Fit feature scaler on training data only

    mean = A.mean(axis=0)
    std = A.std(axis=0)

    std = np.where(
        std > 1e-6, std, 1.0
    ).astype(np.float32)

    A = (A - mean) / std
    B = (B - mean) / std

    # Calculate class weights

    counts = np.bincount(
        y[train], minlength=3
    )

    if np.any(counts == 0):
        raise ValueError("Missing training class")

    weights = len(A) / (3 * counts)

    print(
        "Train counts:", counts.tolist(),
        "Weights:", weights.round(4).tolist()
    )

    torch.manual_seed(SEED)

    loader = DataLoader(
        TensorDataset(
            torch.tensor(A),
            torch.tensor(
                y[train],
                dtype=torch.long
            )
        ),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(B),
            torch.tensor(
                y[val],
                dtype=torch.long
            )
        ),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = ActionMLP(
        input_size=45,
        num_classes=3
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            weights,
            dtype=torch.float32
        )
    )

    eval_criterion = nn.CrossEntropyLoss()

    history = []
    best = -1.0
    epoch_best = 0

    for epoch in range(1, EPOCHS + 1):

        tl, ta = run_epoch(
            model,
            loader,
            criterion,
            DEVICE,
            optimizer
        )

        if save_best:

            vl, va = run_epoch(
                model,
                val_loader,
                eval_criterion,
                DEVICE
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
                f"Train Acc: {ta:.3f} | "
                f"Val Acc: {va:.3f}"
            )

            if va > best:

                best = va
                epoch_best = epoch

                torch.save(
                    model.state_dict(),
                    MODELS / "best_mlp.pth"
                )

    if save_best:

        model.load_state_dict(
            torch.load(
                MODELS / "best_mlp.pth",
                map_location=DEVICE,
                weights_only=True
            )
        )

        feature_names = [
            f"{s}_{n}"
            for s in ("mean", "std", "p90")
            for n in FEATURE_NAMES
        ]

        np.savez(
            MODELS / "feature_scaler.npz",
            mean=mean,
            std=std,
            feature_names=feature_names
        )

        (
            MODELS / "class_weights.json"
        ).write_text(
            json.dumps(
                dict(zip(NAMES, weights.tolist())),
                indent=2
            )
        )

    model.eval()

    with torch.no_grad():

        probs = model(
            torch.tensor(B)
        ).softmax(1).numpy()

    return (
        probs,
        pd.DataFrame(history),
        epoch_best,
        weights
    )


# ==========================================
# 4. Sequence and Video Predictions
# ==========================================

def predictions(rows, probs):

    seq = rows.copy().reset_index(drop=True)

    seq["predicted_label"] = probs.argmax(1)

    seq["predicted_class"] = [
        NAMES[i] for i in seq["predicted_label"]
    ]

    seq["correct"] = (
        seq["label"] == seq["predicted_label"]
    )

    seq["confidence"] = probs.max(1)

    for i, name in enumerate(NAMES):
        seq[f"prob_{name}"] = probs[:, i]

    videos = []

    for video, r in seq.groupby(
        "video",
        sort=False
    ):

        a = int(r["label"].iloc[0])

        avg = probs[r.index].mean(0)

        b = int(avg.argmax())

        videos.append(dict(
            video=video,
            windows=len(r),
            true_label=a,
            predicted_label=b,
            true_class=NAMES[a],
            predicted_class=NAMES[b],
            confidence=float(avg.max()),
            correct=a == b
        ))

    return seq, pd.DataFrame(videos)


# ==========================================
# 5. Save Evaluation Results
# ==========================================

def save_results(seq, vid, folder, prefix):

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    seq.to_csv(
        folder / "sequence_predictions.csv",
        index=False
    )

    vid.to_csv(
        folder / "video_predictions.csv",
        index=False
    )

    metrics = {}
    reports = []

    for name, true, pred in [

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

        a = accuracy_score(true, pred)

        f = f1_score(
            true,
            pred,
            labels=IDS,
            average="macro",
            zero_division=0
        )

        metrics[f"{name}_accuracy"] = a

        metrics[f"{name}_macro_f1"] = f

        reports.append(
            f"{name}: accuracy={a:.2%}, "
            f"macro F1={f:.4f}\n"
            + classification_report(
                true,
                pred,
                labels=IDS,
                target_names=NAMES,
                digits=4,
                zero_division=0
            )
        )

        filename = (
            "confusion_matrix.png"
            if name == "sequence"
            else "confusion_matrix_video.png"
        )

        save_confusion(
            true,
            pred,
            NAMES,
            folder / filename,
            f"{prefix} {name} "
            f"(n={len(true)}) | {a:.2%}"
        )

    report = (
        "\n".join(reports)
        + "\nDevelopment evaluation only; "
        "not independent test results.\n"
    )

    (folder / "metrics.txt").write_text(
        report,
        encoding="utf-8"
    )

    print(report)

    return metrics


# ==========================================
# 6. Main
# ==========================================

def main():

    torch.set_num_threads(1)

    np.random.seed(SEED)

    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    F, y, rows = load_data()

    groups = rows["video"].to_numpy()

    # Reuse the original six CV folds

    folds = pd.read_csv(
        CV / "fold_metrics.csv"
    )

    folds = folds[
        folds["mode"] == "body_features"
    ].sort_values("fold")

    held_sets = [
        [v.strip() for v in s.split(";")]
        for s in folds["held_out"]
    ]

    flat = [
        v
        for held in held_sets
        for v in held
    ]

    if (
        len(held_sets) != 6
        or len(flat) != 18
        or len(set(flat)) != 18
        or set(flat) != set(groups)
    ):

        raise ValueError(
            "CV folds do not match original videos"
        )

    for held in held_sets:

        if (
            len(held) != 3
            or set(y[np.isin(groups, held)]) != set(IDS)
        ):

            raise ValueError(
                "Each fold must hold out "
                "one video per class"
            )


    # ======================================
    # 7. Original Train / Validation Split
    # ======================================

    print("===== EXPERIMENT E: CLASS WEIGHT =====")

    train = (
        rows["split"].to_numpy() == "train"
    )

    val = ~train

    probs, h, best, _ = train_model(
        F, y, train, val,
        save_best=True
    )

    s, v = predictions(
        rows.loc[val], probs
    )

    save_results(
        s, v, OUT, "Validation"
    )

    h.to_csv(
        OUT / "training_history.csv",
        index=False
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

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
        best,
        linestyle="--",
        color="gray",
        label=f"Best epoch: {best}"
    )

    ax.set(
        xlabel="Epoch",
        ylabel="Accuracy (%)",
        ylim=(0, 105),
        title="Class Weight MLP"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT / "accuracy.png",
        dpi=180
    )

    plt.close(fig)

    print("Best epoch:", best)

    print(v.to_string(index=False))


    # ======================================
    # 8. Six-Fold Video Cross Validation
    # ======================================

    print("\n===== 6-FOLD VIDEO CV =====")

    seqs, vids, records = [], [], []

    for fold, held in enumerate(held_sets, 1):

        val = np.isin(groups, held)

        probs, _, _, weights = train_model(
            F, y, ~val, val
        )

        s, v = predictions(
            rows.loc[val],
            probs
        )

        s["fold"] = fold
        v["fold"] = fold

        seqs.append(s)
        vids.append(v)

        sa = s["correct"].mean()
        va = v["correct"].mean()

        records.append(dict(
            fold=fold,
            held_out="; ".join(held),
            sequence_accuracy=sa,
            video_accuracy=va,
            **dict(zip(
                [f"weight_{n}" for n in NAMES],
                weights
            ))
        ))

        print(
            f"Fold {fold}/6 | "
            f"Sequence: {sa:.2%} | "
            f"Video: {va:.2%}"
        )


    # ======================================
    # 9. Compare D and E
    # ======================================

    folder = OUT / "cross_validation"

    m = save_results(
        pd.concat(seqs),
        pd.concat(vids),
        folder,
        "6-fold CV"
    )

    pd.DataFrame(records).to_csv(
        folder / "fold_metrics.csv",
        index=False
    )

    old = pd.read_csv(
        CV / "summary.csv"
    )

    old = old[
        old["mode"] == "body_features"
    ]

    comparison = pd.concat(
        [
            old,
            pd.DataFrame([
                dict(mode="class_weight", **m)
            ])
        ],
        ignore_index=True
    )

    comparison.to_csv(
        folder / "summary.csv",
        index=False
    )

    print(
        comparison[[
            "mode",
            "sequence_accuracy",
            "video_accuracy",
            "video_macro_f1"
        ]].to_string(index=False)
    )

    print(
        "Finished. A-D checkpoints "
        "and datasets were not changed."
    )


if __name__ == "__main__":
    main()