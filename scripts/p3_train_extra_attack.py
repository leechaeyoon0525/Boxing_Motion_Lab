
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from p3_train_mlp import (
    ActionMLP,
    run_epoch,
    SEED,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE
)

from p3_train_body_features import (
    make_features,
    FEATURE_NAMES
)

from p3_train_class_weight import (
    load_data,
    predictions,
    save_results
)

import matplotlib.pyplot as plt


# ==========================================
# 1. Project Settings
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "data" / "dataset"

EXTRA = (
    ROOT / "data" / "extra_processed"
    / "fps30" / "attack"
)

DATA = ROOT / "data" / "dataset_extra_attack"

MODELS = ROOT / "checkpoints" / "extra_attack"

OUT = ROOT / "results" / "extra_attack"

CV = ROOT / "results" / "cross_validation"

DEVICE = torch.device("cpu")

NAMES = ["attack", "defense", "footwork"]

EXTRA_NAMES = [
    f"Attack_Extra_{i:02d}"
    for i in range(1, 5)
]


# ==========================================
# 2. Build Expanded Dataset
# ==========================================

def build_data():

    F, y, rows = load_data()

    original_groups = set(rows["video"])

    extra_x = []
    extra_rows = []

    train_count = int(
        (rows["split"] == "train").sum()
    )

    for name, expected in zip(
        EXTRA_NAMES,
        [168, 84, 110, 52]
    ):

        motion = np.load(
            EXTRA / f"{name}.npy",
            allow_pickle=False
        )

        if (
            motion.shape != (expected, 33, 3)
            or not np.isfinite(motion).all()
        ):

            raise ValueError(
                f"Unexpected motion data: "
                f"{name}, {motion.shape}"
            )

        video = f"attack/{name}"

        if video in original_groups:

            raise ValueError(
                f"Duplicate video: {video}"
            )

        count = 0

        for start in range(
            0,
            len(motion) - 30 + 1,
            15
        ):

            extra_rows.append(dict(
                split="train",
                index=train_count + len(extra_x),
                **{"class": "attack"},
                label=0,
                video=video,
                start_frame=start,
                end_frame_exclusive=start + 30
            ))

            extra_x.append(
                motion[start:start + 30].reshape(
                    30, 99
                )
            )

            count += 1

        print(f"{name}: {count} sequences")

    if len(extra_x) != 22:

        raise ValueError(
            "Expected 22 new sequences"
        )

    F = np.concatenate([
        F,
        make_features(
            np.asarray(
                extra_x,
                dtype=np.float32
            )
        )
    ])

    y = np.concatenate([
        y,
        np.zeros(
            len(extra_x),
            dtype=np.int64
        )
    ])

    rows = pd.concat(
        [rows, pd.DataFrame(extra_rows)],
        ignore_index=True
    )

    if (
        F.shape != (145, 45)
        or not np.isfinite(F).all()
    ):

        raise ValueError(
            "Invalid expanded features"
        )

    return F, y, rows, original_groups


# ==========================================
# 3. Train Body Features MLP
# ==========================================

def train_model(
    F, y, train, val,
    save_best=False
):

    A = F[train].copy()

    B = F[val].copy()

    # Standardization using training data only

    mean = A.mean(axis=0)

    std = A.std(axis=0)

    std = np.where(
        std > 1e-6,
        std,
        1.0
    ).astype(np.float32)

    A = (A - mean) / std

    B = (B - mean) / std

    counts = np.bincount(
        y[train],
        minlength=3
    )

    print(
        "Train counts:",
        dict(zip(NAMES, counts.tolist()))
    )

    torch.manual_seed(SEED)

    train_loader = DataLoader(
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

    # No class weighting

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []

    best = -1.0

    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):

        tl, ta = run_epoch(
            model,
            train_loader,
            criterion,
            DEVICE,
            optimizer
        )

        if save_best:

            vl, va = run_epoch(
                model,
                val_loader,
                criterion,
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
                f"Train Loss: {tl:.4f} | "
                f"Train Acc: {ta:.3f} | "
                f"Val Loss: {vl:.4f} | "
                f"Val Acc: {va:.3f}"
            )

            if va > best:

                best = va

                best_epoch = epoch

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

        for split, X, mask in [
            ("train", A, train),
            ("val", B, val)
        ]:

            np.save(
                DATA / f"X_{split}.npy",
                X
            )

            np.save(
                DATA / f"y_{split}.npy",
                y[mask]
            )

    model.eval()

    with torch.no_grad():

        probs = model(
            torch.tensor(B)
        ).softmax(1).numpy()

    return (
        probs,
        pd.DataFrame(history),
        best_epoch
    )


# ==========================================
# 4. Main
# ==========================================

def main():

    torch.set_num_threads(1)

    np.random.seed(SEED)

    for folder in (DATA, MODELS, OUT):

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

    print(
        "===== EXPERIMENT F: "
        "EXTRA ATTACK DATA ====="
    )

    F, y, rows, original_groups = build_data()

    groups = rows["video"].to_numpy()

    train = (
        rows["split"].to_numpy() == "train"
    )

    val = ~train

    if train.sum() != 128 or val.sum() != 17:

        raise ValueError(
            "Unexpected train/validation split"
        )

    if set(groups[train]) & set(groups[val]):

        raise ValueError("Video overlap")


    # ======================================
    # 5. Reuse Original CV Folds
    # ======================================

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
        or set(flat) != original_groups
    ):

        raise ValueError(
            "Original CV split mismatch"
        )

    for held in held_sets:

        if (
            len(held) != 3
            or set(
                y[np.isin(groups, held)]
            ) != {0, 1, 2}
        ):

            raise ValueError(
                "Invalid held-out fold"
            )


    # ======================================
    # 6. Original Train / Validation Split
    # ======================================

    probs, h, best = train_model(
        F, y, train, val,
        save_best=True
    )

    s, v = predictions(
        rows.loc[val],
        probs
    )

    save_results(
        s, v,
        OUT,
        "Validation"
    )

    print("Best epoch:", best)

    print(v.to_string(index=False))

    h.to_csv(
        OUT / "training_history.csv",
        index=False
    )


    # ======================================
    # 7. Save Expanded Dataset Information
    # ======================================

    shutil.copy2(
        BASE / "labels.json",
        DATA / "labels.json"
    )

    pd.concat(
        [rows.loc[train], rows.loc[val]],
        ignore_index=True
    ).to_csv(
        DATA / "sequence_manifest.csv",
        index=False
    )

    info = json.loads(
        (BASE / "dataset_info.json").read_text(
            encoding="utf-8"
        )
    )

    info.update(
        mode="extra_attack",
        source_mode="fps30",
        input_size=45,
        features=[
            f"{s}_{n}"
            for s in ("mean", "std", "p90")
            for n in FEATURE_NAMES
        ],
        scaler="train_only",
        speed_lag_frames=3,
        class_weight=False,
        extra_training_videos=EXTRA_NAMES
    )

    info["video_splits"]["attack"]["train"].extend(
        f"{n}.npy" for n in EXTRA_NAMES
    )

    (DATA / "dataset_info.json").write_text(
        json.dumps(info, indent=2),
        encoding="utf-8"
    )

    (OUT / "best_epoch.txt").write_text(
        str(best),
        encoding="utf-8"
    )


    # ======================================
    # 8. Accuracy Graph
    # ======================================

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
        title="Extra Attack MLP"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT / "accuracy.png",
        dpi=180
    )

    plt.close(fig)


    # ======================================
    # 9. Six-Fold Video Cross Validation
    # ======================================

    print("\n===== 6-FOLD VIDEO CV =====")

    seqs = []
    vids = []
    records = []

    for fold, held in enumerate(
        held_sets, 1
    ):

        val = np.isin(
            groups,
            held
        )

        # Extra Attack videos remain in training

        probs, _, _ = train_model(
            F, y,
            ~val,
            val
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
            video_accuracy=va
        ))

        print(
            f"Fold {fold}/6 | "
            f"Sequence: {sa:.2%} | "
            f"Video: {va:.2%}"
        )


    # ======================================
    # 10. Save Cross Validation Results
    # ======================================

    folder = OUT / "cross_validation"

    seq_df = pd.concat(seqs)

    vid_df = pd.concat(vids)

    if (
        len(seq_df) != 123
        or len(vid_df) != 18
        or set(vid_df["video"]) != original_groups
    ):

        raise ValueError(
            "CV evaluation size mismatch"
        )

    m = save_results(
        seq_df,
        vid_df,
        folder,
        "6-fold CV"
    )

    pd.DataFrame(records).to_csv(
        folder / "fold_metrics.csv",
        index=False
    )


    # ======================================
    # 11. Compare Experiment D and F
    # ======================================

    old = pd.read_csv(
        CV / "summary.csv"
    )

    comparison = pd.concat([
        old[old["mode"] == "body_features"],
        pd.DataFrame([
            dict(
                mode="extra_attack",
                **m
            )
        ])
    ], ignore_index=True)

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

    print("Saved results:", OUT)

    print(
        "Original A-E datasets and "
        "checkpoints were not modified."
    )


if __name__ == "__main__":
    main()