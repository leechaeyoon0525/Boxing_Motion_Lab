
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

from p3_train_mlp import (
    ActionMLP, run_epoch, save_confusion,
    SEED, BATCH_SIZE, EPOCHS, LEARNING_RATE
)

from p3_train_body_features import make_features


ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "data" / "dataset"
OUT = ROOT / "results" / "cross_validation"


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)

    device = torch.device("cpu")

    labels = json.loads(
        (BASE / "labels.json").read_text()
    )

    names = sorted(labels, key=labels.get)

    ids = list(range(len(names)))

    manifest = pd.read_csv(
        BASE / "sequence_manifest.csv"
    )

    X_parts, y_parts, row_parts = [], [], []

    for split in ("train", "val"):

        x = np.load(
            BASE / f"X_{split}.npy",
            allow_pickle=False
        )

        y = np.load(
            BASE / f"y_{split}.npy",
            allow_pickle=False
        )

        rows = manifest[
            manifest["split"] == split
        ].sort_values("index")

        assert np.array_equal(
            rows["index"],
            np.arange(len(y))
        )

        assert np.array_equal(
            rows["label"], y
        )

        assert x.shape == (len(y), 30, 99)

        assert np.isfinite(x).all()

        X_parts.append(x)
        y_parts.append(y)
        row_parts.append(rows)

    X = np.concatenate(X_parts)

    y = np.concatenate(y_parts)

    rows = pd.concat(
        row_parts,
        ignore_index=True
    )

    groups = rows["video"].to_numpy()

    assert not (
        set(row_parts[0]["video"])
        & set(row_parts[1]["video"])
    )

    assert rows.groupby(
        "video"
    )["label"].nunique().eq(1).all()

    rng = np.random.default_rng(SEED)

    by_class = []

    for label in ids:

        videos = sorted(
            set(groups[y == label])
        )

        if len(videos) != 6:

            raise ValueError(
                "Expected 6 videos per class"
            )

        rng.shuffle(videos)

        by_class.append(videos)

    folds = list(zip(*by_class))

    features = make_features(X)

    fold_records = []
    seq_records = []
    video_records = []

    for mode, F in [
        ("baseline", X),
        ("body_features", features)
    ]:

        for fold, held in enumerate(folds, 1):

            val = np.isin(groups, held)

            train = ~val

            A = F[train].copy()
            B = F[val].copy()

            if mode == "body_features":

                mean = A.mean(axis=0)

                std = A.std(axis=0)

                std = np.where(
                    std > 1e-6,
                    std,
                    1.0
                ).astype(np.float32)

                A = (A - mean) / std
                B = (B - mean) / std

            torch.manual_seed(SEED)

            loader = DataLoader(

                TensorDataset(
                    torch.tensor(
                        A, dtype=torch.float32
                    ),
                    torch.tensor(
                        y[train], dtype=torch.long
                    )
                ),

                batch_size=BATCH_SIZE,
                shuffle=True
            )

            model = ActionMLP(
                input_size=int(
                    np.prod(A.shape[1:])
                ),
                num_classes=len(names)
            ).to(device)

            criterion = nn.CrossEntropyLoss()

            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=LEARNING_RATE
            )

            # Fixed training length.
            # No checkpoint selection using held-out data.

            for _ in range(EPOCHS):

                run_epoch(
                    model,
                    loader,
                    criterion,
                    device,
                    optimizer
                )

            model.eval()

            with torch.no_grad():

                probs = model(
                    torch.tensor(
                        B,
                        dtype=torch.float32
                    )
                ).softmax(1).numpy()

            pred = probs.argmax(axis=1)

            truth = y[val]

            seq = rows.loc[val].copy()

            seq["mode"] = mode
            seq["fold"] = fold

            seq["predicted_label"] = pred

            seq["correct"] = pred == truth

            seq_records.append(seq)

            vt, vp = [], []

            for video in held:

                ix = groups[val] == video

                a = int(truth[ix][0])

                b = int(
                    probs[ix].mean(axis=0).argmax()
                )

                vt.append(a)
                vp.append(b)

                video_records.append(dict(
                    mode=mode,
                    fold=fold,
                    video=video,
                    true_label=a,
                    predicted_label=b,
                    correct=a == b
                ))

            sa = accuracy_score(truth, pred)

            va = accuracy_score(vt, vp)

            fold_records.append(dict(
                mode=mode,
                fold=fold,
                held_out="; ".join(held),
                sequence_accuracy=sa,
                video_accuracy=va
            ))

            print(
                f"{mode} | Fold {fold}/6 | "
                f"Sequence: {sa:.2%} | "
                f"Video: {va:.2%}"
            )

    seq_df = pd.concat(
        seq_records,
        ignore_index=True
    )

    video_df = pd.DataFrame(video_records)

    pd.DataFrame(fold_records).to_csv(
        OUT / "fold_metrics.csv",
        index=False
    )

    seq_df.to_csv(
        OUT / "sequence_predictions.csv",
        index=False
    )

    video_df.to_csv(
        OUT / "video_predictions.csv",
        index=False
    )

    summary = []

    for mode in ("baseline", "body_features"):

        s = seq_df[
            seq_df["mode"] == mode
        ]

        v = video_df[
            video_df["mode"] == mode
        ]

        a = accuracy_score(
            s["label"],
            s["predicted_label"]
        )

        b = accuracy_score(
            v["true_label"],
            v["predicted_label"]
        )

        f = f1_score(
            v["true_label"],
            v["predicted_label"],
            labels=ids,
            average="macro",
            zero_division=0
        )

        summary.append(dict(
            mode=mode,
            sequence_accuracy=a,
            video_accuracy=b,
            video_macro_f1=f
        ))

        save_confusion(
            v["true_label"],
            v["predicted_label"],
            names,
            OUT / f"{mode}_confusion_matrix.png",
            f"{mode} | 6-fold video CV | {b:.2%}"
        )

    table = pd.DataFrame(summary)

    table.to_csv(
        OUT / "summary.csv",
        index=False
    )

    print(
        "\n===== CROSS-VALIDATION COMPLETE ====="
    )

    print(table.to_string(index=False))

    print("Results:", OUT)

    print(
        "Original datasets and model checkpoints "
        "were not modified."
    )


if __name__ == "__main__":
    main()