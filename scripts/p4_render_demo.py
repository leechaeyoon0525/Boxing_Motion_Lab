
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

VIDEO_DIR = ROOT / "data" / "test_videos"
RESULTS = ROOT / "results" / "independent_test"
OUT = ROOT / "demo"

WIDTH = 720
HEADER = 200

FONT = cv2.FONT_HERSHEY_SIMPLEX

WHITE = (240, 240, 240)
GREEN = (120, 230, 120)
RED = (120, 120, 255)
GRAY = (180, 180, 180)


def read_results(mode):

    seq = pd.read_csv(
        RESULTS / mode / "sequence_predictions.csv"
    )

    vid = pd.read_csv(
        RESULTS / mode / "video_predictions.csv"
    ).set_index("video")

    return seq, vid


def text(image, value, y, color=WHITE, scale=0.62):

    cv2.putText(
        image,
        value,
        (18, y),
        FONT,
        scale,
        color,
        1,
        cv2.LINE_AA
    )


def prediction_text(row):

    return (
        f"{row['predicted_class'].upper()}  "
        f"{row['confidence']:.1%}"
    )


def draw(frame, name, actual, frame_idx, a, f, av, fv):

    h, w = frame.shape[:2]

    scale = min(WIDTH / w, 960 / h)

    nw = max(2, int(w * scale) // 2 * 2)
    nh = max(2, int(h * scale) // 2 * 2)

    resized = cv2.resize(
        frame,
        (nw, nh),
        interpolation=(
            cv2.INTER_AREA
            if scale < 1
            else cv2.INTER_LINEAR
        )
    )

    canvas = np.full(
        (HEADER + nh, WIDTH, 3),
        20,
        dtype=np.uint8
    )

    x = (WIDTH - nw) // 2

    canvas[HEADER:, x:x + nw] = resized

    text(
        canvas,
        f"{name} | OFFLINE TEST",
        24
    )

    text(
        canvas,
        f"Ground truth: {actual.upper()}",
        48
    )

    text(
        canvas,
        f"Clip A: {prediction_text(av)}  |  "
        f"F: {prediction_text(fv)}",
        74,
        scale=0.54
    )

    cv2.line(
        canvas,
        (18, 86),
        (WIDTH - 18, 86),
        GRAY,
        1
    )

    if f is not None:

        start = int(f["start_frame"])

        end = int(f["end_frame_exclusive"])

        text(
            canvas,
            f"Window: {start / 30:.2f}-"
            f"{end / 30:.2f}s | "
            f"frame {start}-{end - 1}",
            110,
            GRAY,
            0.58
        )

        for tag, row, y in [
            ("A Baseline", a, 140),
            ("F Final", f, 168)
        ]:

            correct = (
                row["predicted_class"] == actual
            )

            status = (
                "CORRECT" if correct else "WRONG"
            )

            text(
                canvas,
                f"{tag}: "
                f"{prediction_text(row)} | {status}",
                y,
                GREEN if correct else RED
            )

    else:

        text(
            canvas,
            "No evaluated window at this frame",
            125,
            GRAY
        )

    text(
        canvas,
        f"Video time: {frame_idx / 30:.2f}s",
        190,
        GRAY,
        0.48
    )

    return canvas


def render_video(video, a_rows, f_rows, av, fv):

    name = Path(video).name

    source = VIDEO_DIR / f"{video}.mp4"

    cap = cv2.VideoCapture(
        str(source),
        cv2.CAP_FFMPEG
    )

    if not cap.isOpened():

        cap.release()

        raise RuntimeError(
            f"Cannot open {source}"
        )

    writer = None

    errors = [
        r for r in f_rows
        if r["predicted_class"] != r["true_class"]
    ]

    error_writers = {}

    i = 0

    try:

        cap.set(
            cv2.CAP_PROP_ORIENTATION_AUTO,
            1
        )

        if cap.get(
            cv2.CAP_PROP_ORIENTATION_AUTO
        ) != 1:

            raise RuntimeError(
                "Auto rotation unavailable"
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if abs(fps - 30) > 0.01:

            raise ValueError(
                f"Expected 30 FPS: {source}, got {fps}"
            )

        while True:

            ok, frame = cap.read()

            if not ok:

                break

            candidates = [
                j for j, r in enumerate(f_rows)
                if r["start_frame"] <= i
                < r["end_frame_exclusive"]
            ]

            j = min(
                candidates,
                key=lambda j: abs(
                    i - (
                        f_rows[j]["start_frame"]
                        + f_rows[j]["end_frame_exclusive"]
                        - 1
                    ) / 2
                )
            ) if candidates else None

            actual = fv["true_class"]

            canvas = draw(
                frame,
                name,
                actual,
                i,
                a_rows[j] if j is not None else None,
                f_rows[j] if j is not None else None,
                av,
                fv
            )

            if writer is None:

                size = (
                    canvas.shape[1],
                    canvas.shape[0]
                )

                writer = cv2.VideoWriter(
                    str(
                        OUT / "annotated"
                        / f"{name}_comparison.mp4"
                    ),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    size
                )

                if not writer.isOpened():

                    raise RuntimeError(
                        "Cannot create video writer"
                    )

            writer.write(canvas)

            for r in errors:

                start = int(r["start_frame"])

                end = int(
                    r["end_frame_exclusive"]
                )

                if start <= i < end:

                    if start not in error_writers:

                        path = (
                            OUT / "failure_examples"
                            / f"{name}_frames_{start}_{end - 1}.mp4"
                        )

                        ew = cv2.VideoWriter(
                            str(path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            fps,
                            size
                        )

                        if not ew.isOpened():

                            ew.release()

                            raise RuntimeError(
                                f"Cannot write {path}"
                            )

                        error_writers[start] = ew

                    k = next(
                        k for k, q in enumerate(f_rows)
                        if q["start_frame"] == start
                    )

                    error_canvas = draw(
                        frame,
                        name,
                        actual,
                        i,
                        a_rows[k],
                        r,
                        av,
                        fv
                    )

                    error_writers[start].write(
                        error_canvas
                    )

            i += 1

    finally:

        cap.release()

        if writer is not None:

            writer.release()

        for ew in error_writers.values():

            ew.release()

    if i < max(
        r["end_frame_exclusive"]
        for r in f_rows
    ):

        raise ValueError(
            f"Video ended before evaluated windows: {name}"
        )

    print(
        f"{name}: {i} frames | "
        f"error windows: {len(errors)}"
    )


def main():

    for folder in [
        "annotated",
        "failure_examples"
    ]:

        (OUT / folder).mkdir(
            parents=True,
            exist_ok=True
        )

    a, av = read_results("baseline")

    f, fv = read_results("extra_attack")

    keys = [
        "video",
        "start_frame",
        "end_frame_exclusive",
        "true_class"
    ]

    a = a.sort_values(keys).reset_index(drop=True)

    f = f.sort_values(keys).reset_index(drop=True)

    if len(f) != 26 or not a[keys].equals(f[keys]):

        raise ValueError(
            "Prediction rows do not match"
        )

    if (
        len(av) != 6
        or len(fv) != 6
        or set(av.index) != set(fv.index)
        or set(fv.index) != set(f["video"])
    ):

        raise ValueError(
            "Video lists do not match"
        )

    for video, rows in f.groupby(
        "video",
        sort=False
    ):

        a_rows = a[
            a["video"] == video
        ].to_dict("records")

        f_rows = rows.to_dict("records")

        render_video(
            video,
            a_rows,
            f_rows,
            av.loc[video],
            fv.loc[video]
        )

    print("DEMO CLIPS COMPLETE:", OUT)

    print(
        "No models were retrained or modified."
    )


if __name__ == "__main__":

    main()