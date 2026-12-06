
import csv
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / 'data' / 'raw_keypoints'
VIDEO_DIR = ROOT / 'data' / 'raw_videos'
OUT_DIR = ROOT / 'data' / 'processed'
RESULTS_DIR = ROOT / 'results'
FPS_PATH = ROOT / 'data' / 'video_fps.json'

CLASS_NAMES = ['attack', 'defense', 'footwork']

TARGET_FPS = 30.0
SEQ_LENGTH = 30
STRIDE = 15


def load_motion(path):

    with np.load(path, allow_pickle=False) as npz:
        data = np.asarray(npz['data'], dtype=np.float64)

    if (
        data.ndim != 2
        or data.shape[1] != 6
        or len(data) == 0
        or len(data) % 33 != 0
    ):
        raise ValueError(
            f'Invalid NPZ shape: {path.name}, {data.shape}'
        )

    if not np.isfinite(data).all():
        raise ValueError(f'NaN or Inf: {path.name}')

    order = np.lexsort((data[:, 1], data[:, 0]))

    rows = data[order].reshape(-1, 33, 6)

    frame_count = len(rows)

    if not np.all(
        rows[:, :, 0] == np.arange(frame_count)[:, None]
    ):
        raise ValueError(
            f'Missing or invalid frame IDs: {path.name}'
        )

    if not np.all(
        rows[:, :, 1] == np.arange(33)[None, :]
    ):
        raise ValueError(
            f'Invalid landmark IDs: {path.name}'
        )

    return rows[:, :, 2:5].astype(np.float32)


def get_source_fps(video_path, key, fps_info):

    if video_path.is_file():

        cap = cv2.VideoCapture(
            str(video_path),
            cv2.CAP_FFMPEG
        )

        try:

            if not cap.isOpened():
                raise RuntimeError(
                    f'Cannot open video: {video_path.name}'
                )

            fps = float(
                cap.get(cv2.CAP_PROP_FPS)
            )

        finally:
            cap.release()

    elif key in fps_info:

        fps = float(fps_info[key])

    else:

        raise FileNotFoundError(
            f'No video or saved FPS for {key}'
        )

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(
            f'Invalid FPS: {key}: {fps}'
        )

    fps_info[key] = fps

    return fps


def nominal_fps(fps):

    for standard in (24.0, 30.0):

        if abs(fps - standard) <= 0.3:
            return standard

    return fps


def resample_motion(motion, source_fps):

    if source_fps == TARGET_FPS:
        return motion.copy()

    old_count = len(motion)

    duration = (old_count - 1) / source_fps

    new_count = int(
        np.floor(duration * TARGET_FPS + 1e-8)
    ) + 1

    old_time = (
        np.arange(old_count, dtype=np.float64)
        / source_fps
    )

    new_time = (
        np.arange(new_count, dtype=np.float64)
        / TARGET_FPS
    )

    flat = motion.reshape(old_count, 99)

    resampled = np.empty(
        (new_count, 99),
        dtype=np.float32
    )

    for j in range(99):

        resampled[:, j] = np.interp(
            new_time,
            old_time,
            flat[:, j]
        )

    return resampled.reshape(new_count, 33, 3)


def height_correct(motion):

    corrected = motion.copy()

    foot_y = np.minimum(
        corrected[:, 31, 1],
        corrected[:, 32, 1]
    )

    corrected[:, :, 1] -= foot_y[:, None]

    corrected[:, :, 1] = np.maximum(
        corrected[:, :, 1],
        0
    )

    return corrected


def main():

    fps_info = {}

    if FPS_PATH.exists():

        fps_info = json.loads(
            FPS_PATH.read_text(encoding='utf-8')
        )

    summary = []

    print('===== BOXING KEYPOINT PREPROCESSING =====')

    for class_name in CLASS_NAMES:

        paths = sorted(
            (RAW_DIR / class_name).glob('*.npz')
        )

        if not paths:

            raise RuntimeError(
                f'No NPZ files for {class_name}'
            )

        if len(paths) != 6:

            print(
                f'[WARNING] {class_name}: '
                f'expected 6, found {len(paths)}'
            )

        raw_out = OUT_DIR / 'fps30' / class_name

        height_out = (
            OUT_DIR / 'height_corrected' / class_name
        )

        raw_out.mkdir(
            parents=True,
            exist_ok=True
        )

        height_out.mkdir(
            parents=True,
            exist_ok=True
        )

        print(f'\nCLASS: {class_name.upper()}')

        for path in paths:

            key = f'{class_name}/{path.stem}'

            video = (
                VIDEO_DIR
                / class_name
                / f'{path.stem}.mp4'
            )

            original_fps = get_source_fps(
                video,
                key,
                fps_info
            )

            used_fps = nominal_fps(original_fps)

            raw = load_motion(path)

            fps30 = resample_motion(
                raw,
                used_fps
            )

            corrected = height_correct(fps30)

            windows = max(
                0,
                (len(fps30) - SEQ_LENGTH) // STRIDE + 1
            )

            if windows == 0:

                raise ValueError(
                    f'Fewer than {SEQ_LENGTH} frames '
                    f'after resampling: {key}'
                )

            np.save(
                raw_out / f'{path.stem}.npy',
                fps30
            )

            np.save(
                height_out / f'{path.stem}.npy',
                corrected
            )

            summary.append({
                'class': class_name,
                'video': path.stem,
                'original_fps': original_fps,
                'used_source_fps': used_fps,
                'target_fps': TARGET_FPS,
                'original_frames': len(raw),
                'resampled_frames': len(fps30),
                'sequences': windows,
            })

            print(
                f'{path.stem}: '
                f'{original_fps:.2f} -> 30 FPS | '
                f'{len(raw)} -> {len(fps30)} frames | '
                f'windows: {windows}'
            )

    FPS_PATH.write_text(
        json.dumps(fps_info, indent=2),
        encoding='utf-8'
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        RESULTS_DIR / 'preprocessing_summary.csv'
    )

    with csv_path.open(
        'w',
        newline='',
        encoding='utf-8-sig'
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(summary[0])
        )

        writer.writeheader()
        writer.writerows(summary)

    print('\n===== PREPROCESSING COMPLETE =====')

    for name in CLASS_NAMES:

        items = [
            r for r in summary
            if r['class'] == name
        ]

        print(
            f'{name:10s}: {len(items)} videos | '
            f'{sum(r["resampled_frames"] for r in items)} frames | '
            f'{sum(r["sequences"] for r in items)} sequences'
        )

    print('Total videos:', len(summary))

    print(
        'Total frames:',
        sum(r['resampled_frames'] for r in summary)
    )

    print(
        'Total sequences:',
        sum(r['sequences'] for r in summary)
    )

    print('FPS info:', FPS_PATH)
    print('Summary:', csv_path)
    print('Original NPZ files were not modified.')


if __name__ == '__main__':
    main()