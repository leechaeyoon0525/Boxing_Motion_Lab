import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TARGET_FPS = 30.0
WINDOW = 30
STRIDE = 15
FIGHTERS = ('Fighter A', 'Fighter B')
CLASSES = ('Attack', 'Defense', 'Footwork', 'Unknown')
LABEL_MAP = {'attack': 0, 'defense': 1, 'footwork': 2}
# OpenCV BGR colours: orange, blue, green, grey.
ACTION_COLORS = ((70, 140, 250), (235, 155, 70), (110, 205, 100), (132, 138, 150))
FIGHTER_COLORS = ((60, 80, 240), (240, 160, 60))
FONT = cv2.FONT_HERSHEY_SIMPLEX


def load_tracking(run_dir):
    with np.load(run_dir / 'fighter_keypoints.npz', allow_pickle=False) as data:
        world = data['world'].astype(np.float32)
        valid = data['valid'].astype(bool)
        fps = float(data['fps'])
        ids = data['frame_index']
        names = tuple(data['fighters'].tolist())
        source = str(data['source'].item())
        size = tuple(int(x) for x in data['image_size'])
    n = len(world)
    if n == 0 or world.shape != (n, 2, 33, 3) or valid.shape != (n, 2):
        raise ValueError('Invalid keypoint or validity array shape')
    if names != FIGHTERS or not np.array_equal(ids, np.arange(n)):
        raise ValueError('Unexpected fighter names or missing frame indices')
    if not np.isfinite(fps) or fps <= 0 or len(size) != 2 or min(size) <= 0:
        raise ValueError('Invalid FPS or image size')
    with (run_dir / 'tracking_quality.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for row in rows:
        idx = int(row['frame'])
        j = FIGHTERS.index(row['fighter'])
        if not 0 <= idx < n or (idx, j) in seen:
            raise ValueError('Duplicate or out-of-range tracking CSV row')
        seen.add((idx, j))
        if int(row['usable']) != int(valid[idx, j]):
            raise ValueError('CSV and NPZ validity mismatch')
    if len(seen) != 2*n:
        raise ValueError('Missing tracking CSV rows')
    if not np.isfinite(world[valid]).all():
        raise ValueError('NaN or Inf in frames marked usable')
    return world, valid, fps, size, source


def runs(mask, reset_frames=()):
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    for start, end in changes.reshape(-1, 2):
        cuts = [int(start)] + [r for r in reset_frames if start < r < end] + [int(end)]
        yield from zip(cuts[:-1], cuts[1:])


def make_windows(world, valid, fps, reset_frames, nominal_fps, resample_motion):
    # Same FPS normalization as the existing single-fighter model, applied
    # separately to each continuous valid segment. No interpolation over gaps.
    used_fps = nominal_fps(fps)
    windows, meta = [], []
    for j in range(2):
        for start, end in runs(valid[:, j], reset_frames):
            motion = resample_motion(world[start:end, j], used_fps)
            if not np.isfinite(motion).all():
                raise ValueError('Non-finite normalized coordinates')
            for s in range(0, len(motion)-WINDOW+1, STRIDE):
                # Half-open time interval, mapped back to source frames.
                a = start + int(np.ceil(s*used_fps/TARGET_FPS - 1e-8))
                b = min(end, start + int(np.ceil((s+WINDOW)*used_fps/TARGET_FPS - 1e-8)))
                if b <= a or not valid[a:b, j].all():
                    raise ValueError('Invalid window mapping')
                windows.append(motion[s:s+WINDOW].reshape(WINDOW, 99))
                meta.append((j, a, b, start, end, s))
    X = np.asarray(windows, dtype=np.float32).reshape(-1, WINDOW, 99)
    return X, meta


def load_final_model():
    # Reuse the existing project definitions rather than reimplementing them.
    import torch
    from p3_train_mlp import ActionMLP
    from p3_train_body_features import make_features, FEATURE_NAMES

    model_dir = ROOT / 'checkpoints' / 'extra_attack'
    labels_path = ROOT / 'data' / 'dataset_extra_attack' / 'labels.json'
    labels = json.loads(labels_path.read_text(encoding='utf-8'))
    if labels != LABEL_MAP:
        raise ValueError('Final model label mapping mismatch')
    with np.load(model_dir / 'feature_scaler.npz', allow_pickle=False) as scaler:
        mean, std = scaler['mean'], scaler['std']
        names = scaler['feature_names'].tolist()
    expected = [f'{s}_{n}' for s in ('mean', 'std', 'p90') for n in FEATURE_NAMES]
    if (names != expected or mean.shape != (45,) or std.shape != (45,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all()
            or np.any(std <= 0)):
        raise ValueError('Final model feature scaler mismatch')
    model = ActionMLP(input_size=45, num_classes=3)
    model.load_state_dict(torch.load(model_dir / 'best_mlp.pth', map_location='cpu', weights_only=True))
    model.eval()

    def predict(X):
        if len(X) == 0:
            return np.empty((0, 3), np.float32)
        F = ((make_features(X) - mean) / std).astype(np.float32)
        if F.shape != (len(X), 45) or not np.isfinite(F).all():
            raise ValueError('Invalid final model feature array')
        with torch.inference_mode():
            p = model(torch.from_numpy(F)).softmax(1).cpu().numpy()
        if p.shape != (len(X), 3) or not np.isfinite(p).all():
            raise ValueError('Invalid model probabilities')
        return p

    return predict


def aggregate(n, valid, meta, probabilities):
    sums = np.zeros((n, 2, 3), dtype=np.float64)
    counts = np.zeros((n, 2), dtype=np.int32)
    for (j, a, b, *_), p in zip(meta, probabilities):
        sums[a:b, j] += p
        counts[a:b, j] += 1
    covered = (counts > 0) & valid
    scores = np.full((n, 2, 3), np.nan)
    scores[covered] = sums[covered] / counts[covered, None]
    labels = np.full((n, 2), 3, dtype=np.int32)
    labels[covered] = scores[covered].argmax(axis=1)
    confidence = np.full((n, 2), np.nan)
    confidence[covered] = scores[covered].max(axis=1)
    return labels, confidence, scores, counts


def csv_write(path, header, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def export_tables(out, source, fps, valid, meta, p, labels, confidence, scores, counts, resets):
    n = len(valid)
    csv_write(out / 'sequence_predictions.csv',
              ['fighter', 'start_frame', 'end_frame_exclusive', 'start_sec', 'end_sec_exclusive',
               'segment_start_frame', 'segment_end_frame_exclusive', 'normalized_start_frame',
               'prediction', 'confidence', 'p_attack', 'p_defense', 'p_footwork'],
              ([FIGHTERS[j], a, b, a/fps, b/fps, s, e, k, CLASSES[int(v.argmax())],
                float(v.max()), *map(float, v)] for (j, a, b, s, e, k), v in zip(meta, p)))
    rows = []
    for i in range(n):
        for j in range(2):
            label = int(labels[i, j])
            reason = ('Invalid tracking' if not valid[i, j] else
                      'No complete window' if label == 3 else 'Predicted')
            rows.append([i, i/fps, FIGHTERS[j], int(valid[i, j]), int(counts[i, j]),
                         CLASSES[label], float(confidence[i, j]) if label != 3 else '', reason,
                         *([float(x) for x in scores[i, j]] if label != 3 else ['', '', ''])])
    csv_write(out / 'frame_predictions.csv',
              ['frame', 'time_sec', 'fighter', 'tracking_usable', 'covering_windows', 'prediction',
               'confidence', 'reason', 'p_attack', 'p_defense', 'p_footwork'], rows)
    summaries, summary_rows = {}, []
    for j, name in enumerate(FIGHTERS):
        covered = labels[:, j] != 3
        predicted = int(covered.sum())
        windows = sum(m[0] == j for m in meta)
        categories = {}
        for k, action in enumerate(CLASSES):
            count = int((labels[:, j] == k).sum())
            pct = count/n*100
            classified_pct = count/predicted*100 if k != 3 and predicted else None
            categories[action] = {'frames': count, 'seconds': count/fps, 'percent_total': pct,
                                  'percent_classified': classified_pct}
            summary_rows.append([name, action, count, count/fps, pct,
                                 classified_pct if classified_pct is not None else ''])
        summaries[name] = {'tracking_usable_frames': int(valid[:, j].sum()),
                           'classified_frames': predicted, 'coverage_percent': predicted/n*100,
                           'valid_windows': windows,
                           'mean_confidence': float(confidence[covered, j].mean()) if predicted else None,
                           'actions': categories}
    csv_write(out / 'action_summary.csv',
              ['fighter', 'action', 'frames', 'seconds', 'percent_total', 'percent_classified'], summary_rows)
    summary = {'source': source, 'model': 'F / extra_attack', 'fps': fps, 'frames': n,
               'window': WINDOW, 'stride': STRIDE, 'target_fps': TARGET_FPS,
               'manual_reset_frames': resets, 'fighters': summaries,
               'note': 'Offline window-based predictions, not ground truth or punch counts. Unknown includes invalid tracking and frames not covered by complete windows.'}
    (out / 'prediction_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summaries


def put(img, msg, xy, size=0.55, color=(235, 240, 246), thickness=1):
    cv2.putText(img, str(msg), xy, FONT, size, color, thickness, cv2.LINE_AA)


def timeline(out, labels, fps):
    n = len(labels)
    width, height = 1080, 380
    canvas = np.full((height, width, 3), (27, 32, 42), np.uint8)
    put(canvas, 'MATCH ACTION TIMELINE', (32, 42), .9, thickness=2)
    put(canvas, 'Model F  |  30-frame windows, 15-frame stride  |  Offline predictions', (32, 73), .55)
    x0, x1 = 146, width-40
    for j in range(2):
        y = 114+85*j
        put(canvas, FIGHTERS[j], (32, y+25), .59, FIGHTER_COLORS[j], 2)
        for i in range(n):
            a = x0 + round((x1-x0)*i/n)
            b = x0 + round((x1-x0)*(i+1)/n)
            if b > a:
                canvas[y:y+40, a:b] = ACTION_COLORS[int(labels[i, j])]
        pct = np.mean(labels[:, j] != 3)*100
        put(canvas, f'Classification coverage: {pct:.1f}%', (x0, y+61), .46)
    duration = n/fps
    for t in np.linspace(0, duration, 5):
        x = x0 + round((x1-x0)*t/duration)
        cv2.line(canvas, (x, 266), (x, 273), (160, 170, 180), 1)
        put(canvas, f'{t:.1f}s', (x-16, 292), .45)
    for k, name in enumerate(CLASSES):
        x = 32 + k*245
        canvas[320:337, x:x+20] = ACTION_COLORS[k]
        put(canvas, name, (x+28, 334), .52)
    if not cv2.imwrite(str(out / 'action_timeline.png'), canvas):
        raise RuntimeError('Could not save timeline')


def render_video(input_path, output_path, labels, confidence, fps, size):
    cap = cv2.VideoCapture(str(input_path), cv2.CAP_FFMPEG)
    writer = None
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open tracking review video')
        if abs(cap.get(cv2.CAP_PROP_FPS) - fps) > .05:
            raise ValueError('Video FPS and keypoint FPS mismatch')
        w, h = size
        # Keep the original tracking overlay visible; append a separate prediction panel.
        panel_h = 116
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h+panel_h))
        if not writer.isOpened():
            raise RuntimeError('Cannot create prediction video')
        for i in range(len(labels)):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (h, w):
                raise ValueError(f'Tracking video mismatch at frame {i}')
            panel = np.full((panel_h, w, 3), (27, 32, 42), np.uint8)
            put(panel, f'MODEL F  |  {i/fps:05.2f}s  |  OFFLINE', (12, 20), .45)
            for j in range(2):
                k = int(labels[i, j])
                y = 48+38*j
                panel[y-18:y+8, 8:12] = FIGHTER_COLORS[j]
                msg = CLASSES[k] if k == 3 else f'{CLASSES[k]}  {confidence[i, j]*100:.1f}%'
                put(panel, FIGHTERS[j], (20, y), .5, FIGHTER_COLORS[j], 2)
                put(panel, msg, (min(145, w//3+10), y), .51, ACTION_COLORS[k], 1)
            writer.write(np.vstack((frame, panel)))
        if cap.read()[0]:
            raise ValueError('Tracking video contains more frames than the NPZ')
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def main():
    parser = argparse.ArgumentParser(description='Run existing model F on saved two-fighter tracking results.')
    parser.add_argument('--run-dir', type=Path, required=True, help='Folder containing p5 output files')
    parser.add_argument('--reset-frame', type=int, action='append', default=[], help='Manual reset boundary (repeatable)')
    parser.add_argument('--no-video', action='store_true', help='Export prediction tables and timeline only; no preview MP4 required')
    parser.add_argument('--dry-run', action='store_true', help='Check inputs and window coverage without running the model')
    args = parser.parse_args()
    from p1_2_post_processing import nominal_fps, resample_motion

    run_dir = args.run_dir.resolve()
    world, valid, fps, size, source = load_tracking(run_dir)
    resets = sorted(set(args.reset_frame))
    if any(r <= 0 or r >= len(valid) for r in resets):
        raise ValueError('Reset frame must be inside the tracking clip')
    X, meta = make_windows(world, valid, fps, resets, nominal_fps, resample_motion)
    print(f'Input: {source} | FPS: {fps:.2f} | Frames: {len(valid)}')
    print(f'Valid sequence input: {X.shape}')
    for j, name in enumerate(FIGHTERS):
        print(f'{name}: {sum(m[0] == j for m in meta)} complete windows')
    if args.dry_run:
        _, _, _, counts = aggregate(len(valid), valid, meta, np.full((len(meta), 3), 1/3))
        for j, name in enumerate(FIGHTERS):
            n = int((counts[:, j] > 0).sum())
            print(f'{name}: window coverage {n}/{len(valid)} ({n/len(valid):.1%})')
        print('Dry run only: model was not loaded; no results saved.')
        return
    predict = load_final_model()
    probabilities = predict(X)
    labels, confidence, scores, counts = aggregate(len(valid), valid, meta, probabilities)
    out = run_dir / ('prediction_F_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir()
    summaries = export_tables(out, source, fps, valid, meta, probabilities, labels, confidence, scores, counts, resets)
    timeline(out, labels, fps)
    if not args.no_video:
        render_video(run_dir / 'tracking_review.mp4', out / 'match_prediction.mp4', labels, confidence, fps, size)
    else:
        print('Video rendering skipped (--no-video); numerical results and timeline saved.')
    print('\n===== MATCH ACTION PREDICTION: MODEL F =====')
    for name in FIGHTERS:
        s = summaries[name]
        print(f"{name}: {s['valid_windows']} windows | classified {s['classified_frames']}/{len(valid)} ({s['coverage_percent']:.1f}%)")
        for action, stats in s['actions'].items():
            print(f"  {action:8s}: {stats['frames']:3d} frames | {stats['percent_total']:5.1f}% of clip")
        if s['mean_confidence'] is not None:
            print(f"  Mean softmax confidence: {s['mean_confidence']:.1%}")
    print('Saved:', out)
    print('Predicted labels and confidence are not verified accuracy.')


if __name__ == '__main__':
    main()
