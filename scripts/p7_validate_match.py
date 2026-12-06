"""Blind, window-level manual review of saved Model F match predictions."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results' / 'match_analysis'
DEFAULT_RUNS = [
    BASE / 'Match_01_20261203_164021_331173' / 'prediction_F_20261203_171007_043856',
    BASE / 'Match_02_v2_20261203_165755_161866' / 'prediction_F_20261203_171129_878428',
]
DEFAULT_OUT = ROOT / 'results' / 'match_validation' / 'model_F_review'
FIGHTERS = ('Fighter A', 'Fighter B')
CLASSES = ('Attack', 'Defense', 'Footwork')
OPTIONS = CLASSES + ('Mixed', 'Other', 'Unclear')
FIELDS = ['clip_id', 'match', 'fighter', 'start_frame', 'end_frame_exclusive',
          'start_sec', 'end_sec_exclusive', 'ground_truth']
DESCRIPTIONS = (
    'Punch extension / return is the dominant action.',
    'Head or upper body evasion (slip, duck, weave).',
    'Foot placement or stance movement is dominant.',
    'Several actions; no clear dominant class.',
    'Idle, static guard, or action outside the three classes.',
    'Cannot judge the action or the tracked identity.',
)


def write_csv(path, fields, rows):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def load_inputs(prediction_dirs, saved_manifest=None):
    clips, sources = [], {}
    fingerprint = []
    saved = {}
    if saved_manifest is not None:
        manifest = json.loads(Path(saved_manifest).read_text(encoding='utf-8'))
        saved = {item['source']: item for item in manifest['inputs']}
    for path in prediction_dirs:
        path = path.resolve()
        summary = json.loads((path / 'prediction_summary.json').read_text(encoding='utf-8'))
        if summary['model'] != 'F / extra_attack' or summary['window'] != 30 or summary['stride'] != 15:
            raise ValueError(f'Unexpected prediction settings: {path}')
        source = Path(summary['source']).stem
        if source in sources:
            raise ValueError(f'Duplicate source: {source}')
        run = path.parent
        video = run / 'tracking_review.mp4'
        if not video.is_file() and saved_manifest is None:
            raise FileNotFoundError(video)
        with np.load(run / 'fighter_keypoints.npz', allow_pickle=False) as z:
            boxes, valid = z['boxes'].copy(), z['valid'].astype(bool)
            fps, n = float(z['fps']), len(z['valid'])
            size = tuple(map(int, z['image_size']))
            if tuple(z['fighters'].tolist()) != FIGHTERS or not np.array_equal(z['frame_index'], np.arange(n)):
                raise ValueError(f'Unexpected fighter order or frame indices: {run}')
            if str(z['source'].item()) != summary['source']:
                raise ValueError(f'Source mismatch: {run}')
        if (boxes.shape != (n, 2, 4) or valid.shape != (n, 2) or n != summary['frames']
                or not np.isfinite(fps) or fps <= 0 or abs(fps - summary['fps']) > .05):
            raise ValueError(f'Keypoint / prediction metadata mismatch: {path}')
        sources[source] = {'video': video, 'boxes': boxes, 'fps': fps, 'n': n, 'size': size}
        data = (path / 'sequence_predictions.csv').read_bytes()
        identity = {
            'source': source,
            'sequence_sha256': hashlib.sha256(data).hexdigest(),
            'keypoints_sha256': hashlib.sha256((run / 'fighter_keypoints.npz').read_bytes()).hexdigest()
        }

        if video.is_file():
            identity['video_sha256'] = hashlib.sha256(video.read_bytes()).hexdigest()
        else:
            previous = saved.get(source)
            if previous is None or any(previous.get(k) != v for k, v in identity.items()):
                raise ValueError(f'Saved keypoint/prediction hashes do not match the original review: {source}')
            identity['video_sha256'] = previous['video_sha256']
            print(f'{source}: saved-data evaluation; original preview video hash not reverified.', flush=True)

        fingerprint.append(identity)
        with (path / 'sequence_predictions.csv').open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        seen = set()
        for row in rows:
            fighter = row['fighter']
            j = FIGHTERS.index(fighter)
            a, b = int(row['start_frame']), int(row['end_frame_exclusive'])
            if not (0 <= a < b <= n) or not valid[a:b, j].all():
                raise ValueError(f'Invalid sequence: {source}, {fighter}, {a}:{b}')
            if (j, a, b) in seen or any(a < int(r) < b for r in summary.get('manual_reset_frames', [])):
                raise ValueError(f'Duplicate or reset-crossing sequence: {source}, {fighter}, {a}:{b}')
            seen.add((j, a, b))
            if not np.isfinite(boxes[a:b, j]).all():
                raise ValueError(f'Missing target box: {source}, {fighter}, {a}:{b}')
            probabilities = np.array([float(row[f'p_{c.lower()}']) for c in CLASSES])
            if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                    or (probabilities > 1).any() or not np.isclose(probabilities.sum(), 1, atol=1e-5)
                    or row['prediction'] != CLASSES[int(probabilities.argmax())]
                    or not np.isclose(float(row['confidence']), probabilities.max(), atol=1e-5)):
                raise ValueError(f'Invalid prediction: {source}, {fighter}, {a}:{b}')
            clips.append({'clip_id': f'{source}_{j}_{a}_{b}', 'match': source,
                          'fighter': fighter, 'start_frame': a, 'end_frame_exclusive': b,
                          'start_sec': float(row['start_sec']), 'end_sec_exclusive': float(row['end_sec_exclusive']),
                          'prediction': row['prediction'], 'confidence': float(row['confidence']),
                          **{f'p_{c.lower()}': float(v) for c, v in zip(CLASSES, probabilities)}})
        print(f'{source}: {len(rows)} review windows', flush=True)
    if not clips:
        raise ValueError('No classified windows found')
    # Fixed order independent of model prediction.
    clips.sort(key=lambda c: (c['match'], c['fighter'], c['start_frame']))
    return clips, sources, fingerprint


def prepare_session(out, clips, fingerprint):
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'review_manifest.json'
    identity = {'schema': 1, 'inputs': fingerprint, 'clip_ids': [c['clip_id'] for c in clips]}
    path = out / 'manual_labels.csv'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != identity:
            raise ValueError('Saved review uses different inputs. Choose another --output directory.')
    elif path.exists():
        raise ValueError('Label file exists without its manifest; choose another --output directory.')
    else:
        manifest.write_text(json.dumps(identity, indent=2), encoding='utf-8')
    labels = {}
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        expected = {c['clip_id']: c for c in clips}
        seen = set()
        for r in rows:
            cid, label = r['clip_id'], r['ground_truth']
            if cid in seen or cid not in expected or label not in ('', *OPTIONS):
                raise ValueError('Invalid or duplicate saved manual label')
            c = expected[cid]
            if any(str(c[k]) != r[k] for k in FIELDS if k not in ('clip_id', 'ground_truth')):
                raise ValueError('Saved review metadata does not match input')
            seen.add(cid)
            if label:
                labels[cid] = label
        if seen != set(expected):
            raise ValueError('Manual label file is incomplete or mismatched')
    return labels


def save_labels(out, clips, labels):
    write_csv(out / 'manual_labels.csv', FIELDS,
              ({**{k: c[k] for k in FIELDS[:-1]}, 'ground_truth': labels.get(c['clip_id'], '')} for c in clips))


def evaluate(out, clips, labels):
    if len(labels) != len(clips) or any(labels.get(c['clip_id']) not in OPTIONS for c in clips):
        raise ValueError('Finish all manual labels before evaluating.')
    rows = []
    matrix = np.zeros((3, 3), dtype=int)
    for c in clips:
        gt = labels[c['clip_id']]
        included = gt in CLASSES
        correct = (gt == c['prediction']) if included else None
        if included:
            matrix[CLASSES.index(gt), CLASSES.index(c['prediction'])] += 1
        rows.append({**c, 'ground_truth': gt, 'included': int(included),
                     'correct': int(correct) if included else ''})
    eligible, correct = int(matrix.sum()), int(np.trace(matrix))
    per_class = []
    for i, name in enumerate(CLASSES):
        support, pred_count, tp = int(matrix[i].sum()), int(matrix[:, i].sum()), int(matrix[i, i])
        precision = tp / pred_count if pred_count else None
        recall = tp / support if support else None
        f1 = 2*tp / (support+pred_count) if support+pred_count else None
        per_class.append({'class': name, 'support': support, 'predicted': pred_count,
                          'correct': tp, 'precision': precision, 'recall': recall, 'f1': f1})
    per_match = []
    for source in sorted({r['match'] for r in rows}):
        group = [r for r in rows if r['match'] == source]
        scored = [r for r in group if r['included']]
        n = len(scored)
        k = sum(r['correct'] for r in scored)
        per_match.append({'match': source, 'reviewed': len(group), 'eligible': n, 'correct': k,
                          'accuracy': k/n if n else None})
    output = {'total_reviewed': len(clips), 'eligible_windows': eligible,
              'excluded_windows': len(clips)-eligible,
              'eligible_percent': eligible/len(clips)*100,
              'label_counts': {c: sum(v == c for v in labels.values()) for c in OPTIONS},
              'correct': correct, 'accuracy': correct/eligible if eligible else None,
              'classes': per_class, 'matches': per_match,
              'confusion_matrix_labels': list(CLASSES), 'confusion_matrix': matrix.tolist(),
              'limitations': 'Single reviewer, overlapping windows and limited match footage. '
                             'Mixed/Other/Unclear excluded from accuracy; no estimate for unclassified frames. '
                             'Exploratory evaluation only, not an independent generalization estimate.'}
    write_csv(out / 'review_comparison.csv', list(rows[0]), rows)
    write_csv(out / 'class_metrics.csv', list(per_class[0]), per_class)
    write_csv(out / 'confusion_matrix.csv', ['ground_truth', *CLASSES],
              ({'ground_truth': c, **{p: int(matrix[i,j]) for j,p in enumerate(CLASSES)}} for i,c in enumerate(CLASSES)))
    (out / 'validation_summary.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print('\n===== EXPLORATORY MATCH VALIDATION: MODEL F =====')
    print(f'Reviewed: {len(clips)} | Eligible: {eligible} | Excluded: {len(clips)-eligible}')
    print('Accuracy:', f'{correct}/{eligible} ({correct/eligible:.1%})' if eligible else 'N/A (no eligible labels)')
    for r in per_class:
        recall_text = f'{r["recall"]:.1%}' if r['recall'] is not None else 'N/A (no ground truth support)'
        print(f'{r["class"]:8s}: support {r["support"]} | predicted {r["predicted"]} | recall {recall_text}')
    print('Saved:', out)
    return output


def load_previews(sources):
    # Decode the tracking-only review videos, not videos showing the predictions.
    for source, info in sources.items():
        cap = cv2.VideoCapture(str(info['video']))
        frames = []
        try:
            if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-info['fps']) > .05:
                raise ValueError(f'Cannot open tracking preview or FPS mismatch: {source}')
            while len(frames) < info['n']:
                ok, frame = cap.read()
                if not ok:
                    break
                if tuple(frame.shape[1::-1]) != info['size']:
                    raise ValueError(f'Unexpected preview size: {source}')
                ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    raise ValueError(f'Cannot encode preview: {source}')
                frames.append(jpg)
            if len(frames) != info['n'] or cap.read()[0]:
                raise ValueError(f'Preview frame count mismatch: {source}')
        finally:
            cap.release()
        info['frames'] = frames
        print(f'{source}: prepared {len(frames)} preview frames', flush=True)


def review_gui(out, clips, labels, sources):
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import Image, ImageTk

    load_previews(sources)
    root = tk.Tk()
    root.title('Boxing Motion Lab - Blind match review')
    root.minsize(780, 660)
    state = {'i': next((i for i,c in enumerate(clips) if c['clip_id'] not in labels), 0),
             'offset': 0, 'playing': True, 'timer': None, 'photo': None, 'finished': False}
    top = ttk.Frame(root, padding=12)
    top.pack(fill='both', expand=True)
    header = ttk.Label(top, font=('Segoe UI', 15, 'bold'))
    header.pack(anchor='w')
    progress = ttk.Label(top)
    progress.pack(anchor='w', pady=(4, 10))
    body = ttk.Frame(top)
    body.pack(fill='both', expand=True)
    left = ttk.Frame(body)
    left.pack(side='left', fill='both', expand=True, padx=(0, 16))
    preview = ttk.Label(left, anchor='center')
    preview.pack(fill='both', expand=True)
    timer_text = ttk.Label(left, anchor='center')
    timer_text.pack(fill='x', pady=6)
    right = ttk.Frame(body, width=345)
    right.pack(side='right', fill='y')
    target_text = ttk.Label(right, font=('Segoe UI', 13, 'bold'), wraplength=320)
    target_text.pack(anchor='w', pady=(0, 8))
    ttk.Label(right, text='Watch ONLY the highlighted fighter.\nChoose the dominant action for the whole window.\nPredictions are hidden until review is finished.',
              justify='left', wraplength=320).pack(anchor='w', pady=(0, 10))
    selection = ttk.Label(right, font=('Segoe UI', 10, 'bold'))
    selection.pack(anchor='w', pady=(0, 6))

    def draw():
        c = clips[state['i']]
        info = sources[c['match']]
        a, b = c['start_frame'], c['end_frame_exclusive']
        idx = a + state['offset']
        frame = cv2.imdecode(info['frames'][idx], cv2.IMREAD_COLOR)
        j = FIGHTERS.index(c['fighter'])
        x, y, w, h = [int(round(v)) for v in info['boxes'][idx,j]]
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,230,255), 3)
        # Keep the tracking boxes visible; the yellow border identifies the subject to label.
        tag = 'REVIEW ' + ('A' if j == 0 else 'B')
        ty = max(18, min(frame.shape[0]-4, y-4))
        tx = max(0, min(frame.shape[1]-96, x))
        cv2.rectangle(frame, (tx,ty-17), (tx+96,ty+3), (0,230,255), -1)
        cv2.putText(frame, tag, (tx+3,ty-3), cv2.FONT_HERSHEY_SIMPLEX, .48, (0,0,0), 1, cv2.LINE_AA)
        h, w = frame.shape[:2]
        scale = min(410/w, 490/h)
        frame = cv2.resize(frame, (round(w*scale), round(h*scale)))
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        state['photo'] = photo
        preview.configure(image=photo)
        timer_text.configure(text=f'Frame {idx} | {idx/info["fps"]:.2f}s | {state["offset"]+1}/{b-a} in window')

    def tick():
        state['timer'] = None
        if state['finished']:
            return
        c = clips[state['i']]
        if state['playing']:
            draw()
            length = c['end_frame_exclusive']-c['start_frame']
            state['offset'] = (state['offset']+1) % length
        state['timer'] = root.after(max(15, round(1000/sources[c['match']]['fps'])), tick)

    def refresh():
        c = clips[state['i']]
        header.configure(text=f'{c["match"]}  |  {c["fighter"]}  |  {c["start_sec"]:.2f} - {c["end_sec_exclusive"]:.2f} s')
        progress.configure(text=f'Window {state["i"]+1} / {len(clips)}    |    Labeled {len(labels)} / {len(clips)}')
        target_text.configure(text=f'Target: {c["fighter"]} (yellow outline)')
        selection.configure(text=f'Saved label: {labels.get(c["clip_id"], "Not labeled")}')
        state['offset'] = 0
        draw()

    def move(delta):
        state['i'] = min(max(0, state['i']+delta), len(clips)-1)
        refresh()

    def mark(label):
        c = clips[state['i']]
        labels[c['clip_id']] = label
        save_labels(out, clips, labels)
        if len(labels) == len(clips):
            refresh()
            messagebox.showinfo('Review complete', 'All labels are saved. Review any label if needed, then click Finish & evaluate.')
            return
        # Move to the next unlabeled window, wrapping around if needed.
        for k in range(1, len(clips)+1):
            nxt = (state['i']+k) % len(clips)
            if clips[nxt]['clip_id'] not in labels:
                state['i'] = nxt
                break
        refresh()

    def toggle():
        state['playing'] = not state['playing']
        play.configure(text='Pause (Space)' if state['playing'] else 'Play (Space)')

    def finish():
        if len(labels) != len(clips):
            messagebox.showwarning('Review incomplete', f'{len(clips)-len(labels)} windows remain. You can save and close to resume later.')
            return
        if not messagebox.askyesno('Reveal results', 'Lock this review and calculate metrics now? Avoid changing labels after seeing predictions.'):
            return
        save_labels(out, clips, labels)
        evaluate(out, clips, labels)
        close()

    def close():
        save_labels(out, clips, labels)
        state['finished'] = True
        if state['timer'] is not None:
            root.after_cancel(state['timer'])
        print(f'Saved manual labels: {len(labels)}/{len(clips)} | {out}', flush=True)
        root.destroy()

    for i, (option, description) in enumerate(zip(OPTIONS, DESCRIPTIONS), 1):
        ttk.Button(right, text=f'{i}  {option}', command=lambda x=option: mark(x)).pack(fill='x')
        ttk.Label(right, text=description, wraplength=320, justify='left').pack(anchor='w', pady=(1, 6))
        root.bind(str(i), lambda event, x=option: mark(x))
    controls = ttk.Frame(top)
    controls.pack(fill='x', pady=(10, 0))
    ttk.Button(controls, text='Previous', command=lambda: move(-1)).pack(side='left')
    play = ttk.Button(controls, text='Pause (Space)', command=toggle)
    play.pack(side='left', padx=4)
    ttk.Button(controls, text='Next', command=lambda: move(1)).pack(side='left')
    ttk.Button(controls, text='Finish & evaluate', command=finish).pack(side='right')
    ttk.Button(controls, text='Save & close', command=close).pack(side='right', padx=4)
    root.bind('<Left>', lambda e: move(-1))
    root.bind('<Right>', lambda e: move(1))
    root.bind('<space>', lambda e: toggle())
    root.protocol('WM_DELETE_WINDOW', close)
    refresh()
    tick()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction-dir', type=Path, nargs='+', default=DEFAULT_RUNS)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--saved-data-only', action='store_true')
    args = parser.parse_args()

    out = args.output.resolve()

    if args.saved_data_only and (
        not args.evaluate_only
        or not (out / 'review_manifest.json').is_file()
        or not (out / 'manual_labels.csv').is_file()
    ):
        parser.error('--saved-data-only requires existing labels, review manifest and --evaluate-only')

    clips, sources, fingerprint = load_inputs(
        args.prediction_dir,
        out / 'review_manifest.json' if args.saved_data_only else None
    )

    labels = prepare_session(out, clips, fingerprint)

    if args.evaluate_only or (out / 'validation_summary.json').exists():
        if len(labels) != len(clips):
            raise SystemExit('Review incomplete. Run without --evaluate-only to finish labeling.')
        evaluate(out, clips, labels)
    else:
        save_labels(out, clips, labels)
        review_gui(out, clips, labels, sources)


if __name__ == '__main__':
    main()