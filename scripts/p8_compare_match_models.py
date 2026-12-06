"""Compare frozen Model D and Model F on the same reviewed Match_01 windows."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import p6_predict_match as p6
import p7_validate_match as p7

ROOT = Path(__file__).resolve().parents[1]
CLASSES = p7.CLASSES
DEFAULT_PRED = (ROOT / 'results/match_analysis/Match_01_20261203_164021_331173'
                / 'prediction_F_20261203_171007_043856')
DEFAULT_REVIEW = ROOT / 'results/match_validation/model_F_review_match01'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_windows(pred_dir, review_dir, nominal_fps, resample_motion, saved_data_only=False):
    clips, _, fingerprint = p7.load_inputs([pred_dir], review_dir / "review_manifest.json" if saved_data_only else None)
    if not (review_dir / 'review_manifest.json').is_file() or not (review_dir / 'manual_labels.csv').is_file():
        raise FileNotFoundError(f'Missing review_manifest.json or manual_labels.csv in {review_dir}')
    labels = p7.prepare_session(review_dir, clips, fingerprint)
    if len(labels) != len(clips):
        raise ValueError('Finish all P7 labels first.')
    if {c['match'] for c in clips} != {'Match_01'}:
        raise ValueError('This comparison is restricted to Match_01 sparring.')
    world, valid, fps, _, _ = p6.load_tracking(pred_dir.parent)
    summary = json.loads((pred_dir / 'prediction_summary.json').read_text(encoding='utf-8'))
    X, meta = p6.make_windows(world, valid, fps, summary['manual_reset_frames'], nominal_fps, resample_motion)
    lookup = {(p6.FIGHTERS[j], a, b): i for i, (j, a, b, *_rest) in enumerate(meta)}
    keys = [(c['fighter'], c['start_frame'], c['end_frame_exclusive']) for c in clips]
    if len(lookup) != len(keys) or set(lookup) != set(keys):
        raise ValueError('Reconstructed windows do not match the reviewed windows.')
    X = X[[lookup[k] for k in keys]]
    saved_f = np.array([[c[f'p_{name.lower()}'] for name in CLASSES] for c in clips])
    truth = [labels[c['clip_id']] for c in clips]
    return clips, truth, X, saved_f, fingerprint


def load_probabilities(model_dir, raw_features, feature_names, torch, ActionMLP):
    scaler_path = model_dir / 'feature_scaler.npz'
    model_path = model_dir / 'best_mlp.pth'
    with np.load(scaler_path, allow_pickle=False) as z:
        mean, std = z['mean'], z['std']
        names = z['feature_names'].tolist()
    if (mean.shape != (45,) or std.shape != (45,) or names != feature_names
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError(f'Unexpected feature scaler in {model_dir}')
    X = ((raw_features - mean) / std).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError(f'Invalid standardized features for {model_dir}')
    model = ActionMLP(input_size=45, num_classes=3)
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()
    with torch.inference_mode():
        p = model(torch.from_numpy(X)).softmax(1).cpu().numpy()
    if p.shape != (len(X), 3) or not np.isfinite(p).all():
        raise ValueError(f'Invalid model outputs for {model_dir}')
    return p


def compute_metrics(truth, p):
    pred = [CLASSES[int(i)] for i in p.argmax(axis=1)]
    matrix = np.zeros((3, 3), dtype=int)
    for gt, pr in zip(truth, pred):
        if gt in CLASSES:
            matrix[CLASSES.index(gt), CLASSES.index(pr)] += 1
    n = int(matrix.sum())
    correct = int(np.trace(matrix))
    rows = []
    for i, name in enumerate(CLASSES):
        support, count, tp = int(matrix[i].sum()), int(matrix[:, i].sum()), int(matrix[i, i])
        rows.append({'class': name, 'support': support, 'predicted': count, 'correct': tp,
                     'precision': tp/count if count else None,
                     'recall': tp/support if support else None,
                     'f1': 2*tp/(support+count) if support+count else None})
    recalls = [r['recall'] for r in rows if r['recall'] is not None]
    metrics = {'reviewed': len(truth), 'eligible': n, 'excluded': len(truth)-n,
               'correct': correct, 'accuracy': correct/n if n else None,
               'balanced_accuracy': sum(recalls)/len(recalls) if recalls else None,
               'classes': rows, 'confusion_matrix': matrix.tolist(),
               'all_window_predictions': {c: pred.count(c) for c in CLASSES}}
    return pred, metrics


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_and_save(out, clips, truth, p_d, p_f, provenance):
    pred_d, d = compute_metrics(truth, p_d)
    pred_f, f = compute_metrics(truth, p_f)
    paired = {'both_correct': 0, 'only_D_correct': 0, 'only_F_correct': 0, 'both_wrong': 0}
    details = []
    for i, (c, gt, a, b) in enumerate(zip(clips, truth, pred_d, pred_f)):
        eligible = gt in CLASSES
        if eligible:
            paired['both_correct' if a == gt and b == gt else 'only_D_correct' if a == gt
                   else 'only_F_correct' if b == gt else 'both_wrong'] += 1
        details.append({'clip_id': c['clip_id'], 'fighter': c['fighter'], 'start_frame': c['start_frame'],
                        'end_frame_exclusive': c['end_frame_exclusive'], 'ground_truth': gt,
                        'included': int(eligible), 'D_prediction': a, 'D_confidence': float(p_d[i].max()),
                        **{f'D_p_{name.lower()}': float(p_d[i, j]) for j, name in enumerate(CLASSES)},
                        'F_prediction': b, 'F_confidence': float(p_f[i].max()),
                        **{f'F_p_{name.lower()}': float(p_f[i, j]) for j, name in enumerate(CLASSES)},
                        'D_correct': int(a == gt) if eligible else '', 'F_correct': int(b == gt) if eligible else ''})
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'model_comparison_windows.csv', details)
    write_csv(out / 'model_comparison_metrics.csv', [dict(model=name, **r) for name, m in [('D', d), ('F', f)] for r in m['classes']])
    for name, m in [('D', d), ('F', f)]:
        write_csv(out / f'confusion_matrix_{name}.csv', [{'ground_truth': gt, **dict(zip(CLASSES, row))} for gt, row in zip(CLASSES, m['confusion_matrix'])])
    result = {'models': {'D': d, 'F': f}, 'paired_results': paired, 'confusion_matrix_labels': list(CLASSES),
              'provenance': provenance,
              'limitations': 'Same single 8-second sparring clip, overlapping windows, one user reviewer with AI-assisted label discussion and prior exposure to model predictions. Mixed/Other/Unclear and unclassified frames are not scored. Diagnostic comparison only; not a new independent test or proof of generalization.'}
    (out / 'comparison_summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('\n===== MATCH_01 MODEL D vs F =====')
    print(f'Reviewed: {d["reviewed"]} | Eligible: {d["eligible"]} | Excluded: {d["excluded"]}')
    for name, m in [('D', d), ('F', f)]:
        print(f'Model {name}: {m["correct"]}/{m["eligible"]} ({m["accuracy"]:.1%})')
        for r in m['classes']:
            rec = 'N/A' if r['recall'] is None else f'{r["recall"]:.1%}'
            print(f'  {r["class"]:8s} recall: {rec} ({r["correct"]}/{r["support"]})')
    print('Paired results:', paired)
    print('Saved:', out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction-dir', type=Path, default=DEFAULT_PRED)
    parser.add_argument('--review-dir', type=Path, default=DEFAULT_REVIEW)
    parser.add_argument('--d-dir', type=Path, default=ROOT / 'checkpoints/body_features',
                        help='Directory containing the original experiment D checkpoint and its own feature scaler.')
    parser.add_argument('--saved-data-only', action='store_true', help='Compare models using the existing reviewed labels without the preview video')
    args = parser.parse_args()
    d_dir = args.d_dir.resolve()
    f_dir = ROOT / 'checkpoints/extra_attack'
    for name, path in [('D', d_dir), ('F', f_dir)]:
        if not all((path / f).is_file() for f in ('best_mlp.pth', 'feature_scaler.npz')):
            print(f'Model {name} checkpoint/scaler not found in {path}')
            print('Checkpoint folders with a feature scaler:')
            for q in sorted((ROOT / 'checkpoints').rglob('feature_scaler.npz')):
                print(' ', q.parent)
            raise SystemExit('For D, pass --d-dir with the original experiment D folder. Do not substitute another model.')
    if d_dir == f_dir.resolve() or sha(d_dir / 'best_mlp.pth') == sha(f_dir / 'best_mlp.pth'):
        raise ValueError('D and F checkpoints must be distinct.')
    import torch
    from p1_2_post_processing import nominal_fps, resample_motion
    from p3_train_mlp import ActionMLP
    from p3_train_body_features import make_features, FEATURE_NAMES
    for folder in ('dataset', 'dataset_extra_attack'):
        labels = json.loads((ROOT / 'data' / folder / 'labels.json').read_text(encoding='utf-8'))
        if labels != p6.LABEL_MAP:
            raise ValueError(f'Label mapping mismatch: {folder}')
    clips, truth, X, saved_f, fingerprint = prepare_windows(args.prediction_dir.resolve(), args.review_dir.resolve(), nominal_fps, resample_motion, args.saved_data_only)
    raw_features = np.asarray(make_features(X))
    feature_names = [f'{s}_{n}' for s in ('mean', 'std', 'p90') for n in FEATURE_NAMES]
    if raw_features.shape != (len(X), 45) or not np.isfinite(raw_features).all():
        raise ValueError('Invalid body features.')
    p_f = load_probabilities(f_dir, raw_features, feature_names, torch, ActionMLP)
    max_diff = float(np.max(np.abs(p_f-saved_f)))
    if not np.allclose(p_f, saved_f, atol=1e-5, rtol=1e-4) or not np.array_equal(p_f.argmax(axis=1), saved_f.argmax(axis=1)):
        raise ValueError(f'F predictions do not reproduce P6 (max probability difference {max_diff:.6g}). Check model/scaler and scripts.')
    print(f'F reproduced on {len(X)} windows; max probability difference: {max_diff:.6g}')
    p_d = load_probabilities(d_dir, raw_features, feature_names, torch, ActionMLP)
    out = ROOT / 'results/match_validation' / ('compare_D_F_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    provenance = {'inputs': fingerprint, 'manual_labels_sha256': sha(args.review_dir / 'manual_labels.csv'),
                  'D_checkpoint': str(d_dir / 'best_mlp.pth'), 'D_checkpoint_sha256': sha(d_dir / 'best_mlp.pth'),
                  'D_scaler_sha256': sha(d_dir / 'feature_scaler.npz'),
                  'F_checkpoint_sha256': sha(f_dir / 'best_mlp.pth'), 'F_scaler_sha256': sha(f_dir / 'feature_scaler.npz'),
                  'F_reproduction_max_abs_difference': max_diff,
                  'preview_video_hash_reverified': (args.prediction_dir.resolve().parent / 'tracking_review.mp4').is_file()}
    compare_and_save(out, clips, truth, p_d, p_f, provenance)


if __name__ == '__main__':
    main()