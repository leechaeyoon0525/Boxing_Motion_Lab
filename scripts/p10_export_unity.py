import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / 'results/match_analysis/Match_01_20261203_164021_331173'
TARGET_FPS = 30.0


def contiguous_runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def export(path, fighter, output, raw=False):
    with np.load(path, allow_pickle=False) as f:
        world = np.asarray(f['world'], dtype=np.float32)
        vis = np.asarray(f['visibility'], dtype=np.float32)
        valid = np.asarray(f['valid'], dtype=bool)
        fps = float(f['fps'])
        source = str(f['source'].item())
        names = f['fighters'].tolist()
        frame_index = f['frame_index']
    n = len(world)
    if (world.shape != (n, 2, 33, 3) or vis.shape != (n, 2, 33)
            or valid.shape != (n, 2) or not np.array_equal(frame_index, np.arange(n))):
        raise ValueError('Unexpected tracking data shape or frame indices')
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid source FPS')
    j = names.index('Fighter ' + fighter)
    ok = valid[:, j] & np.isfinite(world[:, j]).all(axis=(1, 2)) & np.isfinite(vis[:, j]).all(axis=1)
    segments = contiguous_runs(ok)
    if not segments:
        raise ValueError('No valid pose segment for Fighter ' + fighter)
    # Keep the longest continuous valid run. Never join across tracking gaps.
    a, b = max(segments, key=lambda pair: pair[1] - pair[0])
    pose = world[a:b, j].copy()
    visibility = vis[a:b, j].copy()
    if fps != TARGET_FPS:
        t = np.arange(len(pose), dtype=np.float64) / fps
        count = int(np.floor(t[-1] * TARGET_FPS + 1e-8)) + 1
        u = np.arange(count, dtype=np.float64) / TARGET_FPS
        pose = np.stack([np.interp(u, t, pose.reshape(-1, 99)[:, k])
                         for k in range(99)], axis=1).reshape(-1, 33, 3).astype(np.float32)
        visibility = np.stack([np.interp(u, t, visibility[:, k])
                               for k in range(33)], axis=1).astype(np.float32)
    if len(pose) < 30:
        raise ValueError('The longest valid segment is shorter than one second at 30 FPS')
    if not raw:
        # Y is already positive upward in the P5 coordinates. Display only.
        floor = np.minimum(pose[:, 31, 1], pose[:, 32, 1])
        pose[:, :, 1] -= floor[:, None]
        pose[:, :, 1] = np.maximum(pose[:, :, 1], 0.0)
    visibility = np.clip(visibility, 0, 1)
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = output.with_suffix('.json')
    if output.exists() or metadata_path.exists():
        raise FileExistsError('Output already exists; choose another --output path')
    with output.open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'landmark', 'x', 'y', 'z', 'visibility'])
        for t, frame in enumerate(pose):
            for k, xyz in enumerate(frame):
                writer.writerow([t, k, *[f'{v:.8f}' for v in xyz], f'{visibility[t,k]:.8f}'])
    metadata = {
        'source': source, 'fighter': names[j], 'input_fps': fps,
        'input_frames': n, 'valid_frames': int(ok.sum()),
        'source_start_frame': a, 'source_end_frame_exclusive': b,
        'output_fps': TARGET_FPS, 'output_frames': len(pose),
        'landmarks': 33, 'rows': len(pose)*33,
        'display_floor_alignment': not raw,
        'note': 'Pelvis-centered estimated 3D pose; no global root trajectory. CSV for visualization only.'
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('===== UNITY MOTION EXPORT =====')
    print(f'{source} | {names[j]} | valid {ok.sum()}/{n}')
    print(f'Source frames: {a}-{b-1} (continuous segment)')
    print(f'Output: {len(pose)} frames / {TARGET_FPS:.0f} FPS / {len(pose)*33} rows')
    print('Saved:', output)
    print('Metadata:', metadata_path)


def main():
    parser = argparse.ArgumentParser(description='Export a continuous valid fighter motion to a Unity CSV.')
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--input', type=Path, help='Optional direct path to fighter_keypoints.npz')
    parser.add_argument('--fighter', choices=['A', 'B'], default='B')
    parser.add_argument('--output', type=Path, help='Output CSV path')
    parser.add_argument('--raw', action='store_true', help='Do not apply display-only floor alignment')
    args = parser.parse_args()
    path = args.input or args.run_dir / 'fighter_keypoints.npz'
    with np.load(path, allow_pickle=False) as f:
        stem = Path(str(f['source'].item())).stem
    name = f'{stem}_Fighter_{args.fighter}_{"raw" if args.raw else "floor"}.csv'
    output = args.output or ROOT / 'data/unity_output' / name
    export(path, args.fighter, output, args.raw)


if __name__ == '__main__':
    main()
