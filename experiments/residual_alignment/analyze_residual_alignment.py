#!/usr/bin/env python3
"""Analyze paired flow-matching residual predictions exported as .npz shards.

Required each .npz: v_base, v_target, delta_v, each shaped [B,H,D].
Optional: valid_mask [B,H,D] or [B,H] or [D], flow_time [B] or [B,1],
          episode_id [B], task_id [B].

This script NEVER runs the model or assumes a checkpoint was evaluated.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_shard(path, action_dim=None):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    required = ('v_base', 'v_target', 'delta_v')
    for key in required:
        if key not in arrays:
            raise ValueError(f'{path}: missing {key}')
    v, target, delta = (np.asarray(arrays[k], dtype=np.float64) for k in required)
    if v.ndim != 3 or v.shape != target.shape or v.shape != delta.shape:
        raise ValueError(f'{path}: velocity arrays must have the same [B,H,D] shape')
    b, h, d = v.shape
    if not all(np.isfinite(x).all() for x in (v, target, delta)):
        raise ValueError(f'{path}: non-finite input found')
    mask = np.ones((b, h, d), dtype=bool)
    if action_dim is not None:
        if not 1 <= action_dim <= d:
            raise ValueError('invalid --action-dim')
        mask[:, :, action_dim:] = False
    if 'valid_mask' in arrays:
        raw = np.asarray(arrays['valid_mask']).astype(bool)
        if raw.shape == (d,):
            raw = raw[None, None, :]
        elif raw.shape == (b, h):
            raw = raw[:, :, None]
        elif raw.shape != (b, h, d):
            raise ValueError(f'{path}: valid_mask shape {raw.shape} unsupported')
        mask &= np.broadcast_to(raw, mask.shape)
    if np.any(mask.sum(axis=(1, 2)) == 0):
        raise ValueError(f'{path}: at least one sample has no valid action dimensions')
    time = np.asarray(arrays.get('flow_time', np.full(b, np.nan)), dtype=float).reshape(-1)
    if len(time) != b:
        raise ValueError(f'{path}: flow_time should be [B]')
    return v, target, delta, mask, time


def summary(rows):
    def avg(k):
        vals = np.array([r[k] for r in rows], dtype=float)
        return float(np.nanmean(vals)) if np.isfinite(vals).any() else None
    return {
        'n_samples': len(rows),
        'mean_alignment': avg('alignment'),
        'median_alignment': float(np.nanmedian([r['alignment'] for r in rows])) if any(np.isfinite(r['alignment']) for r in rows) else None,
        'positive_alignment_fraction': avg('positive_alignment'),
        'improved_fraction': avg('improved'),
        'mean_base_mse': avg('base_mse'),
        'mean_final_mse': avg('final_mse'),
        'mean_error_reduction': avg('error_reduction'),
        'mean_residual_rms': avg('residual_rms'),
        'zero_residual_fraction': avg('zero_residual'),
        'undefined_alignment_count': sum(not np.isfinite(r['alignment']) for r in rows),
    }


def make_plots(rows, out_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed; CSV/JSON were saved, skipping plots')
        return
    alignment = np.array([r['alignment'] for r in rows])
    reduction = np.array([r['error_reduction'] for r in rows])
    residual = np.array([r['residual_rms'] for r in rows])
    times = np.array([r['flow_time'] for r in rows])
    fig, ax = plt.subplots(figsize=(7, 4))
    vals = alignment[np.isfinite(alignment)]
    if len(vals):
        ax.hist(vals, bins=30)
    ax.axvline(0, linestyle='--', color='gray')
    ax.set(xlabel='Cosine alignment', ylabel='Samples', title='Residual correction alignment')
    fig.tight_layout(); fig.savefig(out_dir / 'alignment_hist.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(residual, reduction, alpha=0.35, s=9)
    ax.axhline(0, linestyle='--', color='gray')
    ax.set(xlabel='Residual RMS', ylabel='MSE reduction (base - corrected)', title='Correction magnitude vs benefit')
    fig.tight_layout(); fig.savefig(out_dir / 'residual_vs_reduction.png', dpi=180); plt.close(fig)
    finite = np.isfinite(times) & np.isfinite(alignment)
    if finite.any():
        edges = np.linspace(0, 1, 11)
        centers, means, counts = [], [], []
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            indices = finite & (times >= lo) & (times <= hi if i == 9 else times < hi)
            if indices.any():
                centers.append((lo+hi)/2)
                means.append(float(alignment[indices].mean()))
                counts.append(int(indices.sum()))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(centers, means, marker='o')
        ax.axhline(0, linestyle='--', color='gray')
        ax.set(xlabel='Flow timestep', ylabel='Mean cosine alignment', title='Alignment by flow timestep', xlim=(0,1), ylim=(-1,1))
        fig.tight_layout(); fig.savefig(out_dir / 'alignment_by_time.png', dpi=180); plt.close(fig)
        with (out_dir / 'time_bins.csv').open('w', newline='') as f:
            writer=csv.writer(f); writer.writerow(['time_center','mean_alignment','count'])
            writer.writerows(zip(centers,means,counts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=Path, required=True, help='Folder containing evaluation .npz shards')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--action-dim', type=int, help='Number of valid action dimensions; masks padded trailing dims')
    parser.add_argument('--eps', type=float, default=1e-12)
    args = parser.parse_args()
    paths = sorted(args.input_dir.glob('*.npz'))
    if not paths:
        raise SystemExit('No .npz files found in input directory')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        base, target, delta, mask, times = read_shard(path, args.action_dim)
        e = (target - base) * mask
        c = delta * mask
        dims = mask.sum(axis=(1, 2))
        dot = (e * c).sum(axis=(1, 2))
        en = np.sqrt((e**2).sum(axis=(1, 2)))
        cn = np.sqrt((c**2).sum(axis=(1, 2)))
        defined = (en > args.eps) & (cn > args.eps)
        cosine = np.full(len(en), np.nan)
        cosine[defined] = dot[defined] / (en[defined] * cn[defined])
        base_mse = ((e ** 2).sum(axis=(1, 2)) / dims)
        final_mse = (((e-c)**2).sum(axis=(1, 2)) / dims)
        for i in range(len(en)):
            reduction = float(base_mse[i] - final_mse[i])
            rows.append({
                'shard': path.name, 'sample_index': i, 'flow_time': float(times[i]),
                'alignment': float(cosine[i]), 'positive_alignment': float(cosine[i] > 0) if defined[i] else float('nan'),
                'base_mse': float(base_mse[i]), 'final_mse': float(final_mse[i]),
                'error_reduction': reduction, 'improved': int(reduction > 0),
                'residual_rms': float(np.sqrt((c[i]**2).sum()/dims[i])),
                'zero_residual': int(cn[i] <= args.eps),
            })
    with (args.output_dir / 'per_sample.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = summary(rows)
    (args.output_dir / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    make_plots(rows, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
