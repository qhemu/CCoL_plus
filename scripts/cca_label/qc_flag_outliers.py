from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import zarr
HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / 'inference_output'
SIDECARS = [('demo', DEFAULT_OUT / 'cca_masks_demo.zarr', '/path/to/carotid_data/carotid_demo.zarr'), ('val', DEFAULT_OUT / 'cca_masks_val.zarr', '/path/to/carotid_data/carotid_val.zarr')]
FLAG_OK, FLAG_SUSPECT, FLAG_BAD = (0, 1, 2)
FLAG_NAME = {0: 'OK', 1: 'suspect', 2: 'bad'}
SPECKLE_AREA = 30

def largest_component_mask(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    if m.sum() == 0:
        return mask.copy()
    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n_lab <= 1:
        return mask.copy()
    fg_areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(fg_areas))
    return labels == best

def shape_metrics(mask: np.ndarray) -> dict:
    m = mask.astype(np.uint8)
    px = int(m.sum())
    if px == 0:
        return {'mask_px': 0, 'n_comp': 0, 'n_comp_raw': 0, 'lcf': 0.0, 'compactness': 0.0, 'convexity': 0.0}
    n_lab, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    fg_areas = stats[1:, cv2.CC_STAT_AREA] if n_lab > 1 else np.array([px])
    n_comp_raw = int(len(fg_areas))
    fg_areas_kept = fg_areas[fg_areas >= SPECKLE_AREA]
    n_comp = int(max(1, len(fg_areas_kept)))
    largest = int(fg_areas.max()) if len(fg_areas) else 0
    meaningful_total = int(fg_areas_kept.sum()) if len(fg_areas_kept) else px
    lcf = largest / meaningful_total if meaningful_total > 0 else 0.0
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {'mask_px': px, 'n_comp': n_comp, 'n_comp_raw': n_comp_raw, 'lcf': lcf, 'compactness': 0.0, 'convexity': 0.0}
    largest_contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest_contour))
    perim = float(cv2.arcLength(largest_contour, closed=True))
    compactness = 4 * np.pi * area / perim ** 2 if perim > 1e-06 else 0.0
    hull = cv2.convexHull(largest_contour)
    hull_area = float(cv2.contourArea(hull))
    convexity = area / hull_area if hull_area > 1e-06 else 0.0
    return {'mask_px': px, 'n_comp': n_comp, 'n_comp_raw': n_comp_raw, 'lcf': float(lcf), 'compactness': float(compactness), 'convexity': float(convexity)}

def temporal_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = int(np.logical_and(mask_a, mask_b).sum())
    union = int(np.logical_or(mask_a, mask_b).sum())
    return float(inter / union) if union > 0 else 0.0

def classify(metrics: dict, temp_iou: float | None) -> tuple[int, str]:
    px = metrics['mask_px']
    nc = metrics['n_comp']
    lcf = metrics['lcf']
    cmpt = metrics['compactness']
    conv = metrics['convexity']
    if px == 0:
        return (FLAG_BAD, 'empty')
    if cmpt < 0.35 and conv < 0.85:
        return (FLAG_BAD, f'spiky_c{cmpt:.2f}_v{conv:.2f}')
    if nc >= 4:
        return (FLAG_BAD, f'multi_blob_n{nc}')
    if lcf < 0.65:
        return (FLAG_BAD, f'fragmented_lcf{lcf:.2f}')
    if px > 18000:
        return (FLAG_BAD, f'huge_{px}px')
    reasons = []
    if cmpt < 0.55 and conv < 0.92:
        reasons.append(f'irregular_c{cmpt:.2f}_v{conv:.2f}')
    if nc >= 2:
        reasons.append(f'multi_n{nc}')
    if lcf < 0.92:
        reasons.append(f'lcf{lcf:.2f}')
    if px < 200:
        reasons.append(f'tiny{px}')
    if px > 11000:
        reasons.append(f'big{px}')
    if temp_iou is not None and temp_iou < 0.2:
        reasons.append(f'tempjump{temp_iou:.2f}')
    if reasons:
        return (FLAG_SUSPECT, ';'.join(reasons))
    return (FLAG_OK, '')

def process_one(source: str, sidecar_path: Path, src_path: str, out_dir: Path, max_render: int=24) -> dict:
    print(f'\n=== {source}: {sidecar_path}')
    side = zarr.open(str(sidecar_path), mode='a')
    masks = side['data/mask']
    iou_pred = side['data/iou_pred'][:]
    n = masks.shape[0]
    ends = np.array(side['meta/episode_ends'][:], dtype=np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    for k in ('data/quality_flag', 'data/quality_reason', 'data/mask_clean', 'data/mask_clean_px'):
        if k in side:
            del side[k]
    side.create_dataset('data/quality_flag', shape=(n,), chunks=(500,), dtype='uint8')
    side.create_dataset('data/quality_reason', shape=(n,), chunks=(500,), dtype='<U64')
    side.create_dataset('data/mask_clean', shape=masks.shape, chunks=masks.chunks, dtype='bool')
    side.create_dataset('data/mask_clean_px', shape=(n,), chunks=(500,), dtype='int32')
    flags = np.zeros(n, dtype=np.uint8)
    reasons = np.array([''] * n, dtype='<U64')
    metric_rows = []
    prev_mask = None
    prev_ep = -1
    for i in range(n):
        ep = int(np.searchsorted(ends, i, side='right'))
        if ep != prev_ep:
            prev_mask = None
            prev_ep = ep
        m = masks[i]
        met = shape_metrics(m)
        m_clean = largest_component_mask(m)
        ti = temporal_iou(prev_mask, m) if prev_mask is not None else None
        flag, reason = classify(met, ti)
        flags[i] = flag
        reasons[i] = reason[:64]
        side['data/mask_clean'][i] = m_clean
        side['data/mask_clean_px'][i] = int(m_clean.sum())
        metric_rows.append({'i': i, 'ep': ep, 'iou_pred': float(iou_pred[i]), 'temp_iou': ti, 'flag': int(flag), 'reason': reason, **met})
        prev_mask = m
    side['data/quality_flag'][:] = flags
    side['data/quality_reason'][:] = reasons
    n_ok = int((flags == FLAG_OK).sum())
    n_susp = int((flags == FLAG_SUSPECT).sum())
    n_bad = int((flags == FLAG_BAD).sum())
    print(f'  total {n}  OK {n_ok} ({100 * n_ok / n:.1f}%)  suspect {n_susp} ({100 * n_susp / n:.1f}%)  bad {n_bad} ({100 * n_bad / n:.1f}%)')
    print(f'  per-ep: ', end='')
    for ep_id in range(len(ends)):
        s, e = (starts[ep_id], ends[ep_id])
        ep_flags = flags[s:e]
        nok = (ep_flags == FLAG_OK).sum()
        nsp = (ep_flags == FLAG_SUSPECT).sum()
        nbd = (ep_flags == FLAG_BAD).sum()
        print(f'ep{ep_id}: OK {nok}/sus {nsp}/bad {nbd}  ', end='')
    print()
    reason_counts = defaultdict(int)
    for f, r in zip(flags, reasons):
        if f != FLAG_OK and r:
            primary = r.split(';')[0].split('_')[0]
            reason_counts[int(f), primary] += 1
    top = sorted(reason_counts.items(), key=lambda x: -x[1])[:8]
    print(f'  top reasons:')
    for (f, r), c in top:
        print(f'    {FLAG_NAME[f]:7s} {r:15s} {c}')
    bad_idx = np.where(flags == FLAG_BAD)[0]
    sus_idx = np.where(flags == FLAG_SUSPECT)[0]
    n_bad_render = min(len(bad_idx), max_render)
    if n_bad_render > 0:
        render_grid(src_path, masks, bad_idx[:n_bad_render], reasons, iou_pred, out_dir / f'qc_bad_{source}.png', title=f'BAD frames ({source}) — {len(bad_idx)} total, showing first {n_bad_render}')
    if len(sus_idx) > 0:
        rng = np.random.default_rng(0)
        sample_sus = rng.choice(sus_idx, size=min(len(sus_idx), max_render), replace=False)
        sample_sus.sort()
        render_grid(src_path, masks, sample_sus, reasons, iou_pred, out_dir / f'qc_suspect_{source}.png', title=f'SUSPECT samples ({source}) — {len(sus_idx)} total, showing {len(sample_sus)}')
    return {'source': source, 'n': int(n), 'n_ok': n_ok, 'n_suspect': n_susp, 'n_bad': n_bad, 'frac_ok': n_ok / n, 'frac_suspect': n_susp / n, 'frac_bad': n_bad / n, 'metric_rows': metric_rows}

def render_grid(src_path: str, masks_zarr, idx_list: np.ndarray, reasons: np.ndarray, iou_pred: np.ndarray, out_png: Path, title: str, ncols: int=6) -> None:
    src = zarr.open(src_path, 'r')
    us = src['data/us_img']
    n = len(idx_list)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.5 * ncols, 2.5 * nrows))
    if nrows == 1:
        axes = axes[None, :]
    axes = axes.flatten()
    for k, i in enumerate(idx_list):
        ax = axes[k]
        img = us[int(i)]
        m = masks_zarr[int(i)]
        ax.imshow(img)
        if m.any():
            rgba = np.zeros((*m.shape, 4), dtype=np.float32)
            rgba[m] = [0.95, 0.3, 0.3, 0.45]
            ax.imshow(rgba)
            ax.contour(m.astype(np.uint8), levels=[0.5], colors=[(0.95, 0.3, 0.3)], linewidths=1.0)
        reason_short = reasons[int(i)].split(';')[0][:24]
        ax.set_title(f'f{int(i)}  iou={iou_pred[int(i)]:.2f}\n{reason_short}', fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
    for k in range(n, len(axes)):
        axes[k].axis('off')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f'  → {out_png.name}')

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--max_render', type=int, default=24)
    ap.add_argument('--sidecar', action='append', default=None, help='Override as label:sidecar_zarr:src_zarr (repeatable). Default: built-in v0 demo+val sidecars.')
    args = ap.parse_args()
    sidecars = SIDECARS
    if args.sidecar:
        sidecars = []
        for s in args.sidecar:
            parts = s.split(':')
            if len(parts) != 3:
                raise SystemExit(f'--sidecar must be label:sidecar_zarr:src_zarr, got {s!r}')
            sidecars.append((parts[0], Path(parts[1]), parts[2]))
        print(f'[sidecar] overridden -> {sidecars}')
    summaries = []
    for source, sidecar, src_path in sidecars:
        if not sidecar.exists():
            print(f'[skip] {sidecar} not found')
            continue
        s = process_one(source, sidecar, src_path, args.out_dir, max_render=args.max_render)
        summaries.append({k: v for k, v in s.items() if k != 'metric_rows'})
    report = {'summaries': summaries, 'overall': {'n': sum((s['n'] for s in summaries)), 'n_ok': sum((s['n_ok'] for s in summaries)), 'n_suspect': sum((s['n_suspect'] for s in summaries)), 'n_bad': sum((s['n_bad'] for s in summaries))}, 'thresholds': {'bad': {'empty': 'mask_px == 0', 'spiky': 'compactness < 0.35 AND convexity < 0.85', 'multi_blob': 'n_components >= 4', 'fragmented': 'largest_component_frac < 0.65', 'huge': 'mask_px > 18000'}, 'suspect': {'irregular': 'compactness < 0.55 AND convexity < 0.92', 'multi': 'n_components >= 2', 'lcf': 'largest_component_frac < 0.92', 'tiny': 'mask_px < 200', 'big': 'mask_px > 11000', 'tempjump': 'temporal_iou < 0.20'}}}
    o = report['overall']
    print('\n========== overall ==========')
    print(f"  total: {o['n']}")
    print(f"    OK       {o['n_ok']:5d}  ({100 * o['n_ok'] / o['n']:5.1f} %)")
    print(f"    suspect  {o['n_suspect']:5d}  ({100 * o['n_suspect'] / o['n']:5.1f} %)")
    print(f"    bad      {o['n_bad']:5d}  ({100 * o['n_bad'] / o['n']:5.1f} %)")
    with (args.out_dir / 'qc_report.json').open('w') as f:
        json.dump(report, f, indent=2)
    print(f"\n  → {args.out_dir / 'qc_report.json'}")
if __name__ == '__main__':
    main()
