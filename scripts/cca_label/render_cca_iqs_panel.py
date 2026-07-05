from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import zarr
HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / 'inference_output'
SIDECARS = [('demo', OUT_DIR / 'cca_masks_demo.zarr'), ('val', OUT_DIR / 'cca_masks_val.zarr')]
PHASES = [(0, 83, 'transverse_a', '#a4d4ff'), (83, 166, 'transverse_b', '#bfe3b3'), (166, 250, 'longitudinal', '#ffd4a4')]
IMG_HW = 224

def centroid(mask: np.ndarray) -> tuple[float, float] | None:
    if mask.sum() == 0:
        return None
    ys, xs = np.where(mask)
    return (float(xs.mean()), float(ys.mean()))

def collect_episodes() -> list[dict]:
    eps = []
    for source, sidecar in SIDECARS:
        z = zarr.open(str(sidecar), 'r')
        masks_clean = z['data/mask_clean']
        area = z['data/mask_clean_px'][:]
        flags = z['data/quality_flag'][:]
        ends = np.array(z['meta/episode_ends'][:], dtype=np.int64)
        starts = np.concatenate([[0], ends[:-1]])
        for ep_id in range(len(ends)):
            s, e = (int(starts[ep_id]), int(ends[ep_id]))
            cxs, cys = (np.full(e - s, np.nan), np.full(e - s, np.nan))
            for k in range(e - s):
                c = centroid(masks_clean[s + k])
                if c is not None:
                    cxs[k], cys[k] = c
            eps.append({'label': f'{source}_ep{ep_id}', 'area': area[s:e].astype(np.float32), 'cx': cxs, 'cy': cys, 'flag': flags[s:e]})
    return eps

def shade_phases(ax, max_frames: int) -> None:
    for lo, hi, name, color in PHASES:
        ax.axvspan(lo, min(hi, max_frames), alpha=0.35, color=color, zorder=0)
    ymax = ax.get_ylim()[1]
    for lo, hi, name, _ in PHASES:
        cx = (lo + min(hi, max_frames)) / 2
        ax.text(cx, ymax * 0.96, name.replace('_', ' '), ha='center', va='top', fontsize=8, color='#444444', zorder=1, alpha=0.85)

def main() -> None:
    eps = collect_episodes()
    n_frames = max((len(e['area']) for e in eps))
    cmap = plt.get_cmap('tab10')
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True)
    ax = axes[0]
    for k, e in enumerate(eps):
        x = np.arange(len(e['area']))
        ax.plot(x, e['area'], color=cmap(k % 10), linewidth=1.3, label=e['label'], alpha=0.9)
        bad_idx = np.where(e['flag'] == 2)[0]
        if len(bad_idx):
            ax.scatter(bad_idx, e['area'][bad_idx], color='red', marker='x', s=18, zorder=4, alpha=0.7)
    ax.set_ylabel('CCA mask area (px)', fontsize=10)
    ax.set_title('(A) Automatic CCA-area trace per episode (red × = QC-flagged BAD frame)', fontsize=10)
    ax.legend(fontsize=7, ncol=3, loc='upper right', framealpha=0.9, columnspacing=0.8)
    ax.grid(True, alpha=0.25)
    shade_phases(ax, n_frames)
    ax = axes[1]
    img_center = IMG_HW / 2.0
    for k, e in enumerate(eps):
        offset = np.sqrt((e['cx'] - img_center) ** 2 + (e['cy'] - img_center) ** 2)
        x = np.arange(len(offset))
        ax.plot(x, offset, color=cmap(k % 10), linewidth=1.3, label=e['label'], alpha=0.9)
    ax.set_xlabel('frame index within episode', fontsize=10)
    ax.set_ylabel('centroid offset from\nimage center (px)', fontsize=10)
    ax.set_title('(B) CCA centroid offset from image center (lower = better probe alignment)', fontsize=10)
    ax.grid(True, alpha=0.25)
    shade_phases(ax, n_frames)
    fig.suptitle('Automatic image-quality proxy via fine-tuned SAM2 CCA segmentation (v0 phantom, 1500 frames, 96.1% usable)', fontsize=11)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    for ext in ('png', 'pdf'):
        out = OUT_DIR / f'fig_iqs_v0_demo.{ext}'
        fig.savefig(out, dpi=140, bbox_inches='tight')
        print(f'  saved: {out}')
if __name__ == '__main__':
    main()
