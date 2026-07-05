from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
import zarr
from PIL import Image
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / 'figs_v0_data'
OUT_DIR = DATA_DIR
PAPER_FIGS = Path('/path/to/writing_tmm/figs')
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
CALIB_YAML = '/path/to/calibration_results/calibration_results0428.yaml'
RAW_RGB_DIR = '/path/to/carotid_data/carotid/data/20260428_102409_ok_qxx/rgb'
FX, FY, CX, CY = (608.65, 609.16, 325.77, 240.07)
PHASES_REP = [(40, 'locate'), (125, 'slide'), (210, 'rotate')]
PHASE_COLOR = {'locate': '#dba752', 'slide': '#5fa1d4', 'rotate': '#5db968'}

def load_T_cam_base() -> np.ndarray:
    with open(CALIB_YAML, 'r') as f:
        cfg = yaml.safe_load(f)
    T_bc = np.array(cfg['T_base_cam']['matrix'], dtype=np.float64)
    return np.linalg.inv(T_bc)

def to_cam(pts_base: np.ndarray, T_cb: np.ndarray) -> np.ndarray:
    homo = np.concatenate([pts_base, np.ones((len(pts_base), 1))], axis=1)
    return (T_cb @ homo.T).T[:, :3]

def project_to_rgb(pts_cam: np.ndarray):
    z = pts_cam[:, 2]
    valid = z > 0.05
    u = FX * pts_cam[:, 0] / np.maximum(z, 1e-06) + CX
    v = FY * pts_cam[:, 1] / np.maximum(z, 1e-06) + CY
    in_img = (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
    return (u, v, valid & in_img)

def percentile_clip(x, lo=0, hi=99):
    a, b = (np.percentile(x, lo), np.percentile(x, hi))
    if b <= a:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - a) / (b - a), 0, 1).astype(np.float32)

def load_raw_rgb(frame_idx):
    p = Path(RAW_RGB_DIR) / f'{frame_idx}.png'
    if p.exists():
        return np.array(Image.open(p).convert('RGB'))
    return None

def crop_around_points(rgb, u, v, margin=20):
    if len(u) == 0:
        return (rgb, (0, 0))
    u_lo = max(0, int(u.min()) - margin)
    v_lo = max(0, int(v.min()) - margin)
    u_hi = min(rgb.shape[1], int(u.max()) + margin)
    v_hi = min(rgb.shape[0], int(v.max()) + margin)
    return (rgb[v_lo:v_hi, u_lo:u_hi], (u_lo, v_lo))

def main():
    pc_sal = np.load(DATA_DIR / '50_saliency_pc.npy')
    z = zarr.open(VAL_ZARR, 'r')
    pcs = z['data/point_cloud'][:]
    states = z['data/state'][:]
    T_cb = load_T_cam_base()
    fig, axes = plt.subplots(1, len(PHASES_REP), figsize=(3.4 * len(PHASES_REP), 3.4))
    sc = None
    for k, (frame_idx, phase) in enumerate(PHASES_REP):
        rgb = load_raw_rgb(frame_idx)
        if rgb is None:
            print(f'warn: raw RGB not found for frame {frame_idx}, skipping')
            continue
        pc_base = pcs[frame_idx, :, :3]
        pc_cam = to_cam(pc_base, T_cb)
        u, v, mask = project_to_rgb(pc_cam)
        win_idx = np.clip(frame_idx - 1, 0, pc_sal.shape[0] - 1)
        sal = pc_sal[win_idx]
        sal_n = percentile_clip(sal, 0, 99)
        rgb_crop, (u0, v0) = crop_around_points(rgb, u[mask], v[mask], margin=25)
        ax = axes[k]
        ax.imshow(rgb_crop, alpha=0.55)
        sal_kept = sal_n[mask]
        u_c = u[mask] - u0
        v_c = v[mask] - v0
        keep = sal_kept >= 0.3
        sizes = 6 + 60 * sal_kept[keep] ** 1.2
        alphas = 0.35 + 0.6 * sal_kept[keep]
        sc = ax.scatter(u_c[keep], v_c[keep], c=sal_kept[keep], cmap='inferno', s=sizes, vmin=0.3, vmax=1.0, alpha=alphas, edgecolor='white', linewidths=0.2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.02, 0.97, f'{phase}\nframe {frame_idx}', transform=ax.transAxes, ha='left', va='top', fontsize=8, color=PHASE_COLOR[phase], fontweight='bold', bbox=dict(facecolor='white', edgecolor=PHASE_COLOR[phase], alpha=0.85, pad=2, lw=0.8))
        for sp in ax.spines.values():
            sp.set_visible(False)
    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.025, pad=0.015, location='right')
        cbar.set_label('normalised PC saliency', fontsize=8)
        cbar.ax.tick_params(labelsize=7, length=0)
        cbar.outline.set_linewidth(0.3)
    fig.suptitle('PC saliency projected onto raw RGB (cam-frame pin-hole projection)', fontsize=10, y=1.02)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        out_path = OUT_DIR / f'55_saliency_on_rgb.{ext}'
        fig.savefig(out_path, bbox_inches='tight', dpi=300 if ext == 'png' else None)
        paper_path = PAPER_FIGS / f'saliency_on_rgb.{ext}'
        fig.savefig(paper_path, bbox_inches='tight', dpi=300 if ext == 'png' else None)
    plt.close(fig)
    print(f'Wrote {OUT_DIR}/55_saliency_on_rgb.{{png,pdf}}')
    print(f'Wrote {PAPER_FIGS}/saliency_on_rgb.{{png,pdf}}')
if __name__ == '__main__':
    main()
