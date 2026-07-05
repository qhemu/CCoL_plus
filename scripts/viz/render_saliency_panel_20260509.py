from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np
import yaml
import zarr
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / 'figs_v0_data'
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
PHASES = [(0, 80, 'locate'), (80, 170, 'slide'), (170, 250, 'rotate')]
PHASE_COLOR = {'locate': '#dba752', 'slide': '#5fa1d4', 'rotate': '#5db968'}
CALIB_YAML = '/path/to/calibration_results/calibration_results0428.yaml'

def load_T_cam_base() -> np.ndarray:
    with open(CALIB_YAML, 'r') as f:
        cfg = yaml.safe_load(f)
    return np.linalg.inv(np.array(cfg['T_base_cam']['matrix'], dtype=np.float64))

def to_cam(pts_base: np.ndarray, T_cb: np.ndarray) -> np.ndarray:
    homo = np.concatenate([pts_base, np.ones((len(pts_base), 1))], axis=1)
    return (T_cb @ homo.T).T[:, :3]
FRAMES = [(30, 'locate'), (100, 'slide'), (170, 'rotate'), (220, 'rotate')]

def normalize_clip(x: np.ndarray, p_lo: float=5, p_hi: float=99) -> np.ndarray:
    lo = np.percentile(x, p_lo)
    hi = np.percentile(x, p_hi)
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    out = np.clip((x - lo) / (hi - lo), 0, 1)
    return out.astype(np.float32)

def render_us_overlay(ax, us_img: np.ndarray, sal: np.ndarray) -> None:
    sal_n = normalize_clip(sal, 5, 99)
    ax.imshow(us_img)
    cmap = plt.get_cmap('hot')
    rgba = cmap(sal_n)
    rgba[..., 3] = sal_n * 0.65
    ax.imshow(rgba)
    ax.set_xticks([])
    ax.set_yticks([])

def render_pc_base(ax, pc_xyz_rgb: np.ndarray, sal: np.ndarray) -> None:
    sal_n = normalize_clip(sal, 5, 99)
    x = pc_xyz_rgb[:, 0]
    y = pc_xyz_rgb[:, 1]
    px, py = (x, -y)
    inactive = sal_n < 0.001
    ax.scatter(px[inactive], py[inactive], s=4, c='#cccccc', alpha=0.3, linewidths=0, zorder=1)
    active = ~inactive
    if active.any():
        ax.scatter(px[active], py[active], s=12, c=sal_n[active], cmap='hot', vmin=0, vmax=1, alpha=0.92, linewidths=0, zorder=3)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])

def render_pc_cam(ax, pc_xyz: np.ndarray, sal: np.ndarray, ee_traj: np.ndarray, current_frame: int, phase: str, T_cb: np.ndarray, xlim, ylim) -> None:
    sal_n = normalize_clip(sal, 0, 99)
    pc_cam = to_cam(pc_xyz, T_cb)
    ee_cam = to_cam(ee_traj, T_cb)
    sizes = 6 + 30 * sal_n
    ax.scatter(pc_cam[:, 0], -pc_cam[:, 1], c=sal_n, s=sizes, cmap='hot', vmin=0, vmax=1, alpha=0.85, linewidths=0)
    ax.plot(ee_cam[:, 0], -ee_cam[:, 1], color='#444', lw=0.6, alpha=0.4, zorder=2)
    s, e, _ = next((p for p in PHASES if p[2] == phase))
    seg = ee_cam[s:current_frame + 1]
    if len(seg) > 1:
        ax.plot(seg[:, 0], -seg[:, 1], color=PHASE_COLOR[phase], lw=2.4, alpha=0.95, zorder=4)
    cur = ee_cam[current_frame]
    ax.scatter([cur[0]], [-cur[1]], s=160, marker='o', c=PHASE_COLOR[phase], edgecolor='black', linewidths=1.4, zorder=10)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])

def main() -> None:
    us_sal = np.load(DATA_DIR / '50_saliency_us.npy')
    pc_sal = np.load(DATA_DIR / '50_saliency_pc.npy')
    z = zarr.open(VAL_ZARR, 'r')
    us_imgs = z['data/us_img']
    pcs = z['data/point_cloud']
    states = z['data/state'][:]
    ee_traj = states[:, :3]
    T_cb = load_T_cam_base()
    all_pc_cam = to_cam(pcs[:, :, :3].reshape(-1, 3), T_cb)
    pad = 0.02
    cam_x_lim = (all_pc_cam[:, 0].min() - pad, all_pc_cam[:, 0].max() + pad)
    cam_y_lim = (-all_pc_cam[:, 1].max() - pad, -all_pc_cam[:, 1].min() + pad)
    n_rows = len(FRAMES)
    fig, axes = plt.subplots(n_rows, 4, figsize=(13, 3.4 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    for r, (frame_idx, phase) in enumerate(FRAMES):
        if frame_idx >= us_sal.shape[0]:
            print(f'[skip] frame {frame_idx} >= n_windows {us_sal.shape[0]}')
            continue
        axes[r, 0].imshow(us_imgs[frame_idx])
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
        render_us_overlay(axes[r, 1], us_imgs[frame_idx], us_sal[frame_idx])
        render_pc_base(axes[r, 2], pcs[frame_idx], pc_sal[frame_idx])
        render_pc_cam(axes[r, 3], pcs[frame_idx, :, :3], pc_sal[frame_idx], ee_traj, frame_idx, phase, T_cb, cam_x_lim, cam_y_lim)
        axes[r, 0].set_ylabel(f'frame {frame_idx}\n({phase})', fontsize=10, color=PHASE_COLOR[phase], fontweight='bold', rotation=90, labelpad=14)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        out = DATA_DIR / f'51_saliency_panel.{ext}'
        fig.savefig(out, dpi=140, bbox_inches='tight')
        print(f'saved: {out}')
if __name__ == '__main__':
    main()
