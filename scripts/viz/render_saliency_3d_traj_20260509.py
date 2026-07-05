from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from mpl_toolkits.mplot3d import Axes3D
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

def percentile_clip(x: np.ndarray, p_lo: float=5, p_hi: float=99) -> np.ndarray:
    lo = np.percentile(x, p_lo)
    hi = np.percentile(x, p_hi)
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0, 1).astype(np.float32)

def viz_xyz(xyz: np.ndarray) -> np.ndarray:
    return np.stack([xyz[..., 0], xyz[..., 2], -xyz[..., 1]], axis=-1)

def phase_of(frame_idx: int) -> str:
    for s, e, name in PHASES:
        if s <= frame_idx < e:
            return name
    return PHASES[-1][2]

def render_panel_2d(ax, pc_xyz: np.ndarray, sal: np.ndarray, ee_traj: np.ndarray, current_frame: int, phase: str, plane: str='xy', T_cb: np.ndarray | None=None, xlim=None, ylim=None) -> None:
    sal_n = percentile_clip(sal, 5, 99)
    if plane == 'cam':
        pc_v = to_cam(pc_xyz, T_cb)
        pc_v = np.stack([pc_v[:, 0], -pc_v[:, 1], pc_v[:, 2]], axis=-1)
        ee_cam = to_cam(ee_traj, T_cb)
        ee_v = np.stack([ee_cam[:, 0], -ee_cam[:, 1], ee_cam[:, 2]], axis=-1)
        ix, iy = (0, 1)
        xlab, ylab = ('$x_\\text{cam}$', '$-y_\\text{cam}$')
    else:
        pc_v = viz_xyz(pc_xyz)
        ee_v = viz_xyz(ee_traj)
        if plane == 'xy':
            ix, iy = (0, 1)
            xlab, ylab = ('x', 'z')
        elif plane == 'xz':
            ix, iy = (0, 2)
            xlab, ylab = ('x', '-y')
        else:
            ix, iy = (1, 2)
            xlab, ylab = ('z', '-y')
    inactive = sal_n < 0.05
    active = ~inactive
    ax.scatter(pc_v[inactive, ix], pc_v[inactive, iy], s=4, c='#888888', alpha=0.55, linewidths=0)
    if active.any():
        ax.scatter(pc_v[active, ix], pc_v[active, iy], s=24, c=sal_n[active], cmap='hot', vmin=0, vmax=1, alpha=0.95, linewidths=0.4, edgecolor='black')
    for s, e, name in PHASES:
        end = min(e, current_frame + 1)
        if s >= end:
            continue
        seg = ee_v[s:end]
        ax.plot(seg[:, ix], seg[:, iy], color=PHASE_COLOR[name], lw=2.6, alpha=0.95, zorder=4)
    cur = ee_v[current_frame]
    ax.scatter([cur[ix]], [cur[iy]], s=180, marker='o', c=PHASE_COLOR[phase], edgecolor='black', linewidths=1.6, zorder=10)
    ax.set_xlabel(xlab, fontsize=8)
    ax.set_ylabel(ylab, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_aspect('equal')

def main() -> None:
    pc_sal = np.load(DATA_DIR / '50_saliency_pc.npy')
    z = zarr.open(VAL_ZARR, 'r')
    pcs = z['data/point_cloud'][:]
    states = z['data/state'][:]
    ee_traj = states[:, :3]
    T_cb = load_T_cam_base()
    pad = 0.02
    all_pc_v = []
    for fi, _ in FRAMES:
        all_pc_v.append(viz_xyz(pcs[fi, :, :3]))
    all_pc_v = np.concatenate(all_pc_v, axis=0)
    x_lim_b = (all_pc_v[:, 0].min() - pad, all_pc_v[:, 0].max() + pad)
    z_lim_b = (all_pc_v[:, 1].min() - pad, all_pc_v[:, 1].max() + pad)
    my_lim_b = (all_pc_v[:, 2].min() - pad, all_pc_v[:, 2].max() + pad)
    all_pc_cam = np.concatenate([to_cam(pcs[fi, :, :3], T_cb) for fi, _ in FRAMES], axis=0)
    x_lim_c = (all_pc_cam[:, 0].min() - pad, all_pc_cam[:, 0].max() + pad)
    y_lim_c = (-all_pc_cam[:, 1].max() - pad, -all_pc_cam[:, 1].min() + pad)
    fig, axes = plt.subplots(3, len(FRAMES), figsize=(3.0 * len(FRAMES), 9.0))
    for k, (frame_idx, phase) in enumerate(FRAMES):
        if frame_idx >= pc_sal.shape[0]:
            print(f'[skip] frame {frame_idx}')
            continue
        pc_xyz = pcs[frame_idx, :, :3]
        sal = pc_sal[frame_idx]
        render_panel_2d(axes[0, k], pc_xyz, sal, ee_traj, frame_idx, phase, plane='xy', xlim=x_lim_b, ylim=z_lim_b)
        render_panel_2d(axes[1, k], pc_xyz, sal, ee_traj, frame_idx, phase, plane='xz', xlim=x_lim_b, ylim=my_lim_b)
        render_panel_2d(axes[2, k], pc_xyz, sal, ee_traj, frame_idx, phase, plane='cam', T_cb=T_cb, xlim=x_lim_c, ylim=y_lim_c)
    legend_handles = [plt.Line2D([0], [0], color=PHASE_COLOR[p], lw=2, label=p) for p in PHASE_COLOR]
    legend_handles.append(plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='gold', markeredgecolor='black', markersize=10, label='current EE position'))
    fig.legend(handles=legend_handles, loc='lower center', ncol=4, fontsize=10, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.06)
    for ext in ('png', 'pdf'):
        out = DATA_DIR / f'52_saliency_3d_traj.{ext}'
        fig.savefig(out, dpi=140, bbox_inches='tight')
        print(f'saved: {out}')
if __name__ == '__main__':
    main()
