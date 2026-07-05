from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
import zarr
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / 'figs_v0_data'
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
PHASES = [(0, 80, 'locate'), (80, 170, 'slide'), (170, 250, 'rotate')]
PHASE_COLOR = {'locate': '#dba752', 'slide': '#5fa1d4', 'rotate': '#5db968'}
CALIB_YAML = '/path/to/calibration_results/calibration_results0428.yaml'
REP = [(40, 'locate'), (125, 'slide'), (210, 'rotate')]

def load_T_cam_base() -> np.ndarray:
    with open(CALIB_YAML, 'r') as f:
        cfg = yaml.safe_load(f)
    return np.linalg.inv(np.array(cfg['T_base_cam']['matrix'], dtype=np.float64))

def to_cam(pts_base: np.ndarray, T_cb: np.ndarray) -> np.ndarray:
    homo = np.concatenate([pts_base, np.ones((len(pts_base), 1))], axis=1)
    return (T_cb @ homo.T).T[:, :3]

def viz_xyz(xyz: np.ndarray) -> np.ndarray:
    return np.stack([xyz[..., 0], xyz[..., 2], -xyz[..., 1]], axis=-1)

def percentile_clip(x: np.ndarray, p_lo: float=0, p_hi: float=99) -> np.ndarray:
    lo = np.percentile(x, p_lo)
    hi = np.percentile(x, p_hi)
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0, 1).astype(np.float32)

def render(ax, pc_xyz, sal, ee_traj, current_frame, phase, plane, xlim=None, ylim=None, T_cb=None):
    sal_n = percentile_clip(sal, 0, 99)
    if plane == 'cam':
        pc_v = to_cam(pc_xyz, T_cb)
        pc_v = np.stack([pc_v[:, 0], -pc_v[:, 1], pc_v[:, 2]], axis=-1)
        ee_cam = to_cam(ee_traj, T_cb)
        ee_v = np.stack([ee_cam[:, 0], -ee_cam[:, 1], ee_cam[:, 2]], axis=-1)
        ix, iy = (0, 1)
        xl, yl = ('$x_\\text{cam}$  (m)', '$-y_\\text{cam}$  (m)')
    else:
        pc_v = viz_xyz(pc_xyz)
        ee_v = viz_xyz(ee_traj)
        if plane == 'xy':
            ix, iy = (0, 1)
            xl, yl = ('x  (m)', 'z  (m)')
        else:
            ix, iy = (0, 2)
            xl, yl = ('x  (m)', '$-y$  (m)')
    sizes = 6 + 35 * sal_n
    sc = ax.scatter(pc_v[:, ix], pc_v[:, iy], c=sal_n, s=sizes, cmap='hot', vmin=0, vmax=1, alpha=0.85, linewidths=0)
    s, e, _ = next((p for p in PHASES if p[2] == phase))
    seg = ee_v[s:current_frame + 1]
    if len(seg) > 1:
        ax.plot(seg[:, ix], seg[:, iy], color=PHASE_COLOR[phase], lw=3.0, alpha=0.95, zorder=4, label=f'{phase} EE path')
    full = ee_v
    ax.plot(full[:, ix], full[:, iy], color='#444444', lw=0.8, alpha=0.4, zorder=2, label='full scan')
    cur = ee_v[current_frame]
    ax.scatter([cur[ix]], [cur[iy]], s=240, marker='o', c=PHASE_COLOR[phase], edgecolor='black', linewidths=1.8, zorder=10, label=f'frame {current_frame}')
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.set_xlabel(xl, fontsize=9)
    ax.set_ylabel(yl, fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.2)
    return sc

def main() -> None:
    pc_sal = np.load(DATA_DIR / '50_saliency_pc.npy')
    z = zarr.open(VAL_ZARR, 'r')
    pcs = z['data/point_cloud'][:]
    states = z['data/state'][:]
    ee_traj = states[:, :3]
    all_pc_v = viz_xyz(pcs[:, :, :3].reshape(-1, 3))
    pad = 0.02
    x_lim = (all_pc_v[:, 0].min() - pad, all_pc_v[:, 0].max() + pad)
    z_lim = (-0.05, all_pc_v[:, 1].max() + pad)
    my_lim = (all_pc_v[:, 2].min() - pad, all_pc_v[:, 2].max() + pad)
    T_cb = load_T_cam_base()
    all_pc_cam = to_cam(pcs[:, :, :3].reshape(-1, 3), T_cb)
    cam_x_lim = (all_pc_cam[:, 0].min() - pad, all_pc_cam[:, 0].max() + pad)
    cam_y_lim = (-0.18, -all_pc_cam[:, 1].min() + pad)
    fig, axes = plt.subplots(3, 3, figsize=(13, 12.0))
    sc = None
    for k, (frame_idx, phase) in enumerate(REP):
        pc_xyz = pcs[frame_idx, :, :3]
        sal = pc_sal[frame_idx]
        sc = render(axes[0, k], pc_xyz, sal, ee_traj, frame_idx, phase, plane='xy', xlim=x_lim, ylim=z_lim)
        render(axes[1, k], pc_xyz, sal, ee_traj, frame_idx, phase, plane='xz', xlim=x_lim, ylim=my_lim)
        render(axes[2, k], pc_xyz, sal, ee_traj, frame_idx, phase, plane='cam', xlim=cam_x_lim, ylim=cam_y_lim, T_cb=T_cb)
    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02)
        cbar.set_label('normalized saliency  $\\partial\\|F_t\\|^2 / \\partial\\mathbf{P}_t$', fontsize=9)
        cbar.ax.tick_params(labelsize=7)
    for ext in ('png', 'pdf'):
        out = DATA_DIR / f'53_saliency_3d_traj_v2.{ext}'
        fig.savefig(out, dpi=150, bbox_inches='tight')
        print(f'saved: {out}')
if __name__ == '__main__':
    main()
