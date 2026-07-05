from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import yaml
import zarr
from PIL import Image
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / 'figs_20p3_main'
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
CALIB_YAML = '/path/to/calibration_results/calibration_results0428.yaml'
RAW_RGB_DIR = '/path/to/carotid_data/carotid/data/20260509_154121_ok_qxx/rgb'
REP = [(40, 'early scan'), (125, 'mid scan'), (205, 'late scan')]
REP_COLOR = {'early scan': '#1f77b4', 'mid scan': '#d62728', 'late scan': '#2ca02c'}
PLOT_Y_MIN = -0.15
GAMMA = 0.6

def load_T_cam_base():
    c = yaml.safe_load(open(CALIB_YAML))
    return np.linalg.inv(np.array(c['T_base_cam']['matrix'], dtype=np.float64))

def to_cam(pts_base, T_cb):
    homo = np.concatenate([pts_base, np.ones((len(pts_base), 1))], axis=1)
    return (T_cb @ homo.T).T[:, :3]

def sal_norm(x, p_hi=99):
    hi = np.percentile(x, p_hi)
    if hi <= 0:
        return np.zeros_like(x, dtype=np.float32)
    return (np.clip(x / hi, 0, 1) ** GAMMA).astype(np.float32)

def load_rgb(frame):
    p = Path(RAW_RGB_DIR) / f'{frame}.png'
    return np.array(Image.open(p).convert('RGB')) if p.exists() else None

def main():
    pc_sal = np.load(DATA_DIR / '50_saliency_pc.npy')
    z = zarr.open(VAL_ZARR, 'r')
    ep1 = int(np.asarray(z['meta/episode_ends'][:])[0])
    pcs = z['data/point_cloud'][:ep1, :, :3]
    ee_base = z['data/state'][:ep1, :3]
    zimg = z['data/img'][:ep1]
    T_cb = load_T_cam_base()
    pcs_cam = np.stack([to_cam(pcs[i], T_cb) for i in range(ep1)], axis=0)
    ee_cam = to_cam(ee_base, T_cb)
    allc = pcs_cam.reshape(-1, 3)
    pad = 0.02
    x_lim = (allc[:, 0].min() - pad, allc[:, 0].max() + pad)
    y_lim = (PLOT_Y_MIN, -allc[:, 1].min() + pad)
    fig = plt.figure(figsize=(13.5, 12.6))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[0.95, 1.0, 1.15], hspace=0.18, wspace=0.16)
    for k, (frame, label) in enumerate(REP):
        ax = fig.add_subplot(gs[0, k])
        rgb = load_rgb(frame)
        if rgb is None:
            rgb = zimg[frame].astype('uint8')
        ax.imshow(rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'{label}  (frame {frame})', fontsize=11, color=REP_COLOR[label], fontweight='bold')
        if k == 0:
            ax.set_ylabel('RGB', fontsize=11, fontweight='bold')
    for k, (frame, label) in enumerate(REP):
        w = min(frame, pc_sal.shape[0] - 1)
        s = sal_norm(pc_sal[w])
        pc = pcs_cam[frame]
        ax = fig.add_subplot(gs[1, k])
        ax.scatter(pc[:, 0], -pc[:, 1], c='#9a9a9a', s=16, alpha=0.28, linewidths=0, zorder=2)
        hi = s > np.percentile(s, 85)
        ax.scatter(pc[hi, 0], -pc[hi, 1], c=s[hi], cmap='turbo', vmin=0, vmax=1, s=24 + 70 * s[hi], alpha=0.95, linewidths=0, zorder=4)
        ax.plot(ee_cam[:, 0], -ee_cam[:, 1], color='#222', lw=0.8, alpha=0.4, zorder=2)
        ax.plot(ee_cam[:frame + 1, 0], -ee_cam[:frame + 1, 1], color=REP_COLOR[label], lw=2.4, zorder=4)
        ax.scatter([ee_cam[frame, 0]], [-ee_cam[frame, 1]], s=150, c=REP_COLOR[label], edgecolor='black', linewidths=1.4, zorder=10)
        ax.set_xlim(*x_lim)
        ax.set_ylim(*y_lim)
        ax.set_aspect('equal')
        ax.set_xlabel('$x_{\\mathrm{cam}}$  (m, right$=+$)', fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.2)
        if k == 0:
            ax.set_ylabel('$-y_{\\mathrm{cam}}$  (m, up$=+$)\n\nPC saliency', fontsize=9, fontweight='bold')
    sm = plt.cm.ScalarMappable(cmap='turbo', norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=fig.axes[3:6], fraction=0.012, pad=0.01)
    cbar.set_label('high (top-15\\%) point saliency  $\\partial\\|F_t\\|^2/\\partial\\mathbf{P}_t$\n(gray = body cloud)', fontsize=8.5)
    cbar.ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[2, :])
    nb = min(pc_sal.shape[0], ep1)
    P = pcs_cam[:nb].reshape(-1, 3)
    S = np.concatenate([sal_norm(pc_sal[min(f, pc_sal.shape[0] - 1)]) for f in range(nb)])
    px, py = (P[:, 0], -P[:, 1])
    nbins = 90
    xe = np.linspace(*x_lim, nbins + 1)
    ye = np.linspace(*y_lim, nbins + 1)
    ssum, _, _ = np.histogram2d(px, py, bins=[xe, ye], weights=S)
    cnt, _, _ = np.histogram2d(px, py, bins=[xe, ye])
    min_count = 8
    mean_sal = np.divide(ssum, cnt, out=np.full_like(ssum, np.nan), where=cnt >= min_count)
    mean_sal = mean_sal ** 0.7
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad('white')
    vmax = np.nanpercentile(mean_sal, 93)
    im = ax.imshow(mean_sal.T, origin='lower', extent=[*x_lim, *y_lim], aspect='equal', cmap=cmap, vmin=0, vmax=vmax)
    ax.plot(ee_cam[:, 0], -ee_cam[:, 1], color='#0b2e6f', lw=2.4, alpha=0.95, label='EE scan path')
    ax.scatter([ee_cam[0, 0]], [-ee_cam[0, 1]], s=90, c='lime', edgecolor='black', linewidths=1.3, zorder=10, label='start')
    ax.scatter([ee_cam[-1, 0]], [-ee_cam[-1, 1]], s=90, c='blue', edgecolor='black', linewidths=1.3, marker='X', zorder=10, label='end')
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    ax.set_aspect('equal')
    ax.set_xlabel('$x_{\\mathrm{cam}}$  (m, right$=+$)', fontsize=9)
    ax.set_ylabel('$-y_{\\mathrm{cam}}$  (m, up$=+$)', fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(loc='upper right', fontsize=8, framealpha=0.95)
    ax.set_title(f'episode-aggregate mean saliency (camera frame, {nb} frames binned) with scan path', fontsize=10.5, fontweight='bold')
    cb2 = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cb2.set_label('mean point saliency', fontsize=8.5)
    cb2.ax.tick_params(labelsize=7)
    for ext in ('png', 'pdf'):
        out = DATA_DIR / f'55_saliency_pc_traj_20p3.{ext}'
        fig.savefig(out, dpi=150, bbox_inches='tight')
        print(f'saved: {out}')
if __name__ == '__main__':
    main()
