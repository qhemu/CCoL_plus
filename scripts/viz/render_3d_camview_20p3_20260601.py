from __future__ import annotations
from pathlib import Path
import numpy as np, yaml, zarr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
DATA = HERE / 'figs_20p3_main'
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
CALIB = '/path/to/calibration_results/calibration_results0428.yaml'
Y_MIN = -0.15
ELEV, AZIM = (12, -88)
STRIDE = 6

def to_cam(pts):
    T = np.linalg.inv(np.array(yaml.safe_load(open(CALIB))['T_base_cam']['matrix'], float))
    return (T @ np.concatenate([pts, np.ones((len(pts), 1))], 1).T).T[:, :3]

def setup(ax, lim, title):
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_xlim(lim['x'])
    ax.set_ylim(lim['z'])
    ax.set_zlim(lim['y'])
    ax.set_xlabel('$x_{\\mathrm{cam}}$ (right)', fontsize=8)
    ax.set_ylabel('$z_{\\mathrm{cam}}$ (depth)', fontsize=8)
    ax.set_zlabel('$-y_{\\mathrm{cam}}$ (up)', fontsize=8)
    ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=10)

def main():
    z = zarr.open(VAL_ZARR, 'r')
    ep1 = int(np.asarray(z['meta/episode_ends'][:])[0])
    frames = list(range(0, ep1, STRIDE))
    pc_sal_all = np.load(DATA / '50_saliency_pc.npy')
    P, S = ([], [])
    for f in frames:
        P.append(to_cam(z['data/point_cloud'][f, :, :3]))
        s = pc_sal_all[min(f, pc_sal_all.shape[0] - 1)]
        S.append(np.clip(s / max(np.percentile(s, 99), 1e-09), 0, 1) ** 0.6)
    P = np.concatenate(P)
    S = np.concatenate(S)
    ee = to_cam(z['data/state'][:ep1, :3])
    keep = -P[:, 1] >= Y_MIN
    px, py, pz, s = (P[keep, 0], P[keep, 2], -P[keep, 1], S[keep])
    ex, ey, ez = (ee[:, 0], ee[:, 2], -ee[:, 1])
    lim = {'x': (P[:, 0].min() - 0.02, P[:, 0].max() + 0.02), 'z': (P[:, 2].min() - 0.02, P[:, 2].max() + 0.02), 'y': (Y_MIN, -P[:, 1].min() + 0.02)}
    tnorm = np.linspace(0, 1, len(ex))
    fig = plt.figure(figsize=(7.4, 6.4))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(px, py, pz, c='#9a9a9a', s=4, alpha=0.1, linewidths=0)
    rp = to_cam(z['data/point_cloud'][125, :, :3])
    rs = np.clip(pc_sal_all[125] / max(np.percentile(pc_sal_all[125], 99), 1e-09), 0, 1) ** 0.6
    rk = -rp[:, 1] >= Y_MIN
    rx, ry, rz, rsl = (rp[rk, 0], rp[rk, 2], -rp[rk, 1], rs[rk])
    hi = rsl > np.percentile(rsl, 85)
    sc = ax.scatter(rx[hi], ry[hi], rz[hi], c=rsl[hi], cmap='turbo', vmin=0, vmax=1, s=16 + 55 * rsl[hi], alpha=0.95, linewidths=0)
    ax.plot(ex, ey, ez, color='#222', lw=1.6, alpha=0.7)
    ax.scatter(ex, ey, ez, c=tnorm, cmap='cool', s=12, alpha=0.9)
    ax.scatter([ex[0]], [ey[0]], [ez[0]], s=160, c='lime', edgecolor='black', linewidths=1.6, label='start', zorder=20)
    ax.scatter([ex[-1]], [ey[-1]], [ez[-1]], s=160, c='red', edgecolor='black', linewidths=1.6, marker='X', label='end', zorder=20)
    setup(ax, lim, 'Camera-view 3D: body by saliency (gray=low, hot=high) + EE path\n(path colored by time, start$\\to$end)')
    ax.legend(loc='upper left', fontsize=9)
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.1)
    cb.set_label('high point saliency', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    for ext in ('png', 'pdf'):
        fig.savefig(DATA / f'57_camview3d_saliency.{ext}', dpi=150, bbox_inches='tight')
    plt.close(fig)
    npz = DATA / '56_attn_on_traj_A_vim_Bopt.npz'
    if npz.exists():
        d = np.load(npz, allow_pickle=True)
        col = d['color_sig']
        ee2 = d['ee_cam']
        a2x, a2y, a2z = (ee2[:, 0], ee2[:, 2], -ee2[:, 1])
    else:
        col = tnorm
        a2x, a2y, a2z = (ex, ey, ez)
    m = 0.03
    lim2 = {'x': (a2x.min() - m, a2x.max() + m), 'z': (a2y.min() - m, a2y.max() + m), 'y': (a2z.min() - m, a2z.max() + m)}
    pin = (px >= lim2['x'][0]) & (px <= lim2['x'][1]) & (py >= lim2['z'][0]) & (py <= lim2['z'][1]) & (pz >= lim2['y'][0]) & (pz <= lim2['y'][1])
    fig = plt.figure(figsize=(7.4, 6.4))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(px[pin], py[pin], pz[pin], c='#bdbdbd', s=6, alpha=0.18, linewidths=0)
    ax.plot(a2x, a2y, a2z, color='#222', lw=1.4, alpha=0.6)
    sc = ax.scatter(a2x, a2y, a2z, c=col, cmap='turbo', s=34, alpha=0.95, linewidths=0)
    ax.scatter([a2x[0]], [a2y[0]], [a2z[0]], s=160, c='lime', edgecolor='black', linewidths=1.6, label='start', zorder=20)
    ax.scatter([a2x[-1]], [a2y[-1]], [a2z[-1]], s=160, c='red', edgecolor='black', linewidths=1.6, marker='X', label='end', zorder=20)
    setup(ax, lim2, 'Camera-view 3D (zoomed to scan): EE path colored by\nlang$\\leftarrow$pc (language$\\to$vision) attention; start$\\to$end')
    ax.legend(loc='upper left', fontsize=9)
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.1)
    cb.set_label('lang$\\leftarrow$pc attention', fontsize=8)
    cb.ax.tick_params(labelsize=7)
    for ext in ('png', 'pdf'):
        fig.savefig(DATA / f'57_camview3d_attention.{ext}', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'saved 57_camview3d_{{saliency,attention}}.{{png,pdf}}  (dense PC: {len(px)} pts, view elev={ELEV} azim={AZIM})')
if __name__ == '__main__':
    main()
