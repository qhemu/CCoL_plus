from __future__ import annotations
from pathlib import Path
import numpy as np, yaml, zarr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
DATA = Path(__file__).resolve().parent / 'figs_20p3_main'
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
CALIB = '/path/to/calibration_results/calibration_results0428.yaml'
ELEV, AZIM = (18, 315)
PCph = {'locate': '#dba752', 'slide': '#5fa1d4', 'rotate': '#5db968'}

def to_cam(p):
    T = np.linalg.inv(np.array(yaml.safe_load(open(CALIB))['T_base_cam']['matrix'], float))
    return (T @ np.concatenate([p, np.ones((len(p), 1))], 1).T).T[:, :3]

def axfmt(ax, lim):
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_xlim(lim['x'])
    ax.set_ylim(lim['z'])
    ax.set_zlim(lim['y'])
    ax.set_xlabel('$x_{\\mathrm{cam}}$', fontsize=7)
    ax.set_ylabel('$z_{\\mathrm{cam}}$', fontsize=7)
    ax.set_zlabel('$-y_{\\mathrm{cam}}$', fontsize=7)
    ax.tick_params(labelsize=5.5)

def main():
    d = np.load(DATA / '56_attn_on_traj_A_vim_Bopt.npz', allow_pickle=True)
    ee = d['ee_cam']
    col = d['color_sig']
    g2b = d['g2b']
    rot = int(d['rot_on'])
    sl = rot // 2
    lang_pc, lang_state = (g2b[:, 0, 0], g2b[:, 0, 1])
    ex, ey, ez = (ee[:, 0], ee[:, 2], -ee[:, 1])
    z = zarr.open(VAL_ZARR, 'r')
    Pall = np.concatenate([to_cam(z['data/point_cloud'][f, :, :3]) for f in range(0, 249, 6)])
    rep = to_cam(z['data/point_cloud'][125, :, :3])
    rsl = np.clip(np.load(DATA / '50_saliency_pc.npy')[125] / max(np.percentile(np.load(DATA / '50_saliency_pc.npy')[125], 99), 1e-09), 0, 1) ** 0.6
    Ymin = -0.15
    bk = -Pall[:, 1] >= Ymin
    bpx, bpy, bpz = (Pall[bk, 0], Pall[bk, 2], -Pall[bk, 1])
    body_lim = {'x': (Pall[:, 0].min() - 0.02, Pall[:, 0].max() + 0.02), 'z': (Pall[:, 2].min() - 0.02, Pall[:, 2].max() + 0.02), 'y': (Ymin, -Pall[:, 1].min() + 0.02)}
    m = 0.04
    path_lim = {'x': (ex.min() - m, ex.max() + m), 'z': (ey.min() - m, ey.max() + m), 'y': (ez.min() - m, ez.max() + m)}
    fig = plt.figure(figsize=(20, 5.0))
    gs = GridSpec(1, 4, width_ratios=[1, 1, 1, 1.25], wspace=0.18)
    ax = fig.add_subplot(gs[0, 0], projection='3d')
    ax.scatter(bpx, bpy, bpz, c='#9a9a9a', s=4, alpha=0.1, linewidths=0)
    rk = -rep[:, 1] >= Ymin
    rx, ry, rz, rs = (rep[rk, 0], rep[rk, 2], -rep[rk, 1], rsl[rk])
    hi = rs > np.percentile(rs, 85)
    sa = ax.scatter(rx[hi], ry[hi], rz[hi], c=rs[hi], cmap='turbo', vmin=0, vmax=1, s=16 + 50 * rs[hi], alpha=0.95, linewidths=0)
    ax.plot(ex, ey, ez, color='#222', lw=2.0, alpha=0.8)
    ax.scatter([ex[0]], [ey[0]], [ez[0]], s=80, c='lime', edgecolor='k', linewidths=1.2, zorder=20)
    ax.scatter([ex[-1]], [ey[-1]], [ez[-1]], s=90, c='red', marker='X', edgecolor='k', linewidths=1.2, zorder=20)
    axfmt(ax, body_lim)
    ax.set_title('(a) point-cloud saliency + path', fontsize=10)
    ax = fig.add_subplot(gs[0, 1], projection='3d')
    ax.plot(ex[:rot + 1], ey[:rot + 1], ez[:rot + 1], color='#666', lw=1.6, alpha=0.6)
    ax.plot(ex[rot:], ey[rot:], ez[rot:], color='#666', lw=3.4, alpha=0.85)
    ax.scatter(ex, ey, ez, c=col, cmap='turbo', s=30, alpha=0.97, linewidths=0)
    ax.scatter([ex[0]], [ey[0]], [ez[0]], s=90, c='lime', edgecolor='k', linewidths=1.2, zorder=20)
    ax.scatter([ex[rot]], [ey[rot]], [ez[rot]], s=90, c='orange', marker='D', edgecolor='k', linewidths=1.2, zorder=20)
    ax.scatter([ex[-1]], [ey[-1]], [ez[-1]], s=100, c='red', marker='X', edgecolor='k', linewidths=1.2, zorder=20)
    axfmt(ax, path_lim)
    ax.set_title('(b) path by lang$\\leftarrow$pc (clean)', fontsize=10)
    ax = fig.add_subplot(gs[0, 2], projection='3d')
    pin = (bpx >= path_lim['x'][0]) & (bpx <= path_lim['x'][1]) & (bpy >= path_lim['z'][0]) & (bpy <= path_lim['z'][1]) & (bpz >= path_lim['y'][0]) & (bpz <= path_lim['y'][1])
    ax.scatter(bpx[pin], bpy[pin], bpz[pin], c='#cccccc', s=2, alpha=0.07, linewidths=0)
    ax.plot(ex[:rot + 1], ey[:rot + 1], ez[:rot + 1], color='#444', lw=1.8, alpha=0.85)
    ax.plot(ex[rot:], ey[rot:], ez[rot:], color='#444', lw=3.6, alpha=0.95)
    sc = ax.scatter(ex, ey, ez, c=col, cmap='turbo', s=42, alpha=1.0, linewidths=0)
    ax.scatter([ex[0]], [ey[0]], [ez[0]], s=90, c='lime', edgecolor='k', linewidths=1.2, zorder=20)
    ax.scatter([ex[rot]], [ey[rot]], [ez[rot]], s=90, c='orange', marker='D', edgecolor='k', linewidths=1.2, zorder=20)
    ax.scatter([ex[-1]], [ey[-1]], [ez[-1]], s=100, c='red', marker='X', edgecolor='k', linewidths=1.2, zorder=20)
    axfmt(ax, path_lim)
    ax.set_title('(c) path + faint body context', fontsize=10)
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.1)
    cb.set_label('lang$\\leftarrow$pc', fontsize=8)
    cb.ax.tick_params(labelsize=6)
    ax = fig.add_subplot(gs[0, 3])
    t = np.arange(len(lang_pc))
    for nm, a, b in [('locate', 0, sl), ('slide', sl, rot), ('rotate', rot, len(t))]:
        ax.axvspan(a, b, color=PCph[nm], alpha=0.16, zorder=0)
        ax.text((a + b) / 2, 0.4, nm, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=10, color='#555', fontweight='bold')
    ax.plot(t, lang_state, lw=1.8, color='#1f77b4', alpha=0.85, label='lang$\\leftarrow$state')
    ax.plot(t, lang_pc, lw=3.0, color='#d62728', label='lang$\\leftarrow$pc')
    lo, hi2 = (lang_pc[:sl].mean(), lang_pc[rot:].mean())
    ax.annotate(f'+{100 * (hi2 - lo) / max(lo, 1e-06):.0f}%', xy=(rot + 5, hi2), xytext=(sl - 25, hi2 + 0.12), arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.3), fontsize=10, color='#a82020')
    ax.set_xlabel('episode-1 window', fontsize=9)
    ax.set_ylabel('CSA attention weight', fontsize=9)
    ax.legend(loc='center right', fontsize=9, framealpha=0.95)
    ax.grid(alpha=0.25)
    ax.set_title('(d) lang$\\leftarrow$pc rises during rotate', fontsize=10)
    for ext in ('png', 'pdf'):
        fig.savefig(DATA / f'fig_carotid_qual_4panel.{ext}', dpi=150, bbox_inches='tight')
    print('saved fig_carotid_qual_4panel.{png,pdf}')
if __name__ == '__main__':
    main()
