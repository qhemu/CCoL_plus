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
PC = {'locate': '#dba752', 'slide': '#5fa1d4', 'rotate': '#5db968'}

def to_cam(p):
    T = np.linalg.inv(np.array(yaml.safe_load(open(CALIB))['T_base_cam']['matrix'], float))
    return (T @ np.concatenate([p, np.ones((len(p), 1))], 1).T).T[:, :3]

def main():
    d = np.load(DATA / '56_attn_on_traj_A_vim_Bopt.npz', allow_pickle=True)
    ee = d['ee_cam']
    col = d['color_sig']
    g2b = d['g2b']
    rot = int(d['rot_on'])
    sl = rot // 2
    lang_pc = g2b[:, 0, 0]
    lang_state = g2b[:, 0, 1]
    ex, ey, ez = (ee[:, 0], ee[:, 2], -ee[:, 1])
    z = zarr.open(VAL_ZARR, 'r')
    P = np.concatenate([to_cam(z['data/point_cloud'][f, :, :3]) for f in range(0, 249, 6)])
    px, py, pz = (P[:, 0], P[:, 2], -P[:, 1])
    mb = 0.05
    bx = (ex.min() - mb, ex.max() + mb)
    bz = (ey.min() - mb, ey.max() + mb)
    by = (ez.min() - mb, ez.max() + mb)
    pin = (px >= bx[0]) & (px <= bx[1]) & (py >= bz[0]) & (py <= bz[1]) & (pz >= by[0]) & (pz <= by[1])
    fig = plt.figure(figsize=(13, 5.3))
    gs = GridSpec(1, 2, width_ratios=[1.0, 1.25], wspace=0.2)
    ax = fig.add_subplot(gs[0, 0], projection='3d')
    ax.scatter(px[pin], py[pin], pz[pin], c='#c8c8c8', s=5, alpha=0.16, linewidths=0)
    ax.plot(ex[:rot + 1], ey[:rot + 1], ez[:rot + 1], color='#555', lw=1.6, alpha=0.6)
    ax.plot(ex[rot:], ey[rot:], ez[rot:], color='#555', lw=3.4, alpha=0.85)
    sc = ax.scatter(ex, ey, ez, c=col, cmap='turbo', s=30, alpha=0.97, linewidths=0)
    ax.scatter([ex[0]], [ey[0]], [ez[0]], s=150, c='lime', edgecolor='black', linewidths=1.5, label='start', zorder=20)
    ax.scatter([ex[rot]], [ey[rot]], [ez[rot]], s=150, c='orange', marker='D', edgecolor='black', linewidths=1.5, label='rotate onset', zorder=20)
    ax.scatter([ex[-1]], [ey[-1]], [ez[-1]], s=160, c='red', marker='X', edgecolor='black', linewidths=1.5, label='end', zorder=20)
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_xlim(bx)
    ax.set_ylim(bz)
    ax.set_zlim(by)
    ax.set_xlabel('$x_{\\mathrm{cam}}$', fontsize=8)
    ax.set_ylabel('$z_{\\mathrm{cam}}$(depth)', fontsize=8)
    ax.set_zlabel('$-y_{\\mathrm{cam}}$(up)', fontsize=8)
    ax.tick_params(labelsize=6)
    ax.legend(loc='upper left', fontsize=8.5)
    ax.set_title('(a) EE scan path (camera view) colored by\nlang$\\leftarrow$pc (language$\\to$vision) attention; thick = rotate', fontsize=10)
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.1)
    cb.set_label('lang$\\leftarrow$pc attention', fontsize=8.5)
    cb.ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[0, 1])
    t = np.arange(len(lang_pc))
    for nm, a, b in [('locate', 0, sl), ('slide', sl, rot), ('rotate', rot, len(t))]:
        ax.axvspan(a, b, color=PC[nm], alpha=0.16, zorder=0)
        ax.text((a + b) / 2, 0.4, nm, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=10.5, color='#555', fontweight='bold')
    ax.plot(t, lang_state, lw=1.8, color='#1f77b4', alpha=0.85, label='lang$\\leftarrow$state (proprio)')
    ax.plot(t, lang_pc, lw=3.0, color='#d62728', label='lang$\\leftarrow$pc (vision, highlighted)')
    lo = lang_pc[:sl].mean()
    hi = lang_pc[rot:].mean()
    ax.annotate(f'lang$\\leftarrow$pc: {lo:.2f}$\\to${hi:.2f} (+{100 * (hi - lo) / max(lo, 1e-06):.0f}%)', xy=(rot + 5, hi), xytext=(sl - 35, hi + 0.13), arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.4), fontsize=10.5, color='#a82020', bbox=dict(facecolor='white', edgecolor='#d62728', alpha=0.92, pad=3))
    ax.set_xlabel('episode-1 window ($\\approx$ control step)', fontsize=10)
    ax.set_ylabel('CSA attention weight\n(softmax over base tokens)', fontsize=10)
    ax.legend(loc='center right', fontsize=10, framealpha=0.95)
    ax.grid(alpha=0.25)
    ax.set_title('(b) language attends more to vision (pc) during the rotate phase', fontsize=10)
    for ext in ('png', 'pdf'):
        fig.savefig(DATA / f'fig_carotid_attn_main.{ext}', dpi=150, bbox_inches='tight')
    print('saved fig_carotid_attn_main.{png,pdf}')
if __name__ == '__main__':
    main()
