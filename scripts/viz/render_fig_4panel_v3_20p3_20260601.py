from __future__ import annotations
from pathlib import Path
import numpy as np, yaml, zarr
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
DATA = Path(__file__).resolve().parent / 'figs_20p3_main'
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
CALIB = '/path/to/calibration_results/calibration_results0428.yaml'
RGB_DIR = '/path/to/carotid_data/carotid/data/20260509_154121_ok_qxx/rgb'
REP = 125
Y_MIN = -0.15
ELEV, AZIM = (18, 315)
PCph = {'locate': '#dba752', 'slide': '#5fa1d4', 'rotate': '#5db968'}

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
    lang_pc, lang_state = (g2b[:, 0, 0], g2b[:, 0, 1])
    ex, ey, ez = (ee[:, 0], ee[:, 2], -ee[:, 1])
    z = zarr.open(VAL_ZARR, 'r')
    pc = to_cam(z['data/point_cloud'][REP, :, :3])
    sal = np.clip(np.load(DATA / '50_saliency_pc.npy')[REP] / max(np.percentile(np.load(DATA / '50_saliency_pc.npy')[REP], 99), 1e-09), 0, 1) ** 0.6
    eecam_full = to_cam(z['data/state'][:249, :3])
    p = Path(RGB_DIR) / f'{REP}.png'
    rgb = np.array(Image.open(p).convert('RGB')) if p.exists() else z['data/img'][REP].astype('uint8')
    rgb_asp = rgb.shape[1] / rgb.shape[0]
    sy0, sy1 = (Y_MIN, -pc[:, 1].min() + 0.02)
    sx0, sx1 = (pc[:, 0].min() - 0.02, pc[:, 0].max() + 0.02)
    sal_asp = (sx1 - sx0) / (sy1 - sy0)
    wr = [rgb_asp, sal_asp, 1.05, 1.5]
    fig = plt.figure(figsize=(3.6 * sum(wr), 3.9), constrained_layout=True)
    gs = GridSpec(1, 4, width_ratios=wr, figure=fig)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(rgb)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title('(a) exocentric RGB (probe on neck)', fontsize=11)
    ax = fig.add_subplot(gs[0, 1])
    kc = -pc[:, 1] >= Y_MIN
    cx, cy = (pc[kc, 0], -pc[kc, 1])
    cs = sal[kc]
    ax.scatter(cx, cy, c='#9a9a9a', s=12, alpha=0.28, linewidths=0, zorder=2)
    hi = cs > np.percentile(cs, 85)
    sc2 = ax.scatter(cx[hi], cy[hi], c=cs[hi], cmap='turbo', vmin=0, vmax=1, s=22 + 60 * cs[hi], alpha=0.95, linewidths=0, zorder=4)
    ax.plot(eecam_full[:, 0], -eecam_full[:, 1], color='#222', lw=1.2, alpha=0.5, zorder=3)
    ax.scatter([ex[0]], [ez[0]], s=90, c='lime', edgecolor='k', linewidths=1.3, zorder=10)
    ax.scatter([ex[-1]], [ez[-1]], s=100, c='red', marker='X', edgecolor='k', linewidths=1.3, zorder=10)
    ax.set_xlim(sx0, sx1)
    ax.set_ylim(sy0, sy1)
    ax.set_aspect('equal')
    ax.set_xlabel('$x_{\\mathrm{cam}}$ (right)', fontsize=9)
    ax.set_ylabel('$-y_{\\mathrm{cam}}$ (up)', fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.2)
    ax.set_title('(b) point-cloud saliency (same view as RGB)', fontsize=11)
    cb = fig.colorbar(sc2, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label('saliency (top 15\\%)', fontsize=8)
    cb.ax.tick_params(labelsize=6)
    m = 0.04
    plim = {'x': (ex.min() - m, ex.max() + m), 'z': (ey.min() - m, ey.max() + m), 'y': (ez.min() - m, ez.max() + m)}
    px3, py3, pz3 = (pc[:, 0], pc[:, 2], -pc[:, 1])
    pin = (px3 >= plim['x'][0]) & (px3 <= plim['x'][1]) & (py3 >= plim['z'][0]) & (py3 <= plim['z'][1]) & (pz3 >= plim['y'][0]) & (pz3 <= plim['y'][1])
    ax = fig.add_subplot(gs[0, 2], projection='3d')
    ax.scatter(px3[pin], py3[pin], pz3[pin], c='#cccccc', s=2, alpha=0.07, linewidths=0)
    ax.plot(ex[:rot + 1], ey[:rot + 1], ez[:rot + 1], color='#444', lw=1.8, alpha=0.85)
    ax.plot(ex[rot:], ey[rot:], ez[rot:], color='#444', lw=3.6, alpha=0.95)
    sc = ax.scatter(ex, ey, ez, c=col, cmap='turbo', s=42, alpha=1.0, linewidths=0)
    ax.scatter([ex[0]], [ey[0]], [ez[0]], s=90, c='lime', edgecolor='k', linewidths=1.3, label='start', zorder=20)
    ax.scatter([ex[rot]], [ey[rot]], [ez[rot]], s=90, c='orange', marker='D', edgecolor='k', linewidths=1.3, label='rotate onset', zorder=20)
    ax.scatter([ex[-1]], [ey[-1]], [ez[-1]], s=100, c='red', marker='X', edgecolor='k', linewidths=1.3, label='end', zorder=20)
    ax.view_init(elev=ELEV, azim=AZIM)
    ax.set_xlim(plim['x'])
    ax.set_ylim(plim['z'])
    ax.set_zlim(plim['y'])
    ax.set_xlabel('$x_{\\mathrm{cam}}$', fontsize=7)
    ax.set_ylabel('$z_{\\mathrm{cam}}$', fontsize=7)
    ax.set_zlabel('$-y_{\\mathrm{cam}}$', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(loc='lower left', fontsize=7.5, framealpha=0.9)
    ax.set_title('(c) EE path by lang$\\leftarrow$pc attention', fontsize=11)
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
    ax.set_title('(d) lang$\\leftarrow$pc rises during rotate', fontsize=11)
    for ext in ('png', 'pdf'):
        fig.savefig(DATA / f'fig_carotid_qual_4panel_v3.{ext}', dpi=150, bbox_inches='tight')
    print('saved fig_carotid_qual_4panel_v3.{png,pdf}')
if __name__ == '__main__':
    main()
