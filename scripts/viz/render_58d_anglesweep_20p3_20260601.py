from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DATA = Path(__file__).resolve().parent / 'figs_20p3_main'
ELEVS = [18, 38]
AZIMS = [0, 45, 90, 135, 180, 225, 270, 315]

def main():
    d = np.load(DATA / '56_attn_on_traj_A_vim_Bopt.npz', allow_pickle=True)
    ee = d['ee_cam']
    col = d['color_sig']
    rot = int(d['rot_on'])
    ex, ey, ez = (ee[:, 0], ee[:, 2], -ee[:, 1])
    m = 0.02
    lim = {'x': (ex.min() - m, ex.max() + m), 'z': (ey.min() - m, ey.max() + m), 'y': (ez.min() - m, ez.max() + m)}
    nr, nc = (len(ELEVS), len(AZIMS))
    fig = plt.figure(figsize=(3.0 * nc, 3.4 * nr))
    sc = None
    for i, el in enumerate(ELEVS):
        for j, az in enumerate(AZIMS):
            ax = fig.add_subplot(nr, nc, i * nc + j + 1, projection='3d')
            ax.plot(ex[:rot + 1], ey[:rot + 1], ez[:rot + 1], color='#666', lw=1.3, alpha=0.6)
            ax.plot(ex[rot:], ey[rot:], ez[rot:], color='#666', lw=3.2, alpha=0.85)
            sc = ax.scatter(ex, ey, ez, c=col, cmap='turbo', s=18, alpha=0.95, linewidths=0)
            ax.scatter([ex[0]], [ey[0]], [ez[0]], s=90, c='lime', edgecolor='black', linewidths=1.2, zorder=20)
            ax.scatter([ex[rot]], [ey[rot]], [ez[rot]], s=90, c='orange', marker='D', edgecolor='black', linewidths=1.2, zorder=20)
            ax.scatter([ex[-1]], [ey[-1]], [ez[-1]], s=110, c='red', marker='X', edgecolor='black', linewidths=1.2, zorder=20)
            ax.view_init(elev=el, azim=az)
            ax.set_xlim(lim['x'])
            ax.set_ylim(lim['z'])
            ax.set_zlim(lim['y'])
            ax.set_xlabel('x', fontsize=6)
            ax.set_ylabel('z(dep)', fontsize=6)
            ax.set_zlabel('-y(up)', fontsize=6)
            ax.tick_params(labelsize=5)
            tag = ' (side)' if az in (0, 180) else ''
            ax.set_title(f'elev={el}, azim={az}{tag}', fontsize=9)
    cb = fig.colorbar(sc, ax=fig.axes, fraction=0.008, pad=0.02)
    cb.set_label('lang$\\leftarrow$pc attention', fontsize=9)
    fig.suptitle('58d azimuth sweep (attention-colored path; green=start, orange=rotate onset, red=end, thick=rotate)', fontsize=12, y=1.0)
    for ext in ('png', 'pdf'):
        fig.savefig(DATA / f'58d_anglesweep.{ext}', dpi=120, bbox_inches='tight')
    print('saved 58d_anglesweep.{png,pdf}')
if __name__ == '__main__':
    main()
