from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DATA = Path(__file__).resolve().parent / 'figs_20p3_main'
VIEWS = [(18, 45), (18, 135), (18, 225), (18, 315)]

def main():
    d = np.load(DATA / '56_attn_on_traj_A_vim_Bopt.npz', allow_pickle=True)
    ee = d['ee_cam']
    col = d['color_sig']
    rot = int(d['rot_on'])
    ex, ey, ez = (ee[:, 0], ee[:, 2], -ee[:, 1])
    m = 0.02
    lim = {'x': (ex.min() - m, ex.max() + m), 'z': (ey.min() - m, ey.max() + m), 'y': (ez.min() - m, ez.max() + m)}
    fig = plt.figure(figsize=(13, 11))
    sc = None
    for k, (el, az) in enumerate(VIEWS):
        ax = fig.add_subplot(2, 2, k + 1, projection='3d')
        ax.plot(ex[:rot + 1], ey[:rot + 1], ez[:rot + 1], color='#666', lw=1.6, alpha=0.6)
        ax.plot(ex[rot:], ey[rot:], ez[rot:], color='#666', lw=3.6, alpha=0.85)
        sc = ax.scatter(ex, ey, ez, c=col, cmap='turbo', s=34, alpha=0.95, linewidths=0)
        ax.scatter([ex[0]], [ey[0]], [ez[0]], s=150, c='lime', edgecolor='black', linewidths=1.5, label='start', zorder=20)
        ax.scatter([ex[rot]], [ey[rot]], [ez[rot]], s=150, c='orange', marker='D', edgecolor='black', linewidths=1.5, label='rotate onset', zorder=20)
        ax.scatter([ex[-1]], [ey[-1]], [ez[-1]], s=160, c='red', marker='X', edgecolor='black', linewidths=1.5, label='end', zorder=20)
        ax.view_init(elev=el, azim=az)
        ax.set_xlim(lim['x'])
        ax.set_ylim(lim['z'])
        ax.set_zlim(lim['y'])
        ax.set_xlabel('$x_{\\mathrm{cam}}$', fontsize=8)
        ax.set_ylabel('$z_{\\mathrm{cam}}$(depth)', fontsize=8)
        ax.set_zlabel('$-y_{\\mathrm{cam}}$(up)', fontsize=8)
        ax.tick_params(labelsize=6)
        ax.set_title(f'elev={el}, azim={az}', fontsize=12)
        if k == 0:
            ax.legend(loc='upper left', fontsize=9)
    cb = fig.colorbar(sc, ax=fig.axes, fraction=0.012, pad=0.02)
    cb.set_label('lang$\\leftarrow$pc (language$\\to$vision) attention', fontsize=10)
    fig.suptitle('58e: 4 large 3/4 candidate angles (attention-colored path; thick=rotate phase)', fontsize=13, y=0.99)
    for ext in ('png', 'pdf'):
        fig.savefig(DATA / f'58e_diag.{ext}', dpi=140, bbox_inches='tight')
    print('saved 58e_diag.{png,pdf}')
if __name__ == '__main__':
    main()
