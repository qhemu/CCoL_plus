from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
DATA = Path(__file__).resolve().parent / 'figs_20p3_main'
PHC = {'locate': '#e8a33d', 'slide': '#3a78c9', 'rotate': '#3aa84a'}
VIEWS = [(20, -45), (20, -135), (8, 2)]

def main():
    d = np.load(DATA / '56_attn_on_traj_A_vim_Bopt.npz', allow_pickle=True)
    ee = d['ee_cam']
    rot = int(d['rot_on'])
    sl = rot // 2
    ex, ey, ez = (ee[:, 0], ee[:, 2], -ee[:, 1])
    phases = [('locate', 0, sl), ('slide', sl, rot), ('rotate', rot, len(ee))]
    m = 0.02
    lim = {'x': (ex.min() - m, ex.max() + m), 'z': (ey.min() - m, ey.max() + m), 'y': (ez.min() - m, ez.max() + m)}
    fig = plt.figure(figsize=(17, 5.2))
    gs = GridSpec(1, 4, width_ratios=[1.15, 1, 1, 1], wspace=0.22)
    ax = fig.add_subplot(gs[0, 0])
    t = np.arange(len(ez))
    for nm, a, b in phases:
        ax.axvspan(a, b, color=PHC[nm], alpha=0.18)
        ax.plot(t[a:b], ez[a:b] * 100, color=PHC[nm], lw=3, label=nm)
        ax.text((a + b) / 2, ax.get_ylim()[1] if False else ez[a:b].max() * 100, '')
    ax.scatter([0], [ez[0] * 100], s=90, c='lime', edgecolor='k', zorder=10, label='start')
    ax.scatter([len(ez) - 1], [ez[-1] * 100], s=90, c='red', marker='X', edgecolor='k', zorder=10, label='end')
    ax.set_xlabel('episode-1 window', fontsize=9)
    ax.set_ylabel('$-y_{\\mathrm{cam}}$ (up, cm)', fontsize=9)
    ax.set_title('up coordinate over time:\nlocate$\\uparrow$  slide$\\downarrow$  rotate$\\uparrow$', fontsize=10)
    ax.legend(fontsize=8, loc='lower left')
    ax.grid(alpha=0.3)
    sc = None
    for k, (el, az) in enumerate(VIEWS):
        ax = fig.add_subplot(gs[0, k + 1], projection='3d')
        for nm, a, b in phases:
            ax.plot(ex[a:b], ey[a:b], ez[a:b], color=PHC[nm], lw=3.0, alpha=0.95, label=nm if k == 0 else None)
            for q in np.linspace(a, b - 2, 3).astype(int):
                ax.quiver(ex[q], ey[q], ez[q], ex[q + 1] - ex[q], ey[q + 1] - ey[q], ez[q + 1] - ez[q], color=PHC[nm], length=0.012, normalize=True, arrow_length_ratio=0.6, lw=1.5)
        ax.scatter([ex[0]], [ey[0]], [ez[0]], s=90, c='lime', edgecolor='k', linewidths=1.3, zorder=20)
        ax.scatter([ex[sl]], [ey[sl]], [ez[sl]], s=80, c='black', marker='^', zorder=20)
        ax.scatter([ex[rot]], [ey[rot]], [ez[rot]], s=90, c='orange', marker='D', edgecolor='k', linewidths=1.2, zorder=20)
        ax.scatter([ex[-1]], [ey[-1]], [ez[-1]], s=110, c='red', marker='X', edgecolor='k', linewidths=1.3, zorder=20)
        ax.view_init(elev=el, azim=az)
        ax.set_xlim(lim['x'])
        ax.set_ylim(lim['z'])
        ax.set_zlim(lim['y'])
        ax.set_xlabel('x', fontsize=6)
        ax.set_ylabel('z(dep)', fontsize=6)
        ax.set_zlabel('-y(up)', fontsize=6)
        ax.tick_params(labelsize=5)
        ax.set_title(f'3D phase-coloured  (elev={el}, azim={az})', fontsize=9)
        if k == 0:
            ax.legend(fontsize=8, loc='upper left')
    fig.suptitle('58c: three segments of the scan path  (locate=up, slide=down, rotate=up+lateral; arrows=direction)', fontsize=12, y=1.0)
    for ext in ('png', 'pdf'):
        fig.savefig(DATA / f'58c_phaseseg.{ext}', dpi=130, bbox_inches='tight')
    print('saved 58c_phaseseg.{png,pdf}; phases locate0-%d slide-%d rotate-%d' % (sl, rot, len(ee)))
if __name__ == '__main__':
    main()
