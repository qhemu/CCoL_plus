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
REP_FRAME = 125
VIEWS = [('3/4 front', 22, -55), ('side (up/down + depth)', 8, -5), ('3/4 other side', 22, -125)]

def to_cam(pts):
    T = np.linalg.inv(np.array(yaml.safe_load(open(CALIB))['T_base_cam']['matrix'], float))
    return (T @ np.concatenate([pts, np.ones((len(pts), 1))], 1).T).T[:, :3]

def main():
    d = np.load(DATA / '56_attn_on_traj_A_vim_Bopt.npz', allow_pickle=True)
    ee = d['ee_cam']
    col = d['color_sig']
    rot_on = int(d['rot_on'])
    z = zarr.open(VAL_ZARR, 'r')
    pc = to_cam(z['data/point_cloud'][REP_FRAME, :, :3])
    ex, ey, ez = (ee[:, 0], ee[:, 2], -ee[:, 1])
    px, py, pz = (pc[:, 0], pc[:, 2], -pc[:, 1])
    m = 0.04
    lim = {'x': (ex.min() - m, ex.max() + m), 'z': (ey.min() - m, ey.max() + m), 'y': (ez.min() - m, ez.max() + m)}
    pin = (px >= lim['x'][0]) & (px <= lim['x'][1]) & (py >= lim['z'][0]) & (py <= lim['z'][1]) & (pz >= lim['y'][0]) & (pz <= lim['y'][1])
    fig = plt.figure(figsize=(16, 5.6))
    for k, (name, el, az) in enumerate(VIEWS):
        ax = fig.add_subplot(1, 3, k + 1, projection='3d')
        ax.scatter(px[pin], py[pin], pz[pin], c='#cccccc', s=5, alpha=0.18, linewidths=0)
        ax.plot(ex[:rot_on + 1], ey[:rot_on + 1], ez[:rot_on + 1], color='#555', lw=1.4, alpha=0.6)
        ax.plot(ex[rot_on:], ey[rot_on:], ez[rot_on:], color='#555', lw=3.2, alpha=0.8)
        sc = ax.scatter(ex, ey, ez, c=col, cmap='turbo', s=26, alpha=0.95, linewidths=0)
        ax.scatter([ex[0]], [ey[0]], [ez[0]], s=150, c='lime', edgecolor='black', linewidths=1.5, label='start', zorder=20)
        ax.scatter([ex[rot_on]], [ey[rot_on]], [ez[rot_on]], s=150, c='orange', marker='D', edgecolor='black', linewidths=1.5, label='rotate onset', zorder=20)
        ax.scatter([ex[-1]], [ey[-1]], [ez[-1]], s=160, c='red', marker='X', edgecolor='black', linewidths=1.5, label='end', zorder=20)
        ax.view_init(elev=el, azim=az)
        ax.set_xlim(lim['x'])
        ax.set_ylim(lim['z'])
        ax.set_zlim(lim['y'])
        ax.set_xlabel('$x_{\\mathrm{cam}}$', fontsize=8)
        ax.set_ylabel('$z_{\\mathrm{cam}}$(depth)', fontsize=8)
        ax.set_zlabel('$-y_{\\mathrm{cam}}$(up)', fontsize=8)
        ax.tick_params(labelsize=6)
        ax.set_title(f'{name}\n(elev={el}, azim={az})', fontsize=10)
        if k == 0:
            ax.legend(loc='upper left', fontsize=8)
    cb = fig.colorbar(sc, ax=fig.axes, fraction=0.012, pad=0.02)
    cb.set_label('lang$\\leftarrow$pc (language$\\to$vision) attention', fontsize=9)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle('EE scan path from 3 angles (thick = rotate phase) colored by lang$\\leftarrow$pc attention — A_vim 20/3 val ep.1', fontsize=11, y=1.0)
    for ext in ('png', 'pdf'):
        fig.savefig(DATA / f'58_traj_multiangle.{ext}', dpi=150, bbox_inches='tight')
    print('saved 58_traj_multiangle.{png,pdf}; rotate onset window =', rot_on)
if __name__ == '__main__':
    main()
