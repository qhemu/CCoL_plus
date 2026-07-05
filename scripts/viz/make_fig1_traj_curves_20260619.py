import os
import json
import importlib.util
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as mcm
HERE = Path(__file__).resolve().parent
RTD_PATH = HERE / 'render_traj_dense_open3d_20260619.py'
spec = importlib.util.spec_from_file_location('rtd', str(RTD_PATH))
rtd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rtd)
OUT = rtd.OUT
W, Hh = (rtd.W, rtd.Hh)
METHODS = [('M3_dp3_us_20p3_20260530', 'M3_dp3_us', 'DP3 w/ US', '#d62728'), ('M3_flowpolicy_20p3_20260530', 'M3_flowpolicy', 'FlowPolicy w/ US', '#9467bd'), ('M3_abl_noCSA_20p3_20260530', 'M3_abl_noCSA', 'CCoL$^{+}$ w/o CSA', '#ff7f0e'), ('M3_abl_noODE_20p3_20260530', 'M3_abl_noODE', 'CCoL$^{+}$ w/o MCC', '#1f77b4'), ('M3_A_vim_p1_20p3_20260530', 'M3_abl_discPen', 'CCoL$^{+}$', '#1a9e3b')]
METRICS = [('jerk_per_window', 'window', 1e-05, 'Jerk', 'low'), ('sparc_speed_aware_per_window', 'window', 1.0, 'SPARC (speed-aware)', 'high'), ('pose_err_step_m', 'step', 1000.0, 'Pose error (mm)', 'low'), ('min_dist_to_gt_traj_step_m', 'step', 1000.0, 'Distance to GT path (mm)', 'low'), ('cvr_step', 'cvr', 1.0, 'CVR', 'high')]
H = 16
BOUNDS = [0, 242, 466, 709]
GRID = 200
SMOOTH_W_BY = {'cvr_step': 25}
BAND_ALPHA_BY = {'cvr_step': 0.06}
YLIM_BY = {}

def reduce_win(arr, kind):
    if kind in ('step', 'cvr'):
        n = arr.shape[0] // H
        arr = np.nanmean(arr[:n * H].reshape(n, H).astype(float), axis=1)
    return arr.astype(float)

def smooth(y, w):
    if w <= 1:
        return y
    pad = w // 2
    yp = np.pad(y, pad, mode='edge')
    return np.convolve(yp, np.ones(w) / w, mode='same')[pad:-pad]

def epi_mean_std(s, w):
    xi = np.linspace(0, 255, GRID)
    segs = [np.interp(xi, np.linspace(0, 255, len(s[BOUNDS[i]:BOUNDS[i + 1]])), s[BOUNDS[i]:BOUNDS[i + 1]]) for i in range(3)]
    E = np.array(segs)
    return (xi, smooth(E.mean(0), w), smooth(E.std(0), w))

def draw_curve(ax, d, metric, kind, scale, title, direction):
    w = SMOOTH_W_BY.get(metric, 3)
    ba = BAND_ALPHA_BY.get(metric, 0.1)
    for _, ck, lbl, col in METHODS:
        k = f'{ck}__{metric}'
        if k not in d:
            continue
        ours = ck == 'M3_abl_discPen'
        full = reduce_win(d[k], kind) * scale
        xi, mu, sd = epi_mean_std(full, w)
        ax.fill_between(xi, mu - sd, mu + sd, color=col, alpha=ba, lw=0, zorder=1)
        ax.plot(xi, mu, color=col, ls='-' if ours else (0, (4, 2)), lw=2.2 if ours else 1.3, alpha=0.95, zorder=3 if ours else 2, label=lbl)
    arrow = {'low': ' ↓', 'high': ' ↑'}.get(direction, '')
    ax.set_title(title + arrow, fontsize=14, fontweight='bold', pad=3)
    ax.set_xlabel('Frame index', fontsize=13)
    ax.set_xlim(0, 255)
    ax.grid(True, alpha=0.2)
    ax.tick_params(labelsize=12)
    ax.margins(x=0.01)
    if metric in YLIM_BY:
        ax.set_ylim(*YLIM_BY[metric])
    elif direction == 'low':
        ax.set_ylim(bottom=0)

def render_traj_crops():
    data = np.load(rtd.NPZ)
    preds = {t: data[t] for t, _, _, _ in METHODS}
    ir_A, idn_A, _ = rtd.view_basis(rtd.ROT)
    base = np.array(rtd.BASE_OFFSET_CM) / 100.0
    pano_off = base + rtd.PANO_NUDGE_CM[0] / 100.0 * ir_A + rtd.PANO_NUDGE_CM[1] / 100.0 * idn_A
    keys = sorted((int(k) for k in json.load(open(os.path.join(rtd.DEMO_DIR, 'data.json'))).keys()))
    cloud_xyz, cloud_rgb = rtd.load_dense(keys[len(keys) // 2])
    cloud_rgb = (1 - rtd.WHITEN_BG) * cloud_rgb + rtd.WHITEN_BG * 1.0
    vmax = max((np.percentile(rtd.smoothness(preds[t]), 92) for t, _, _, _ in METHODS)) + 1e-09
    cloud_A = rtd.render(cloud_xyz, cloud_rgb, None, [], rtd.LOOKAT, rtd.ZOOM, rtd.ROT, rtd.VIEW_ROLL_DEG)
    cx0, cx1 = (int(0.03 * W), int(0.9 * W))
    cy0, cy1 = (int(0.3 / 7 * Hh), int(5.0 / 7 * Hh))
    imgs = []
    for t, _, lbl, col in METHODS:
        sm = rtd.smoothness(preds[t])
        tr = rtd.smooth_traj(preds[t] + pano_off, rtd.TRAJ_SMOOTH_W)
        beads = rtd.traj_mesh(tr, sm, vmax)
        ep = [([0.0, 0.9, 0.0], tr[0]), ([0.0, 0.0, 0.0], tr[-1])]
        full = rtd.render(cloud_xyz, cloud_rgb, beads, ep, rtd.LOOKAT, rtd.ZOOM, rtd.ROT, rtd.VIEW_ROLL_DEG)
        a = rtd.extract_and_rot(full, cloud_A, rtd.A_TRAJ_CW_DEG)[cy0:cy1, cx0:cx1]
        imgs.append((lbl, col, a))
        print(f'  rendered {lbl}', flush=True)
    return imgs

def load_cached_traj_crops():
    src = OUT / '66_fig1_traj_curves_pre_frameaxis.png'
    im = plt.imread(src)
    xs = [(265, 925), (1065, 1725), (1865, 2525), (2665, 3325), (3465, 4125)]
    return [(lbl, col, im[95:505, x0:x1]) for (_, _, lbl, col), (x0, x1) in zip(METHODS, xs)]

def main():
    print('rendering 5 trajectory crops ...', flush=True)
    traj_imgs = render_traj_crops()
    d = dict(np.load(OUT / '20p3_extended_arrays.npz'))
    im = OUT / '20p3_imagemetrics_arrays.npz'
    if im.exists():
        d.update(dict(np.load(im)))
    fig, axes = plt.subplots(2, 5, figsize=(23, 8.2), gridspec_kw={'height_ratios': [1.15, 1.0]})
    for j, (lbl, col, img) in enumerate(traj_imgs):
        ax = axes[0, j]
        ax.imshow(img)
        ax.set_title(lbl, fontsize=15, fontweight='bold', color=col)
        ax.axis('off')
    for j, m in enumerate(METRICS):
        draw_curve(axes[1, j], d, *m)
    fig.tight_layout(rect=[0.06, 0.0, 1, 0.99])
    fig.subplots_adjust(hspace=0.05, left=0.12)
    h, lab = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc='center', ncol=5, fontsize=14, bbox_to_anchor=(0.535, 0.55), frameon=True, framealpha=0.9, handlelength=2.4, columnspacing=1.6)
    smap = mcm.ScalarMappable(cmap=rtd.TRAJ_CMAP, norm=plt.Normalize(0, 1))
    cax = fig.add_axes([0.107, 0.58, 0.013, 0.34])
    cb = fig.colorbar(smap, cax=cax)
    cb.ax.yaxis.set_ticks_position('left')
    cb.ax.yaxis.set_label_position('left')
    cb.set_ticks([0.05, 0.95])
    cb.set_ticklabels(['smooth', 'jerky'])
    cb.set_label('trajectory smoothness', fontsize=13, labelpad=-48)
    cb.ax.tick_params(labelsize=13)
    p = OUT / '66_fig1_traj_curves.png'
    fig.savefig(p, dpi=200, bbox_inches='tight')
    fig.savefig(OUT / '66_fig1_traj_curves.pdf', bbox_inches='tight')
    print('saved', p, 'and .pdf')
if __name__ == '__main__':
    main()
