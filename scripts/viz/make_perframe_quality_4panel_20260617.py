from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
OUT = HERE / 'figs_20p3_data'
NPZ = OUT / '20p3_extended_arrays.npz'
H = 16
BOUNDS = [0, 242, 466, 709]
GRID = 200
SMOOTH_W = 3
LW = 1.4
GT_SPEED = 0.1776
SMOOTH_W_BY = {'mask_area_step_px': 1, 'cvr_step': 15}
BAND_ALPHA_BY = {'cvr_step': 0.05}
DEFAULT_BAND_ALPHA = 0.12
METHODS = [('M3_dp3_us', 'DP3 w/ US', '#d62728', (0, (5, 2)), 3), ('M3_flowpolicy', 'FlowPolicy w/ US', '#9467bd', (0, (3, 1, 1, 1)), 3), ('M3_abl_noCSA', 'CCoL$^{+}$ w/o CSA', '#ff7f0e', (0, (1, 1)), 2), ('M3_abl_noODE', 'CCoL$^{+}$ w/o MCC', '#1f77b4', (0, (4, 1, 1, 1, 1, 1)), 2), ('M3_abl_discPen', 'CCoL$^{+}$', '#1a9e3b', '-', 5)]
HERO_ARCH = 'M3_abl_discPen'
PANEL_FONT = 11
MAIN = [('vel_fluct_per_window_m', 'window', 1000.0, 'Velocity fluct (mm)', 'low', 'zero'), ('acc_fluct_per_window_m', 'window', 1000.0, 'Acceleration fluct (mm)', 'low', 'zero'), ('jerk_per_window', 'window', 1e-05, 'Jerk', 'low', 'zero'), ('cvr_step', 'cvr', 1.0, 'CCA visibility rate', 'high', 'auto'), ('pose_err_step_m', 'step', 1000.0, 'Pose error (mm)', 'low', 'zero')]
APPENDIX = [('vel_fluct_per_window_m', 'window', 1000.0, 'Velocity fluct (mm)', 'low', 'zero'), ('acc_fluct_per_window_m', 'window', 1000.0, 'Acceleration fluct (mm)', 'low', 'zero'), ('sparc_per_window', 'window', 1.0, 'SPARC (raw)', 'high', 'auto'), ('jerk_ratio_vs_gt_per_window', 'window', 1.0, 'Jerk ratio vs GT', 'one', 'auto'), ('speed_ratio_vs_gt_per_window', 'window', 1.0, 'Speed ratio vs GT', 'one', 'auto'), ('mean_speed_per_window_m_per_s', 'window', 1.0, 'Mean speed (m/s ->GT)', 'gt', 'zero'), ('mask_area_step_px', 'step', 1.0, 'Mask area (px) [proxy]', 'high', 'zero'), ('theta_perp_step_deg', 'step', 1.0, 'theta-perp to surf (deg)', 'low', 'auto')]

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

def epi_mean_std(series709, w):
    xi = np.linspace(0, 255, GRID)
    segs = [np.interp(xi, np.linspace(0, 255, len(series709[BOUNDS[i]:BOUNDS[i + 1]])), series709[BOUNDS[i]:BOUNDS[i + 1]]) for i in range(3)]
    E = np.array(segs)
    return (xi, smooth(E.mean(0), w), smooth(E.std(0), w))

def ours_rank(means, direction):
    items = [(a, v) for a, v in means.items() if not np.isnan(v)]
    if direction == 'high':
        key = lambda x: -x[1]
    elif direction == 'one':
        key = lambda x: abs(x[1] - 1.0)
    elif direction == 'gt':
        key = lambda x: abs(x[1] - GT_SPEED)
    else:
        key = lambda x: x[1]
    order = [a for a, _ in sorted(items, key=key)]
    return (order.index(HERO_ARCH) + 1, len(order)) if HERO_ARCH in order else (None, len(order))

def draw(ax, d, metric, kind, scale, title, direction, ylim):
    w = SMOOTH_W_BY.get(metric, SMOOTH_W)
    band_a = BAND_ALPHA_BY.get(metric, DEFAULT_BAND_ALPHA)
    means = {}
    for arch, label, color, ls, z in METHODS:
        k = f'{arch}__{metric}'
        if k not in d:
            continue
        full = reduce_win(d[k], kind) * scale
        means[arch] = np.nanmean(full)
        xi, mu, sd = epi_mean_std(full, w)
        ax.fill_between(xi, mu - sd, mu + sd, color=color, alpha=band_a, zorder=z - 1, linewidth=0)
        ax.plot(xi, mu, color=color, ls=ls, lw=LW, alpha=0.96, zorder=z, label=label)
    arrow = {'low': ' ↓', 'high': ' ↑', 'one': ' →1', 'gt': ' →GT'}.get(direction, '')
    ax.set_title(title + arrow, fontsize=PANEL_FONT, fontweight='bold', pad=2)
    ax.set_xlabel('Frame index', fontsize=PANEL_FONT)
    ax.set_xlim(0, 255)
    ax.grid(True, alpha=0.2)
    ax.tick_params(labelsize=PANEL_FONT)
    ax.margins(x=0.01)
    if ylim == 'zero':
        ax.set_ylim(bottom=0)
    elif ylim == 'unit':
        ax.set_ylim(0, 1.02)

def render(d, panels, nrows, ncols, figsize, outname):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axf = np.atleast_1d(axes).ravel()
    for ax, panel in zip(axf, panels):
        draw(ax, d, *panel)
    for ax in axf[len(panels):]:
        ax.axis('off')
    _h, _l = axf[0].get_legend_handles_labels()
    fig.legend(_h, _l, loc='upper center', ncol=len(METHODS), fontsize=10.5, bbox_to_anchor=(0.5, 0.99), frameon=True, framealpha=0.93, handlelength=2.8, columnspacing=1.8)
    top = 0.86 if nrows == 1 else 0.93
    bottom = 0.06 if nrows == 1 else 0.04
    fig.tight_layout(rect=[0, bottom, 1, top])
    p = OUT / outname
    fig.savefig(p, dpi=150, bbox_inches='tight')
    fig.savefig(p.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    print('saved', p, 'and .pdf')

def main():
    d = dict(np.load(NPZ))
    img = NPZ.parent / '20p3_imagemetrics_arrays.npz'
    if img.exists():
        d.update(dict(np.load(img)))
    render(d, MAIN, 1, 5, (22, 4.3), '61_perframe_quality_MAIN_20p3.png')
    render(d, APPENDIX, 2, 4, (21, 7.8), '62_perframe_quality_APPENDIX_20p3.png')
if __name__ == '__main__':
    main()
