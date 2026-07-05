import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 7, 'axes.labelsize': 7.5, 'axes.titlesize': 8, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.spines.right': False, 'axes.spines.top': False, 'axes.linewidth': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 600})
DATA_DIR = '/path/to/CCoL_plus/scripts/viz/figs_m0p5_data'
OUT_DIR = '/path/to/writing_tmm/figs'
ARCH_GROUPS = {'dp3_us': 'M0', 'ablation_concat': 'M0', 'ablation_no_ode': 'M0', 'ccol_full': 'M0', 'ccol_full_nousfusion': 'B-opt', 'ccol_full_3modal': 'B-opt', 'ccol_full_nousfusion_us8d': 'B-opt', 'ccol_full_nousfusion_nolang': 'B-opt'}
ARCH_DISPLAY = {'dp3_us': 'dp3_us', 'ablation_concat': 'ablation_concat', 'ablation_no_ode': 'ablation_no_ode', 'ccol_full': 'ccol_full', 'ccol_full_nousfusion': 'P1  ccol_full_nousfusion', 'ccol_full_3modal': 'P4  ccol_full_3modal', 'ccol_full_nousfusion_us8d': 'P5  ccol_full_nousfusion_us8d', 'ccol_full_nousfusion_nolang': '       ccol_full_nousfusion_nolang'}
ARCH_ORDER = list(ARCH_GROUPS.keys())
CMAP_GOOD_BAD = LinearSegmentedColormap.from_list('good_bad', ['#3a6dbe', '#9fbedc', '#ecf0f5', '#f5d6c8', '#dc8a6e', '#a64a2c'])

def load_data():
    df16 = pd.read_csv(f'{DATA_DIR}/16_extended_v0_summary.csv')
    df19 = pd.read_csv(f'{DATA_DIR}/19_perturbation_eval.csv')
    df15 = pd.read_csv(f'{DATA_DIR}/15_task_aligned_metrics.csv')
    npz = np.load(f'{DATA_DIR}/16_extended_v0_arrays.npz', allow_pickle=True)
    rows = []
    for arch in ARCH_ORDER:
        ptfr = float(df16.loc[df16['arch'] == arch, 'PTFR_at_5mm_10deg'].iloc[0]) * 100.0
        jerk = float(df16.loc[df16['arch'] == arch, 'mean_jerk'].iloc[0]) / 100000.0
        md_mm = npz[f'{arch}__min_dist_to_gt_traj_step_m'] * 1000.0
        tmr3 = float((md_mm < 3.0).mean()) * 100.0
        min_dist_mean = float(md_mm.mean())
        sub = df19[(df19['arch'] == arch) & (df19['ctype'] == 'pc_subsample')]
        ptfr_1024 = float(sub.loc[sub['severity'] == 1024, 'TSR'].iloc[0]) * 100.0
        ptfr_128 = float(sub.loc[sub['severity'] == 128, 'TSR'].iloc[0]) * 100.0
        delta_pp_pc = ptfr_128 - ptfr_1024
        err_lat = float(df15.loc[df15['run'] == arch, 'err_lat_mean_mm'].iloc[0])
        rows.append({'arch': arch, 'PTFR': ptfr, 'TMR_3': tmr3, 'Jerk': jerk, 'DeltaPC': delta_pp_pc, 'err_lat': err_lat, 'min_dist': min_dist_mean})
    return pd.DataFrame(rows)

def fig_heatmap(df):
    metrics = [('PTFR', 'PTFR (%)', '$\\uparrow$', False), ('TMR_3', 'TMR$_3$ (%)', '$\\uparrow$', False), ('Jerk', 'Jerk ($\\times 10^5$)', '$\\downarrow$', True), ('DeltaPC', '$\\Delta$pp PC ($\\to 0$)', '$\\to 0$', 'delta')]
    n_archs = len(ARCH_ORDER)
    fig, ax = plt.subplots(figsize=(3.7, 3.2))
    color_grid = np.zeros((n_archs, len(metrics)))
    for j, (key, _, _, mode) in enumerate(metrics):
        vals = df[key].values
        if mode == 'delta':
            score = -np.abs(vals)
            score_norm = (score - score.min()) / (score.max() - score.min() + 1e-09)
        elif mode is True:
            score = -vals
            score_norm = (score - score.min()) / (score.max() - score.min() + 1e-09)
        else:
            score = vals
            score_norm = (score - score.min()) / (score.max() - score.min() + 1e-09)
        color_grid[:, j] = 1.0 - score_norm
    im = ax.imshow(color_grid, aspect='auto', cmap=CMAP_GOOD_BAD, vmin=0, vmax=1)
    for i, arch in enumerate(ARCH_ORDER):
        for j, (key, _, _, mode) in enumerate(metrics):
            v = df.loc[df['arch'] == arch, key].values[0]
            if key in ('PTFR', 'TMR_3'):
                txt = f'{v:.1f}'
            elif key == 'Jerk':
                txt = f'{v:.2f}'
            elif key == 'DeltaPC':
                sign = '+' if v >= 0 else '-'
                txt = f'{sign}{abs(v):.1f}'
            cval = color_grid[i, j]
            r, g, b, _ = CMAP_GOOD_BAD(cval)
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            tcol = 'white' if lum < 0.45 else '#202020'
            weight = 'bold' if mode == 'delta' and abs(v) == np.abs(df[key].values).min() or (mode is True and v == df[key].values.min()) or (mode is False and v == df[key].values.max()) else 'normal'
            ax.text(j, i, txt, ha='center', va='center', fontsize=6.5, color=tcol, fontweight=weight)
    ax.set_yticks(range(n_archs))
    ax.set_yticklabels([ARCH_DISPLAY[a] for a in ARCH_ORDER], fontsize=6.5)
    col_headers = [f'{name}\n{arrow}' for _, name, arrow, _ in metrics]
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(col_headers, fontsize=6.5)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.tick_params(top=False, bottom=False, left=False, right=False)
    ax.axhline(3.5, color='black', lw=1.0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(metrics), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_archs, 1), minor=True)
    ax.grid(which='minor', color='white', lw=0.8)
    ax.tick_params(which='minor', length=0)
    cax = fig.add_axes([0.92, 0.18, 0.018, 0.55])
    cb = mpl.colorbar.ColorbarBase(cax, cmap=CMAP_GOOD_BAD, norm=Normalize(vmin=0, vmax=1), orientation='vertical')
    cb.set_ticks([0.05, 0.95])
    cb.set_ticklabels(['best', 'worst'])
    cb.ax.tick_params(labelsize=6.0, length=0)
    cb.outline.set_linewidth(0.4)
    fig.subplots_adjust(left=0.3, right=0.9, top=0.88, bottom=0.04)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT_DIR}/m2_perf_heatmap.{ext}', bbox_inches='tight', dpi=600 if ext == 'png' else None)
    plt.close(fig)
    print('[OK] m2_perf_heatmap.{png,pdf}')

def fig_pareto(df):
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    M0_COL = '#9aa0a8'
    BO_BASE = '#7884B4'
    P1_COL = '#0F4D92'
    P6_COL = '#42949E'
    DOM_FILL = '#f3f3f3'
    point_style = {'dp3_us': dict(c=M0_COL, marker='s'), 'ablation_concat': dict(c=M0_COL, marker='^'), 'ablation_no_ode': dict(c=M0_COL, marker='v'), 'ccol_full': dict(c=M0_COL, marker='D'), 'ccol_full_nousfusion': dict(c=P1_COL, marker='o'), 'ccol_full_3modal': dict(c=BO_BASE, marker='s'), 'ccol_full_nousfusion_us8d': dict(c=P6_COL, marker='^'), 'ccol_full_nousfusion_nolang': dict(c=BO_BASE, marker='v')}
    pts = df[['err_lat', 'Jerk']].values
    pareto_idx = []
    for i in range(len(pts)):
        dominated = False
        for j in range(len(pts)):
            if i == j:
                continue
            if pts[j, 0] <= pts[i, 0] and pts[j, 1] <= pts[i, 1] and (pts[j, 0] < pts[i, 0] or pts[j, 1] < pts[i, 1]):
                dominated = True
                break
        if not dominated:
            pareto_idx.append(i)
    front = df.iloc[pareto_idx].sort_values('err_lat')
    x_lo, x_hi = (df['err_lat'].min() - 0.25, df['err_lat'].max() + 0.4)
    y_lo, y_hi = (df['Jerk'].min() - 0.04, df['Jerk'].max() + 0.04)
    fx = list(front['err_lat'].values)
    fy = list(front['Jerk'].values)
    poly_x = [fx[0]] + fx + [x_hi, x_hi]
    poly_y = [y_hi] + fy + [fy[-1], y_hi]
    ax.fill(poly_x, poly_y, color=DOM_FILL, zorder=0, alpha=0.7)
    ax.plot(fx, fy, color='#404040', ls='--', lw=0.7, zorder=2, alpha=0.7)
    label_offset = {'ccol_full_nousfusion': (0.1, 0.0, 'left', 'center'), 'ccol_full_3modal': (0.07, -0.02, 'left', 'top'), 'ccol_full_nousfusion_us8d': (0.07, 0.02, 'left', 'bottom'), 'ccol_full_nousfusion_nolang': (0.07, 0.0, 'left', 'center'), 'dp3_us': (0.07, 0.0, 'left', 'center'), 'ccol_full': (0.07, 0.0, 'left', 'center'), 'ablation_concat': (0.07, 0.0, 'left', 'center'), 'ablation_no_ode': (0.07, 0.0, 'left', 'center')}
    short_labels = {'dp3_us': 'dp3_us', 'ablation_concat': 'concat', 'ablation_no_ode': 'no_ode', 'ccol_full': 'ccol_full', 'ccol_full_nousfusion': 'P1', 'ccol_full_3modal': 'P4', 'ccol_full_nousfusion_us8d': 'P5', 'ccol_full_nousfusion_nolang': 'nolang'}
    for _, row in df.iterrows():
        arch = row['arch']
        sty = point_style[arch]
        is_h = arch in ('ccol_full_nousfusion', 'ccol_full_nousfusion_us8d')
        ax.scatter(row['err_lat'], row['Jerk'], c=sty['c'], marker=sty['marker'], s=110 if is_h else 45, edgecolor='black' if is_h else 'none', linewidth=0.8 if is_h else 0, zorder=4 if is_h else 3, alpha=0.95)
        dx, dy, ha, va = label_offset[arch]
        weight = 'bold' if is_h else 'normal'
        ax.annotate(short_labels[arch], (row['err_lat'], row['Jerk']), xytext=(row['err_lat'] + dx, row['Jerk'] + dy), fontsize=6.0, ha=ha, va=va, fontweight=weight, color=sty['c'] if is_h else '#404040')
    mid = front.iloc[len(front) // 2]
    ax.annotate('Pareto frontier', xy=(mid['err_lat'], mid['Jerk']), xytext=(mid['err_lat'] - 0.6, mid['Jerk'] + 0.04), fontsize=6.2, color='#404040', style='italic', arrowprops=dict(arrowstyle='-', color='#808080', lw=0.5))
    ax.text(x_hi - 0.2, y_hi - 0.01, 'dominated region', ha='right', va='top', fontsize=6.5, color='#888888', style='italic')
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.invert_xaxis()
    ax.invert_yaxis()
    ax.set_xlabel('err$_{\\mathrm{lat}}$ (mm) -- same-time pose accuracy ($\\downarrow$ better)')
    ax.set_ylabel('Jerk ($\\times 10^5$) -- trajectory smoothness ($\\downarrow$ better)')
    ax.set_title('M2 Pareto trade-off: per-axis pose vs trajectory smoothness')
    ax.grid(True, ls=':', alpha=0.35, lw=0.4)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT_DIR}/m2_pareto_errlat_jerk.{ext}', bbox_inches='tight', dpi=600 if ext == 'png' else None)
    plt.close(fig)
    print('[OK] m2_pareto_errlat_jerk.{png,pdf}')
if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_data()
    print('Loaded data for', len(df), 'architectures.')
    fig_heatmap(df)
    fig_pareto(df)
    print('\nDone. 2 Nature-style figures under', OUT_DIR)
