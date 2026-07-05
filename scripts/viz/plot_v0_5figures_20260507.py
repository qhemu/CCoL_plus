from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['legend.frameon'] = False
plt.rcParams['font.size'] = 9
METHOD_COLORS = {'dp3_baseline': '#4D4D4D', 'dp3_us': '#CFCECE', 'ablation_concat': '#A8A8A8', 'ablation_no_ode': '#5DA84F', 'ccol_full': '#0F4D92'}
METHOD_LABELS = {'dp3_baseline': 'dp3_baseline', 'dp3_us': 'dp3_us', 'ablation_concat': 'ablation_concat', 'ablation_no_ode': 'ablation_no_ode', 'ccol_full': 'ccol_full (ours)'}
COMPONENT_COLORS = {'US': '#CFCECE', 'lang_concat': '#A8A8A8', 'CSA': '#5DA84F', 'MCC': '#0F4D92'}
THIS_DIR = Path(__file__).resolve().parent
DATA_DIR = THIS_DIR / 'figs_v0_data'
CSV_TASK_ALIGNED = DATA_DIR / '15_task_aligned_metrics.csv'
CSV_PERTURBATION = DATA_DIR / '19_perturbation_eval.csv'
NPZ_EXTENDED = DATA_DIR / '16_extended_v0_arrays.npz'

def load_jerk() -> dict[str, float]:
    out = {}
    with open(CSV_TASK_ALIGNED, newline='') as f:
        for row in csv.DictReader(f):
            out[row['run']] = float(row['Jerk_mean_per_window'])
    return out

def load_ptfr_legacy() -> dict[str, float]:
    out = {}
    with open(CSV_TASK_ALIGNED, newline='') as f:
        for row in csv.DictReader(f):
            out[row['run']] = float(row['TSR'])
    return out

def load_perturbation():
    out = defaultdict(lambda: defaultdict(dict))
    with open(CSV_PERTURBATION, newline='') as f:
        for row in csv.DictReader(f):
            out[row['arch']][row['ctype']][float(row['severity'])] = float(row['TSR'])
    return out

def load_extended():
    return np.load(NPZ_EXTENDED)

def fig_alpha(out_path_no_ext: Path):
    jerk = load_jerk()
    bj = jerk['dp3_baseline']
    archs_show = ['dp3_us', 'ablation_concat', 'ablation_no_ode', 'ccol_full']
    reduction = {a: 100 * (bj - jerk[a]) / bj for a in archs_show}
    archs_show.sort(key=lambda a: -reduction[a])
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    y_pos = np.arange(len(archs_show))[::-1]
    values = [reduction[a] for a in archs_show]
    colors = [METHOD_COLORS[a] for a in archs_show]
    bars = ax.barh(y_pos, values, color=colors, edgecolor='black', linewidth=0.4, height=0.62)
    for bar, v in zip(bars, values):
        ax.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f'{v:.1f}%', va='center', fontsize=8.5)
    if 'ablation_concat' in reduction and 'ablation_no_ode' in reduction:
        v_concat = reduction['ablation_concat']
        v_noode = reduction['ablation_no_ode']
        delta = v_noode - v_concat
        y_concat = list(archs_show[::-1]).index('ablation_concat')
        y_noode = list(archs_show[::-1]).index('ablation_no_ode')
        ax.annotate('', xy=(v_noode, y_noode + 0.32), xytext=(v_concat, y_concat - 0.32), arrowprops=dict(arrowstyle='-|>', color='#222', lw=0.8))
        ax.text((v_concat + v_noode) / 2 - 1, (y_concat + y_noode) / 2, f'+{delta:.1f}pp\nfrom CSA', fontsize=7.8, color='#222', ha='right', va='center', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5))
    if 'ablation_no_ode' in reduction and 'ccol_full' in reduction:
        v_noode = reduction['ablation_no_ode']
        v_full = reduction['ccol_full']
        delta = v_full - v_noode
        y_noode = list(archs_show[::-1]).index('ablation_no_ode')
        y_full = list(archs_show[::-1]).index('ccol_full')
        ax.annotate('', xy=(v_full, y_full + 0.32), xytext=(v_noode, y_noode - 0.32), arrowprops=dict(arrowstyle='-|>', color='#222', lw=0.8))
        ax.text((v_noode + v_full) / 2 - 1, (y_noode + y_full) / 2, f'+{delta:.1f}pp\nfrom MCC', fontsize=7.8, color='#222', ha='right', va='center', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5))
    ax.set_yticks(y_pos)
    ax.set_yticklabels([METHOD_LABELS[a] for a in archs_show], fontsize=9)
    ax.set_xlabel('Jerk reduction from dp3_baseline (%)', fontsize=9)
    ax.set_title('Integrated-jerk reduction (longer = better)', fontsize=10, loc='left')
    ax.set_xlim(0, max(values) * 1.2)
    ax.grid(axis='x', alpha=0.25, linewidth=0.4)
    ax.tick_params(axis='x', labelsize=8.5, length=3, width=0.6)
    fig.tight_layout(pad=1.0)
    fig.savefig(f'{out_path_no_ext}.svg', bbox_inches='tight')
    fig.savefig(f'{out_path_no_ext}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'α saved → {out_path_no_ext}.{{svg,png}}')

def fig_gamma(out_path_no_ext: Path):
    jerk = load_jerk()
    bj = jerk['dp3_baseline']
    contrib_US = 100 * (bj - jerk['dp3_us']) / bj
    contrib_lang = 100 * (jerk['dp3_us'] - jerk['ablation_concat']) / bj
    contrib_CSA = 100 * (jerk['ablation_concat'] - jerk['ablation_no_ode']) / bj
    contrib_MCC = 100 * (jerk['ablation_no_ode'] - jerk['ccol_full']) / bj
    arch_components = {'dp3_baseline': [], 'dp3_us': ['US'], 'ablation_concat': ['US', 'lang_concat'], 'ablation_no_ode': ['US', 'lang_concat', 'CSA'], 'ccol_full': ['US', 'lang_concat', 'CSA', 'MCC']}
    contrib = {'US': contrib_US, 'lang_concat': contrib_lang, 'CSA': contrib_CSA, 'MCC': contrib_MCC}
    arch_order = ['ccol_full', 'ablation_no_ode', 'ablation_concat', 'dp3_us', 'dp3_baseline']
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    y_pos = np.arange(len(arch_order))[::-1]
    component_order = ['US', 'lang_concat', 'CSA', 'MCC']
    component_labels = {'US': '+US encoder', 'lang_concat': '+language (concat)', 'CSA': '+bidir CSA', 'MCC': '+MCC NeuralODE (ours)'}
    for i, arch in enumerate(arch_order):
        running = 0.0
        comps = arch_components[arch]
        for c in component_order:
            if c not in comps:
                continue
            v = contrib[c]
            ax.barh(y_pos[i], v, left=running, color=COMPONENT_COLORS[c], edgecolor='black', linewidth=0.3, height=0.62, label=component_labels[c] if i == 0 else '_nolegend_')
            running += v
        if running > 0.5:
            ax.text(running + 0.6, y_pos[i], f'{running:.1f}%', va='center', fontsize=8.5)
        else:
            ax.text(0.5, y_pos[i], '0%', va='center', fontsize=8.5, color='#666')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([METHOD_LABELS[a] for a in arch_order], fontsize=9)
    ax.set_xlabel('Cumulative jerk reduction from dp3_baseline (%)', fontsize=9)
    ax.set_title('Architectural decomposition of jerk reduction', fontsize=10, loc='left')
    ax.set_xlim(0, contrib_US + contrib_lang + contrib_CSA + contrib_MCC + 6)
    ax.grid(axis='x', alpha=0.25, linewidth=0.4)
    ax.tick_params(axis='x', labelsize=8.5, length=3, width=0.6)
    leg = ax.legend(loc='lower right', fontsize=7.5, ncol=1, framealpha=0.92)
    fig.tight_layout(pad=1.0)
    fig.savefig(f'{out_path_no_ext}.svg', bbox_inches='tight')
    fig.savefig(f'{out_path_no_ext}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'γ saved → {out_path_no_ext}.{{svg,png}}')

def fig_m1_tmr(out_path_no_ext: Path):
    arr = load_extended()
    eps_grid = np.linspace(0.0001, 0.015, 200)
    arch_order = ['ccol_full', 'ablation_no_ode', 'ablation_concat', 'dp3_us', 'dp3_baseline']
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    line_styles = {'ccol_full': '-', 'ablation_no_ode': '-', 'ablation_concat': '--', 'dp3_us': '--', 'dp3_baseline': ':'}
    for arch in arch_order:
        key = f'{arch}__min_dist_to_gt_traj_step_m'
        if key not in arr.files:
            continue
        d = arr[key]
        tmr = np.array([(d < e).mean() * 100 for e in eps_grid])
        is_hero = arch == 'ccol_full'
        ax.plot(eps_grid * 1000, tmr, color=METHOD_COLORS[arch], linewidth=2.4 if is_hero else 1.4, linestyle=line_styles[arch], label=METHOD_LABELS[arch], zorder=10 if is_hero else 5)
    for eps_marker, label in [(2.0, '$\\varepsilon=2$ mm'), (5.0, '$\\varepsilon=5$ mm')]:
        ax.axvline(eps_marker, color='#888', linestyle=':', linewidth=0.6, zorder=1)
        ax.text(eps_marker, 102, label, ha='center', fontsize=7.5, color='#666')
    ax.set_xlabel('Distance threshold $\\varepsilon$ to GT trajectory (mm)', fontsize=9)
    ax.set_ylabel('TMR ($\\varepsilon$) (%)', fontsize=9)
    ax.set_title('TMR vs $\\varepsilon$ (closest-distance to demonstrator path)', fontsize=10, loc='left')
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.tick_params(labelsize=8.5, length=3, width=0.6)
    leg = ax.legend(loc='lower right', fontsize=7.8, framealpha=0.92)
    fig.tight_layout(pad=1.0)
    fig.savefig(f'{out_path_no_ext}.svg', bbox_inches='tight')
    fig.savefig(f'{out_path_no_ext}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'M1 saved → {out_path_no_ext}.{{svg,png}}')

def fig_m2_radar(out_path_no_ext: Path):
    pert = load_perturbation()
    arch_order = ['ccol_full', 'ablation_no_ode', 'ablation_concat', 'dp3_us', 'dp3_baseline']
    pert_specs = [('pc_subsample', 1024.0, 128.0, 'PC density\n(1024→128)', True), ('us_dropout', 0.0, 1.0, 'US dropout\n(0→100%)', True), ('us_gauss', 0.0, 0.2, 'US Gauss\n(σ→0.2)', True), ('proprio_jit', 0.0, 0.01, 'Proprio jitter*\n(0→10 mm)', False)]
    retention_table = {}
    for arch in arch_order:
        rs = []
        for ctype, sev_clean, sev_corrupt, _, _ in pert_specs:
            tsr_c = pert[arch][ctype][sev_clean]
            tsr_p = pert[arch][ctype][sev_corrupt]
            rs.append(tsr_p / tsr_c * 100 if tsr_c > 0 else 0.0)
        retention_table[arch] = rs
    fig = plt.figure(figsize=(9.8, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.92], wspace=0.3)
    ax_r = fig.add_subplot(gs[0], projection='polar')
    ax_b = fig.add_subplot(gs[1])
    angles = np.linspace(0, 2 * np.pi, len(pert_specs), endpoint=False)
    angles_closed = np.concatenate([angles, [angles[0]]])
    ax_r.set_theta_offset(np.pi / 2)
    ax_r.set_theta_direction(-1)
    line_styles = {'ccol_full': '-', 'ablation_no_ode': '-', 'ablation_concat': '--', 'dp3_us': '--', 'dp3_baseline': ':'}
    for arch in arch_order:
        retention = retention_table[arch] + [retention_table[arch][0]]
        is_hero = arch == 'ccol_full'
        ax_r.plot(angles_closed, retention, color=METHOD_COLORS[arch], linewidth=2.4 if is_hero else 1.3, linestyle=line_styles[arch], marker='o' if is_hero else 's', markersize=5.5 if is_hero else 3.8, label=METHOD_LABELS[arch], zorder=10 if is_hero else 5)
        if is_hero:
            ax_r.fill(angles_closed, retention, color=METHOD_COLORS[arch], alpha=0.16, zorder=1)
    ax_r.set_xticks(angles)
    ax_r.set_xticklabels([s[3] for s in pert_specs], fontsize=8.5)
    for tlabel, spec in zip(ax_r.get_xticklabels(), pert_specs):
        if not spec[4]:
            tlabel.set_color('#888')
    ax_r.set_ylim(35, 110)
    ax_r.set_yticks([60, 80, 100])
    ax_r.set_yticklabels(['60', '80', '100'], fontsize=7.5)
    ax_r.set_rlabel_position(180 / len(pert_specs) * 0.4)
    ax_r.grid(alpha=0.4, linewidth=0.5)
    ax_r.set_title('Per-perturbation retention (% of clean PTFR)', fontsize=10, pad=14, loc='left')
    handles, labels = ax_r.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.3, -0.04), ncol=3, fontsize=7.8, framealpha=0.92)
    composite_idx = [i for i, s in enumerate(pert_specs) if s[4]]
    means = {arch: float(np.mean([retention_table[arch][i] for i in composite_idx])) for arch in arch_order}
    archs_sorted = sorted(arch_order, key=lambda a: means[a])
    y_pos = np.arange(len(archs_sorted))
    values = [means[a] for a in archs_sorted]
    colors = [METHOD_COLORS[a] for a in archs_sorted]
    bars = ax_b.barh(y_pos, values, color=colors, edgecolor='black', linewidth=0.4, height=0.62)
    for bar, v in zip(bars, values):
        ax_b.text(v + 0.5, bar.get_y() + bar.get_height() / 2, f'{v:.1f}%', va='center', fontsize=8.5)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([METHOD_LABELS[a] for a in archs_sorted], fontsize=8.5)
    ax_b.set_xlim(0, max(values) * 1.08)
    ax_b.set_xlabel('Mean retention across 3 cross-modal axes (%)', fontsize=9)
    ax_b.set_title('Composite retention (cross-modal only)', fontsize=10, loc='left')
    ax_b.text(0.0, -0.22, '* Proprioceptive jitter shown on radar but excluded from composite\n  (no within-group substitute available; see text).', transform=ax_b.transAxes, fontsize=7.2, color='#666', ha='left', va='top')
    ax_b.grid(axis='x', alpha=0.25, linewidth=0.4)
    ax_b.tick_params(axis='x', labelsize=8.5, length=3, width=0.6)
    fig.tight_layout(pad=1.0, rect=(0, 0.04, 1, 1))
    fig.savefig(f'{out_path_no_ext}.svg', bbox_inches='tight')
    fig.savefig(f'{out_path_no_ext}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'M2 saved → {out_path_no_ext}.{{svg,png}}')

def fig_m4_smoothtrack(out_path_no_ext: Path):
    jerk = load_jerk()
    ptfr = load_ptfr_legacy()
    arch_order = ['dp3_baseline', 'dp3_us', 'ablation_concat', 'ablation_no_ode', 'ccol_full']
    j_max = max(jerk.values())
    j_min = min(jerk.values())
    j_range = j_max - j_min
    smooth_score = {a: (j_max - jerk[a]) / j_range for a in arch_order}
    composite = {a: 0.5 * (ptfr[a] * 100) + 0.5 * (smooth_score[a] * 100) for a in arch_order}
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), gridspec_kw=dict(width_ratios=[1.05, 1.0]))
    ax = axes[0]
    label_offsets = {'dp3_baseline': (-0.5, -10, 'right', 'top'), 'dp3_us': (-0.5, 10, 'right', 'bottom'), 'ablation_concat': (0.3, -12, 'left', 'top'), 'ablation_no_ode': (0.35, -2, 'left', 'center'), 'ccol_full': (0.35, -3, 'left', 'center')}
    for arch in arch_order:
        x = ptfr[arch] * 100
        y = smooth_score[arch] * 100
        is_hero = arch == 'ccol_full'
        ax.scatter(x, y, color=METHOD_COLORS[arch], s=210 if is_hero else 110, marker='o' if is_hero else 's', edgecolors='black', linewidth=0.7, zorder=10 if is_hero else 5)
        dx, dy, ha, va = label_offsets[arch]
        ax.annotate(METHOD_LABELS[arch], xy=(x, y), xytext=(x + dx, y + dy), fontsize=8, color='#222', ha=ha, va=va, arrowprops=dict(arrowstyle='-', color='#888', lw=0.5))
    xs = np.linspace(11, 19.5, 50)
    for c in [25, 50]:
        ys = 2 * c - xs
        mask = (ys >= -10) & (ys <= 110)
        if mask.any():
            ax.plot(xs[mask], ys[mask], color='#cfcfcf', linewidth=0.7, linestyle=':', zorder=1)
            x_lab = xs[mask][0]
            y_lab = ys[mask][0]
            ax.text(x_lab + 0.05, y_lab - 4, f'composite = {c}', fontsize=7, color='#999', ha='left', zorder=1)
    ax.set_xlabel('PTFR (% of horizon steps inside 5 mm / 10° tube)', fontsize=9)
    ax.set_ylabel('Smoothness score (range-norm.; 0 = worst, 100 = best)', fontsize=9)
    ax.set_title('Smooth-Track Pareto map', fontsize=10, loc='left')
    ax.set_xlim(11, 19.5)
    ax.set_ylim(-15, 115)
    ax.grid(alpha=0.25, linewidth=0.4)
    ax.tick_params(labelsize=8.5, length=3, width=0.6)
    ax = axes[1]
    archs_sorted = sorted(arch_order, key=lambda a: composite[a])
    y_pos = np.arange(len(archs_sorted))
    values = [composite[a] for a in archs_sorted]
    colors = [METHOD_COLORS[a] for a in archs_sorted]
    bars = ax.barh(y_pos, values, color=colors, edgecolor='black', linewidth=0.4, height=0.62)
    for bar, v in zip(bars, values):
        ax.text(v + 1.0, bar.get_y() + bar.get_height() / 2, f'{v:.1f}', va='center', fontsize=8.5)
    ax.axvline(50, color='#B64342', linewidth=1.0, linestyle='--', alpha=0.6, zorder=1)
    ax.text(50.5, len(archs_sorted) - 0.4, '50% mark', fontsize=7.5, color='#B64342', va='center')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([METHOD_LABELS[a] for a in archs_sorted], fontsize=8.5)
    ax.set_xlabel('Smooth-Track composite (mean of PTFR % and smoothness %)', fontsize=9)
    ax.set_title('Composite score (higher = better)', fontsize=10, loc='left')
    ax.set_xlim(0, max(values) * 1.15)
    ax.grid(axis='x', alpha=0.25, linewidth=0.4)
    ax.tick_params(axis='x', labelsize=8.5, length=3, width=0.6)
    fig.tight_layout(pad=1.0)
    fig.savefig(f'{out_path_no_ext}.svg', bbox_inches='tight')
    fig.savefig(f'{out_path_no_ext}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'M4 saved → {out_path_no_ext}.{{svg,png}}')

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fig_alpha(DATA_DIR / '40_jerk_reduction_alpha')
    fig_gamma(DATA_DIR / '41_jerk_decomposition_gamma')
    fig_m1_tmr(DATA_DIR / '42_tmr_curve_m1')
    fig_m2_radar(DATA_DIR / '43_perturbation_radar_m2')
    fig_m4_smoothtrack(DATA_DIR / '44_smooth_track_m4')
if __name__ == '__main__':
    main()
