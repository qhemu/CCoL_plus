from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
VIZ_DIR = Path(__file__).resolve().parent
M0_DIR = VIZ_DIR / 'figs_v0_data'
M0p5_DIR = VIZ_DIR / 'figs_m0p5_data'
OUT_DIR = M0p5_DIR / 'comparison_m0_vs_m0p5'
DISPLAY_ORDER = ['dp3_baseline', 'dp3_us', 'ablation_concat', 'ablation_no_ode', 'ccol_full']
COLORS = {'dp3_baseline': '#888888', 'dp3_us': '#4878d0', 'ablation_concat': '#ee854a', 'ablation_no_ode': '#6acc64', 'ccol_full': '#d65f5f'}
DISPLAY_NAMES = {'dp3_baseline': 'dp3_baseline', 'dp3_us': 'dp3_us', 'ablation_concat': 'ablation_concat', 'ablation_no_ode': 'ablation_no_ode', 'ccol_full': 'ccol_full (ours)'}

def load_task_aligned(csv_path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not csv_path.exists():
        print(f'[warn] {csv_path} missing — using empty')
        return out
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            arch = row['run']
            out[arch] = {'TSR': float(row['TSR']), 'TSR_aniso': float(row['TSR_aniso']), 'Jerk': float(row['Jerk_mean_per_window']), 'SD_CDR': float(row['SD_CDR']), 'theta_perp': float(row['theta_perp_mean_deg']), 'n_windows': int(row['n_windows'])}
    return out

def load_extended(csv_path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not csv_path.exists():
        print(f'[warn] {csv_path} missing — using empty')
        return out
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            arch = row['arch']
            out[arch] = {'PTFR_5_10': float(row['PTFR_at_5mm_10deg']), 'TMR_5': float(row['TMR_at_5mm']), 'Jerk': float(row['mean_jerk']), 'pose_err': float(row['mean_pose_err_mm'])}
    return out

def load_pc_sparsity(csv_path: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = defaultdict(dict)
    if not csv_path.exists():
        print(f'[warn] {csv_path} missing — using empty')
        return out
    with open(csv_path, newline='') as f:
        for row in csv.DictReader(f):
            if row['ctype'] != 'pc_subsample':
                continue
            arch = row['arch']
            n = int(float(row['severity']))
            out[arch][n] = float(row['TSR']) * 100.0
    return out

def plot_jerk_compare(t_m0: dict, t_m0p5: dict, out_path: Path) -> None:
    arches = [a for a in DISPLAY_ORDER if a in t_m0 and a in t_m0p5]
    if not arches:
        print(f'[skip] {out_path.name}: no overlapping archs')
        return
    j_m0 = np.array([t_m0[a]['Jerk'] for a in arches]) / 100000.0
    j_m0p5 = np.array([t_m0p5[a]['Jerk'] for a in arches]) / 100000.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharex=True)
    for ax, vals, label, n_demo in [(axes[0], j_m0, 'M0 (5+1)', 5), (axes[1], j_m0p5, 'M2 (12+1)', 12)]:
        y = np.arange(len(arches))[::-1]
        colors = [COLORS[a] for a in arches]
        bars = ax.barh(y, vals, color=colors, edgecolor='black', linewidth=0.5, height=0.7)
        for bar, v in zip(bars, vals):
            ax.text(v + 0.04, bar.get_y() + bar.get_height() / 2, f'{v:.2f}', va='center', fontsize=9)
        if 'dp3_baseline' in arches:
            base = vals[arches.index('dp3_baseline')]
            ax.axvline(base, color='#888888', linestyle=':', linewidth=0.9, alpha=0.6)
        if 'dp3_baseline' in arches and 'ccol_full' in arches:
            v_base = vals[arches.index('dp3_baseline')]
            v_full = vals[arches.index('ccol_full')]
            pct = 100 * (v_base - v_full) / v_base
            ax.text(0.97, 0.04, f'ccol_full: −{pct:.0f}% vs dp3_baseline', transform=ax.transAxes, ha='right', va='bottom', fontsize=9, fontweight='bold', color='#a02020', bbox=dict(facecolor='#fff5f5', edgecolor='#a02020', alpha=0.9, pad=3))
        ax.set_yticks(y)
        ax.set_yticklabels([DISPLAY_NAMES[a] for a in arches], fontsize=9)
        ax.set_xlabel('Jerk ($\\times 10^5\\ \\mathrm{m/s^3}$, lower=better)', fontsize=9)
        ax.set_title(f'{label} — n_train={n_demo} demos', fontsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='x', alpha=0.3)
    xmax = max(j_m0.max(), j_m0p5.max()) * 1.18
    for ax in axes:
        ax.set_xlim(0, xmax)
    fig.suptitle('Finding 1: integrated jerk decomposition — M0 (paper) vs M2 (this expansion)', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')

def plot_pc_sparsity_compare(p_m0: dict, p_m0p5: dict, out_path: Path) -> None:
    n_points = [1024, 512, 256, 128]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, data, label, n_demo in [(axes[0], p_m0, 'M0 (5+1)', 5), (axes[1], p_m0p5, 'M2 (12+1)', 12)]:
        for arch in DISPLAY_ORDER:
            if arch not in data:
                continue
            try:
                raw = [data[arch][n] for n in n_points]
            except KeyError:
                continue
            if raw[0] <= 0:
                continue
            ys = [r / raw[0] * 100.0 for r in raw]
            ax.plot(n_points, ys, color=COLORS[arch], linestyle='-' if arch in ('ccol_full', 'ablation_no_ode') else '--', linewidth=2.4 if arch in ('ccol_full', 'ablation_no_ode') else 1.3, marker='o' if arch == 'ccol_full' else 's', markersize=6, label=f'{DISPLAY_NAMES[arch]}  ({ys[-1]:.0f}% @ 8×)')
        ax.axhline(100.0, color='#888888', linestyle=':', linewidth=0.8, zorder=0)
        ax.set_xscale('log', base=2)
        ax.set_xticks(n_points)
        ax.set_xticklabels([str(n) for n in n_points])
        ax.invert_xaxis()
        ax.set_xlabel('PC density (points/frame)', fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel('PTFR retention (% of clean)', fontsize=9)
        ax.set_title(f'{label} — n_train={n_demo} demos', fontsize=10)
        ax.grid(alpha=0.3)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_ylim(40, 115)
        leg = ax.legend(loc='lower left', fontsize=8, framealpha=0.92)
        leg.get_frame().set_edgecolor('#cccccc')
    fig.suptitle('Finding 2: PC-sparsity PTFR retention — M0 (paper) vs M2 (this expansion)', fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out_path}')

def write_combined_table(t_m0: dict, t_m0p5: dict, e_m0: dict, e_m0p5: dict, out_csv: Path, out_md: Path) -> None:
    rows = []
    header = ['arch', 'metric', 'M0_5+1', 'M2_12+1', 'delta_pct']
    for arch in DISPLAY_ORDER:
        if arch not in t_m0 or arch not in t_m0p5:
            continue
        for metric_name, key, src_m0, src_m0p5 in [('Jerk_x1e5', 'Jerk', t_m0, t_m0p5), ('TSR_aniso_pct', 'TSR_aniso', t_m0, t_m0p5), ('PTFR_5_10_pct', 'PTFR_5_10', e_m0, e_m0p5), ('TMR_5_pct', 'TMR_5', e_m0, e_m0p5), ('SD_CDR', 'SD_CDR', t_m0, t_m0p5)]:
            if arch not in src_m0 or arch not in src_m0p5:
                continue
            v0 = src_m0[arch][key]
            v1 = src_m0p5[arch][key]
            scale = 100000.0 if metric_name == 'Jerk_x1e5' else 100 if 'pct' in metric_name else 1
            v0d, v1d = (v0 / scale, v1 / scale)
            if metric_name == 'Jerk_x1e5':
                v0d, v1d = (v0 / 100000.0, v1 / 100000.0)
            elif 'pct' in metric_name:
                v0d, v1d = (v0 * 100, v1 * 100)
            delta_pct = 100 * (v1 - v0) / v0 if v0 != 0 else float('nan')
            rows.append([arch, metric_name, f'{v0d:.4g}', f'{v1d:.4g}', f'{delta_pct:+.1f}%'])
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f'Saved {out_csv}')
    with open(out_md, 'w') as f:
        f.write('# M0 (5+1) vs M2 (12+1) — full architectural ranking\n\n')
        f.write('| arch | metric | M0_5+1 | M0.5_12+1 | Δ% |\n')
        f.write('|---|---|---:|---:|---:|\n')
        for r in rows:
            f.write('| ' + ' | '.join(r) + ' |\n')
    print(f'Saved {out_md}')

def write_readme(t_m0: dict, t_m0p5: dict, e_m0: dict, e_m0p5: dict, p_m0: dict, p_m0p5: dict, out_path: Path) -> None:

    def ratio_at_8x(p, arch):
        try:
            raw = [p[arch][n] for n in (1024, 128)]
            return raw[1] / raw[0] * 100 if raw[0] > 0 else float('nan')
        except KeyError:
            return float('nan')

    def jerk_redux(t, arch_full='ccol_full', arch_base='dp3_baseline'):
        if arch_full not in t or arch_base not in t:
            return float('nan')
        return 100 * (t[arch_base]['Jerk'] - t[arch_full]['Jerk']) / t[arch_base]['Jerk']
    j_redux_m0 = jerk_redux(t_m0)
    j_redux_m0p5 = jerk_redux(t_m0p5)
    r8x_m0 = {a: ratio_at_8x(p_m0, a) for a in DISPLAY_ORDER}
    r8x_m0p5 = {a: ratio_at_8x(p_m0p5, a) for a in DISPLAY_ORDER}
    lines = []
    lines.append('# M0 (5+1) vs M2 (12+1) — Architectural-Findings Comparison\n')
    lines.append('Compares the §5.3 architectural findings already in the paper (M0 = 5 train + 1 val, 1250+250 frames) against the expanded M0.5 corpus (12 train + 1 val, 3000+250 frames added 2026-05-09).\n')
    lines.append('**No real-robot validation here — only re-running the same open-loop val-zarr eval that produced the M0 numbers.**\n')
    lines.append('Generated by `scripts/viz/compare_m0_vs_m0p5_20260510.py`.\n')
    lines.append('\n## Finding 1 — Integrated jerk decomposition\n')
    lines.append(f'- **Paper M0:** ccol_full reduces jerk by **{j_redux_m0:.0f}%** vs dp3_baseline (CSA −16% + MCC −9%).\n')
    if not np.isnan(j_redux_m0p5):
        lines.append(f'- **M0.5 (12 demos):** ccol_full reduces jerk by **{j_redux_m0p5:.0f}%** vs dp3_baseline.\n')
        if abs(j_redux_m0p5 - j_redux_m0) < 5:
            lines.append('- **Verdict: HOLDS.** The architectural advantage is corpus-independent — exactly what the §5.3 finding predicts.\n')
        elif j_redux_m0p5 > j_redux_m0:
            lines.append('- **Verdict: STRENGTHENS.** Larger corpus lets the temporal smoother + CSA contribute more.\n')
        else:
            lines.append('- **Verdict: WEAKENS.** Worth checking: does dp3_baseline get smoother purely from more memorization?\n')
    lines.append('\n## Finding 2 — PC-sparsity PTFR retention\n')
    lines.append('- **Paper M0:** ccol_full holds ≥91% PTFR at 8× decimation; ablations w/o CSA drop to 75–79%.\n')
    if r8x_m0p5['ccol_full'] is not None and (not np.isnan(r8x_m0p5['ccol_full'])):
        lines.append('- **M0.5 (12 demos), retention @ 8× (128 pts):**\n')
        for a in DISPLAY_ORDER:
            v = r8x_m0p5[a]
            v0 = r8x_m0[a]
            if not np.isnan(v) and (not np.isnan(v0)):
                lines.append(f'  - {DISPLAY_NAMES[a]}: M0 {v0:.0f}% → M0.5 {v:.0f}%  (Δ {v - v0:+.0f}pp)\n')
    lines.append('\n## Finding 3 — PTFR ranking on absolute scale (memorization vs generalization)\n')
    lines.append('- **Paper M0:** dp3_baseline 17.5% PTFR (1st) — interpreted as memorization on 5 demos. ccol_full 12.96%. The ranking is corpus-dependent and the paper flags this caveat.\n')
    if 'dp3_baseline' in t_m0p5 and 'ccol_full' in t_m0p5:
        ptfr_db = t_m0p5['dp3_baseline']['TSR_aniso'] * 100
        ptfr_cf = t_m0p5['ccol_full']['TSR_aniso'] * 100
        lines.append(f'- **M0.5 (12 demos):** dp3_baseline {ptfr_db:.1f}%, ccol_full {ptfr_cf:.1f}%.\n')
        if ptfr_cf > ptfr_db:
            lines.append('- **Verdict: RANKING FLIP** (ccol_full > dp3_baseline). The memorization advantage of dp3_baseline has eroded — exactly the §5.3 prediction. **This is paper-headline material.**\n')
        elif abs(ptfr_cf - ptfr_db) < 1.5:
            lines.append('- **Verdict: RANKING TIED.** Memorization gap closed but no flip yet — likely needs M1/M2 to fully invert.\n')
        else:
            lines.append('- **Verdict: dp3_baseline still ahead.** Needs more data; this matches the §5.3 caveat that the corpus is too small for absolute-PTFR comparison.\n')
    lines.append('\n## Source files\n')
    lines.append('- M0:    `scripts/viz/figs_v0_data/{15_task_aligned_metrics,16_extended_v0_summary,19_perturbation_eval}.csv`\n')
    lines.append('- M0.5:  `scripts/viz/figs_m0p5_data/{15_task_aligned_metrics,16_extended_v0_summary,19_perturbation_eval}.csv`\n')
    lines.append('- Plots: `scripts/viz/figs_m0p5_data/comparison_m0_vs_m0p5/{30_compare_jerk_bar,31_compare_pc_sparse_curve}.png`\n')
    lines.append('- Table: `scripts/viz/figs_m0p5_data/comparison_m0_vs_m0p5/40_compare_5arch_table.{csv,md}`\n')
    with open(out_path, 'w') as f:
        f.write('\n'.join(lines))
    print(f'Saved {out_path}')

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_m0 = load_task_aligned(M0_DIR / '15_task_aligned_metrics.csv')
    t_m0p5 = load_task_aligned(M0p5_DIR / '15_task_aligned_metrics.csv')
    e_m0 = load_extended(M0_DIR / '16_extended_v0_summary.csv')
    e_m0p5 = load_extended(M0p5_DIR / '16_extended_v0_summary.csv')
    p_m0 = load_pc_sparsity(M0_DIR / '19_perturbation_eval.csv')
    p_m0p5 = load_pc_sparsity(M0p5_DIR / '19_perturbation_eval.csv')
    print(f'M0   archs (task-aligned): {sorted(t_m0.keys())}')
    print(f'M0.5 archs (task-aligned): {sorted(t_m0p5.keys())}')
    plot_jerk_compare(t_m0, t_m0p5, OUT_DIR / '30_compare_jerk_bar.png')
    plot_pc_sparsity_compare(p_m0, p_m0p5, OUT_DIR / '31_compare_pc_sparse_curve.png')
    write_combined_table(t_m0, t_m0p5, e_m0, e_m0p5, OUT_DIR / '40_compare_5arch_table.csv', OUT_DIR / '40_compare_5arch_table.md')
    write_readme(t_m0, t_m0p5, e_m0, e_m0p5, p_m0, p_m0p5, OUT_DIR / 'README.md')
if __name__ == '__main__':
    main()
