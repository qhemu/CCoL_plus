from __future__ import annotations
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
CSV_PATH = Path(__file__).resolve().parent / 'figs_v0_data' / '15_task_aligned_metrics.csv'
OUT_PATH = Path(__file__).resolve().parent / 'figs_v0_data' / '30_jerk_bar.png'
DISPLAY_ORDER = ['dp3_baseline', 'dp3_us', 'ablation_concat', 'ablation_no_ode', 'ccol_full']
COLORS = {'dp3_baseline': '#888888', 'dp3_us': '#4878d0', 'ablation_concat': '#ee854a', 'ablation_no_ode': '#6acc64', 'ccol_full': '#d65f5f'}
DISPLAY_NAMES = {'dp3_baseline': 'dp3_baseline\n(no US, no CSA, no MCC)', 'dp3_us': 'dp3_us\n(+US, no CSA, no MCC)', 'ablation_concat': 'ablation_concat\n(+US+lang concat, no MCC)', 'ablation_no_ode': 'ablation_no_ode\n(bidir CSA, no MCC)', 'ccol_full': 'ccol_full\n(bidir CSA + MCC, ours)'}

def load_jerk(csv_path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            out[row['run']] = float(row['Jerk_mean_per_window'])
    return out

def main() -> None:
    jerk = load_jerk(CSV_PATH)
    arches = [a for a in DISPLAY_ORDER if a in jerk]
    values = np.array([jerk[a] for a in arches]) / 100000.0
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(arches))[::-1]
    colors = [COLORS[a] for a in arches]
    bars = ax.barh(y, values, color=colors, edgecolor='black', linewidth=0.5, height=0.7)
    for bar, v in zip(bars, values):
        ax.text(v + 0.04, bar.get_y() + bar.get_height() / 2, f'{v:.2f}', va='center', fontsize=9)
    baseline = jerk['dp3_baseline'] / 100000.0
    ax.axvline(baseline, color='#888888', linestyle=':', linewidth=0.9, alpha=0.6)
    if 'ablation_concat' in jerk and 'ablation_no_ode' in jerk:
        v_concat = jerk['ablation_concat'] / 100000.0
        v_noode = jerk['ablation_no_ode'] / 100000.0
        delta_pct = 100 * (v_concat - v_noode) / v_concat
        y_concat = list(arches[::-1]).index('ablation_concat')
        y_noode = list(arches[::-1]).index('ablation_no_ode')
        ax.annotate('', xy=(v_noode, y_noode + 0.35), xytext=(v_concat, y_concat - 0.35), arrowprops=dict(arrowstyle='->', color='#444', lw=1.0))
        ax.text((v_concat + v_noode) / 2 - 0.15, (y_concat + y_noode) / 2, f'CSA: −{delta_pct:.0f}%', fontsize=9, color='#222', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2))
    if 'ablation_no_ode' in jerk and 'ccol_full' in jerk:
        v_noode = jerk['ablation_no_ode'] / 100000.0
        v_full = jerk['ccol_full'] / 100000.0
        delta_pct = 100 * (v_noode - v_full) / v_noode
        y_noode = list(arches[::-1]).index('ablation_no_ode')
        y_full = list(arches[::-1]).index('ccol_full')
        ax.annotate('', xy=(v_full, y_full + 0.35), xytext=(v_noode, y_noode - 0.35), arrowprops=dict(arrowstyle='->', color='#444', lw=1.0))
        ax.text((v_noode + v_full) / 2 - 0.1, (y_noode + y_full) / 2, f'MCC: −{delta_pct:.0f}%', fontsize=9, color='#222', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2))
    if 'dp3_baseline' in jerk and 'ccol_full' in jerk:
        overall = 100 * (jerk['dp3_baseline'] - jerk['ccol_full']) / jerk['dp3_baseline']
        ax.text(0.97, 0.04, f'Total: −{overall:.0f}% (CSA + MCC)', transform=ax.transAxes, ha='right', va='bottom', fontsize=10, fontweight='bold', color='#a02020', bbox=dict(facecolor='#fff5f5', edgecolor='#a02020', alpha=0.9, pad=4))
    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY_NAMES[a] for a in arches], fontsize=9)
    ax.set_xlabel('Integrated jerk on predicted translation ($\\times\\,10^{5}\\ \\mathrm{m\\,s^{-3}}$, lower is better)', fontsize=10)
    ax.set_title('v0 Finding 1: jerk decomposition (held-out val ep, DDIM T=10)', fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlim(0, max(values) * 1.18)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {OUT_PATH}')
if __name__ == '__main__':
    main()
