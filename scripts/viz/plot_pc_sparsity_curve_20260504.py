from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
CSV_PATH = Path(__file__).resolve().parent / 'figs_v0_data' / '19_perturbation_eval.csv'
OUT_PATH = Path(__file__).resolve().parent / 'figs_v0_data' / '31_pc_sparse_curve.png'
DISPLAY_ORDER = ['ccol_full', 'ablation_no_ode', 'ablation_concat', 'dp3_us', 'dp3_baseline']
STYLE = {'ccol_full': dict(color='#d62728', linestyle='-', linewidth=2.4, marker='o', markersize=7, label='ccol_full (CSA, ours)'), 'ablation_no_ode': dict(color='#2ca02c', linestyle='-', linewidth=2.4, marker='s', markersize=7, label='ablation_no_ode (CSA)'), 'ablation_concat': dict(color='#ff7f0e', linestyle='--', linewidth=1.4, marker='^', markersize=6, label='ablation_concat (no CSA)'), 'dp3_us': dict(color='#1f77b4', linestyle='--', linewidth=1.4, marker='v', markersize=6, label='dp3_us (no CSA)'), 'dp3_baseline': dict(color='#7f7f7f', linestyle=':', linewidth=1.4, marker='D', markersize=6, label='dp3_baseline (no CSA, no US)')}
N_POINTS_ORDER = [1024, 512, 256, 128]

def load_pc_subsample(csv_path: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = defaultdict(dict)
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['ctype'] != 'pc_subsample':
                continue
            arch = row['arch']
            n = int(float(row['severity']))
            out[arch][n] = float(row['TSR']) * 100.0
    return out

def main() -> None:
    data = load_pc_subsample(CSV_PATH)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for arch in DISPLAY_ORDER:
        if arch not in data:
            continue
        raw = [data[arch][n] for n in N_POINTS_ORDER]
        if raw[0] > 0:
            ys = [r / raw[0] * 100.0 for r in raw]
        else:
            ys = [float('nan')] * len(raw)
        retention_8x = ys[-1]
        style = dict(STYLE[arch])
        style['label'] = f"{style['label']}  ({retention_8x:.0f}% @ 8×)"
        ax.plot(N_POINTS_ORDER, ys, **style)
    ax.axhline(100.0, color='#888888', linestyle=':', linewidth=0.8, zorder=0)
    ax.set_xscale('log', base=2)
    ax.set_xticks(N_POINTS_ORDER)
    ax.set_xticklabels([str(n) for n in N_POINTS_ORDER])
    ax.invert_xaxis()
    ax.set_xlabel('Point cloud density (number of points per frame, log scale)', fontsize=10)
    ax.set_ylabel('PTFR retention (% of clean)', fontsize=10)
    ax.set_title('v0 Finding 2: PTFR retention vs point-cloud density', fontsize=11)
    ax.grid(alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(60, 112)
    leg = ax.legend(loc='lower left', fontsize=8.5, framealpha=0.92)
    leg.get_frame().set_edgecolor('#cccccc')
    ax.axvspan(N_POINTS_ORDER[-1] / 1.18, N_POINTS_ORDER[-1] * 1.05, color='#ffe4b8', alpha=0.3, zorder=0)
    ax.text(N_POINTS_ORDER[-1], 109, '8× decimation', ha='center', va='top', fontsize=8.5, color='#a05500', bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2))
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {OUT_PATH}')
if __name__ == '__main__':
    main()
