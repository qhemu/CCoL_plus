import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.rcParams.update({'font.size': 8, 'axes.labelsize': 9, 'axes.titlesize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 6.0, 'lines.linewidth': 1.4, 'lines.markersize': 4.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'figure.dpi': 300})
DATA_DIR = '/path/to/CCoL_plus/scripts/viz/figs_m0p5_data'
OUT_DIR = '/path/to/writing_tmm/figs'
ARCH_STYLE = {'dp3_baseline': dict(label='dp3_baseline', color='#444444', ls='-', marker='o'), 'dp3_us': dict(label='dp3_us', color='#888888', ls='-', marker='s'), 'ablation_concat': dict(label='ablation_concat', color='#bbbbbb', ls='--', marker='^'), 'ablation_no_ode': dict(label='ablation_no_ode', color='#666666', ls='--', marker='v'), 'ccol_full': dict(label='ccol_full', color='#222222', ls='-.', marker='D'), 'ccol_full_nousfusion': dict(label='P1: ccol_full_nousfusion (ViM)', color='#1f77b4', ls='-', marker='o'), 'ccol_full_3modal': dict(label='P4: ccol_full_3modal', color='#ff7f0e', ls='-', marker='s'), 'ccol_full_nousfusion_us8d': dict(label='P5: ccol_full_nousfusion_us8d', color='#2ca02c', ls='-', marker='^'), 'ccol_full_nousfusion_nolang': dict(label='ccol_full_nousfusion_nolang', color='#d62728', ls='-', marker='v'), 'ccol_full_nousfusion_resnet18': dict(label='P6: ccol_full_nousfusion_resnet18', color='#9467bd', ls='-', marker='*')}
ARCH_ORDER = list(ARCH_STYLE.keys())

def fig1_pc_sweep():
    df = pd.read_csv(f'{DATA_DIR}/19_perturbation_eval.csv')
    df_pc = df[df['ctype'] == 'pc_subsample'].copy()
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    for arch in ARCH_ORDER:
        sty = ARCH_STYLE[arch]
        sub = df_pc[df_pc['arch'] == arch].copy()
        sub = sub.sort_values('severity', ascending=False)
        x = sub['severity'].values.astype(float)
        y = sub['TSR'].values * 100.0
        ax.plot(x, y, color=sty['color'], ls=sty['ls'], marker=sty['marker'], label=sty['label'], alpha=0.95)
    ax.set_xscale('log', base=2)
    ax.set_xticks([128, 256, 512, 1024])
    ax.set_xticklabels(['128', '256', '512', '1024'])
    ax.invert_xaxis()
    ax.set_xlabel('Point cloud size (sparser $\\rightarrow$)')
    ax.set_ylabel('PTFR (%)')
    ax.set_title('M2 PC-density sweep (10 architectures)')
    ax.grid(True, ls=':', alpha=0.4)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, handlelength=1.8)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT_DIR}/m2_pc_sweep_10arch.{ext}', bbox_inches='tight', dpi=300 if ext == 'png' else None)
    plt.close(fig)
    print('[OK] m2_pc_sweep_10arch.{png,pdf}')

def fig2_tmr_threshold():
    npz = np.load(f'{DATA_DIR}/16_extended_v0_arrays.npz', allow_pickle=True)
    eps_mm = np.linspace(0.5, 10.0, 96)
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    for arch in ARCH_ORDER:
        sty = ARCH_STYLE[arch]
        md_mm = npz[f'{arch}__min_dist_to_gt_traj_step_m'] * 1000.0
        tmr = np.array([(md_mm < e).mean() for e in eps_mm]) * 100.0
        ax.plot(eps_mm, tmr, color=sty['color'], ls=sty['ls'], label=sty['label'], alpha=0.95, lw=1.3)
    label_y = {3.0: 8, 3.5: 4, 4.0: 0}
    for eps in (3.0, 3.5, 4.0):
        ax.axvline(eps, color='black', lw=0.6, alpha=0.5, ls=':')
        ax.text(eps + 0.05, label_y[eps], f'$\\varepsilon{{=}}{eps}$ mm', ha='left', va='bottom', fontsize=6.5, color='black', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    ax.axvspan(5.0, 10.0, color='gray', alpha=0.1)
    ax.text(7.5, 50, 'saturated:\nspread $\\leq 5$ pp\nat $\\varepsilon = 5$ mm', ha='center', va='center', color='dimgray', fontsize=6.5)
    ax.set_xlabel('Threshold $\\varepsilon$ (mm)')
    ax.set_ylabel('TMR$_\\varepsilon$ (%)')
    ax.set_title('M2 TMR threshold curve (10 architectures)')
    ax.set_xlim(0.5, 10.0)
    ax.set_ylim(0, 110)
    ax.grid(True, ls=':', alpha=0.4)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False, handlelength=1.8)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT_DIR}/m2_tmr_threshold_curve.{ext}', bbox_inches='tight', dpi=300 if ext == 'png' else None)
    plt.close(fig)
    print('[OK] m2_tmr_threshold_curve.{png,pdf}')

def fig3_pareto():
    df16 = pd.read_csv(f'{DATA_DIR}/16_extended_v0_summary.csv')
    npz = np.load(f'{DATA_DIR}/16_extended_v0_arrays.npz', allow_pickle=True)
    pts = {}
    for arch in ARCH_ORDER:
        ptfr = float(df16[df16['arch'] == arch]['PTFR_at_5mm_10deg'].iloc[0]) * 100.0
        md_mm = npz[f'{arch}__min_dist_to_gt_traj_step_m'] * 1000.0
        tmr3 = float((md_mm < 3.0).mean()) * 100.0
        pts[arch] = (ptfr, tmr3)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    p1 = pts['ccol_full_nousfusion']
    p6 = pts['ccol_full_nousfusion_resnet18']
    ax.plot([p1[0], p6[0]], [p1[1], p6[1]], color='black', ls='--', lw=0.8, alpha=0.45, zorder=1, label='Pareto edge (P1$\\leftrightarrow$P6)')
    label_offset = {'ccol_full_nousfusion': (0.18, -0.4), 'ccol_full_nousfusion_resnet18': (0.18, -0.4), 'ccol_full_3modal': (0.18, 0.4), 'ccol_full_nousfusion_us8d': (0.18, 0.4), 'ccol_full_nousfusion_nolang': (0.18, -0.4), 'dp3_baseline': (0.18, 0.4), 'dp3_us': (0.18, 0.4), 'ccol_full': (0.18, 0.4), 'ablation_concat': (0.18, 0.4), 'ablation_no_ode': (0.18, -0.4)}
    short_label = {'dp3_baseline': 'baseline', 'dp3_us': 'dp3_us', 'ablation_concat': 'concat', 'ablation_no_ode': 'no_ode', 'ccol_full': 'ccol_full', 'ccol_full_nousfusion': 'P1 (ViM)', 'ccol_full_3modal': 'P4', 'ccol_full_nousfusion_us8d': 'P5', 'ccol_full_nousfusion_nolang': 'nolang', 'ccol_full_nousfusion_resnet18': 'P6 (ResNet-18)'}
    for arch in ARCH_ORDER:
        sty = ARCH_STYLE[arch]
        x, y = pts[arch]
        is_h = arch in ('ccol_full_nousfusion', 'ccol_full_nousfusion_resnet18')
        ax.scatter(x, y, color=sty['color'], marker=sty['marker'], s=110 if is_h else 50, edgecolor='black' if is_h else 'none', linewidth=1.0 if is_h else 0, zorder=4 if is_h else 3, alpha=0.95)
        dx, dy = label_offset[arch]
        ax.annotate(short_label[arch], (x, y), xytext=(x + dx, y + dy), fontsize=6.5, ha='left', va='center', fontweight='bold' if is_h else 'normal')
    ax.set_xlabel('PTFR (%) -- time-aligned same-step pose accuracy $\\rightarrow$')
    ax.set_ylabel('TMR$_3$ (%) -- path-coverage closeness $\\uparrow$')
    ax.set_title('M2 Pareto trade-off: ViM (P1) vs ResNet-18 (P6)')
    ax.grid(True, ls=':', alpha=0.4)
    ax.legend(loc='lower right', fontsize=6.5, frameon=True, handlelength=1.6)
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT_DIR}/m2_pareto_pose_vs_path.{ext}', bbox_inches='tight', dpi=300 if ext == 'png' else None)
    plt.close(fig)
    print('[OK] m2_pareto_pose_vs_path.{png,pdf}')
if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    fig1_pc_sweep()
    fig2_tmr_threshold()
    fig3_pareto()
    print('\nAll 3 M2 figures generated under', OUT_DIR)
