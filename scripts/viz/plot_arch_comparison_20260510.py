from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
OUT_PNG = Path('/path/to/CCoL_plus/scripts/viz/figs_m0p5_data/comparison_m0_vs_m0p5/50_arch_comparison.png')
OUT_PDF = OUT_PNG.with_suffix('.pdf')
OUT_PAPER = Path('/path/to/writing_tmm/figs/arch_comparison.pdf')
COLORS = {'pc': '#2ca02c', 'us': '#d62728', 'lang': '#1f77b4', 'proprio': '#9467bd', 'wrench': '#7f7f7f', 'rgb': '#ff7f0e', 'rgbd': '#bcbd22'}
FUSION_COLORS = {'csa_rich': '#3a8e2e', 'concat': '#cccccc', 'single': '#f0f0f0', 'fused': '#dff0d8'}

def draw_module(ax, x, y, w, h, label, fc='#ffffff', ec='#000000', fontsize=8, fontweight='normal', ls='solid'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02', linewidth=1.0, edgecolor=ec, facecolor=fc, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=fontsize, fontweight=fontweight, wrap=True)

def draw_arrow(ax, x1, y1, x2, y2, color='#333333', lw=1.0, ls='-'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='->', mutation_scale=10, color=color, linewidth=lw, linestyle=ls))

def panel_ccol_conf(ax):
    ax.set_title('(a) CCoL conference (predecessor)', fontsize=10, fontweight='bold', color='#444')
    ax.text(0.5, 0.97, '3 modalities · patch-level CSA · proprio-only ODE · CVAE/ACT decoder · NO ultrasound', ha='center', va='top', fontsize=7, style='italic', transform=ax.transAxes, color='#666')
    draw_module(ax, 0.05, 0.76, 0.25, 0.09, 'Vision\n(point cloud)', fc=COLORS['pc'], fontsize=7)
    draw_module(ax, 0.37, 0.76, 0.25, 0.09, 'Language', fc=COLORS['lang'], fontsize=8)
    draw_module(ax, 0.69, 0.76, 0.25, 0.09, 'Proprio', fc=COLORS['proprio'], fontsize=8)
    draw_module(ax, 0.05, 0.59, 0.25, 0.09, 'encoder\n-> patch tokens', fontsize=6.5)
    draw_module(ax, 0.37, 0.59, 0.25, 0.09, 'RoBERTa\n-> word tokens', fontsize=6.5)
    draw_module(ax, 0.69, 0.59, 0.25, 0.09, 'CVAE\n-> multi-token', fontsize=6.5)
    for x in [0.175, 0.495, 0.815]:
        draw_arrow(ax, x, 0.76, x, 0.685)
    draw_module(ax, 0.1, 0.37, 0.8, 0.14, 'Patch-level Bidirectional CSA\n(language interpolated to vision resolution,\nattends over patches x words x proprio)', fc=FUSION_COLORS['csa_rich'], fontsize=7, fontweight='bold')
    for x in [0.175, 0.495, 0.815]:
        draw_arrow(ax, x, 0.59, x, 0.51, lw=1.4)
    draw_module(ax, 0.62, 0.22, 0.3, 0.08, 'NeuralODE\n(proprio branch only)', fontsize=6.5, ec='#9467bd', ls=(0, (3, 2)))
    draw_arrow(ax, 0.815, 0.37, 0.77, 0.3, color='#9467bd', ls='--')
    draw_module(ax, 0.1, 0.1, 0.42, 0.09, 'CVAE / action-chunk decoder', fontsize=7.5)
    draw_arrow(ax, 0.31, 0.37, 0.31, 0.19, lw=1.4)
    draw_arrow(ax, 0.31, 0.1, 0.31, 0.02, lw=1.4)
    ax.text(0.31, -0.02, 'action', ha='center', fontsize=8, fontweight='bold')

def panel_ultradp(ax):
    ax.set_title('(b) UltraDP (IROS 2025)', fontsize=10, fontweight='bold', color='#444')
    ax.text(0.5, 0.97, '4 modalities, concat fusion, US = test-time guidance', ha='center', va='top', fontsize=7, style='italic', transform=ax.transAxes, color='#666')
    draw_module(ax, 0.02, 0.76, 0.2, 0.09, 'US image', fc=COLORS['us'], fontsize=8)
    draw_module(ax, 0.27, 0.76, 0.2, 0.09, 'Wrist RGBD', fc=COLORS['rgbd'], fontsize=7.5)
    draw_module(ax, 0.52, 0.76, 0.2, 0.09, 'Probe pose', fc=COLORS['proprio'], fontsize=7.5)
    draw_module(ax, 0.77, 0.76, 0.2, 0.09, 'Wrench', fc=COLORS['wrench'], fontsize=8)
    draw_module(ax, 0.02, 0.59, 0.2, 0.09, 'ResNet\n(pre: x-pos)', fontsize=6.5)
    draw_module(ax, 0.27, 0.59, 0.2, 0.09, 'ResNet', fontsize=7)
    draw_module(ax, 0.52, 0.59, 0.2, 0.09, 'MLP', fontsize=7)
    draw_module(ax, 0.77, 0.59, 0.2, 0.09, 'MLP', fontsize=7)
    for x in [0.12, 0.37, 0.62, 0.87]:
        draw_arrow(ax, x, 0.76, x, 0.685)
    draw_module(ax, 0.1, 0.4, 0.8, 0.09, 'Simple Concat (no cross-attention)', fc=FUSION_COLORS['concat'], fontsize=8)
    for x in [0.37, 0.62, 0.87]:
        draw_arrow(ax, x, 0.59, x, 0.49)
    draw_module(ax, 0.18, 0.2, 0.44, 0.09, 'Diffusion Policy  eps_theta(o,a,k)', fontsize=7.5)
    draw_arrow(ax, 0.5, 0.4, 0.4, 0.29)
    draw_module(ax, 0.7, 0.2, 0.27, 0.09, 'US guidance\ngrad_a u (centering)', fontsize=6.5, ec='#d62728', ls=(0, (4, 2)))
    draw_arrow(ax, 0.12, 0.59, 0.12, 0.245, color='#d62728', ls='--')
    draw_arrow(ax, 0.12, 0.245, 0.7, 0.245, color='#d62728', ls='--')
    draw_arrow(ax, 0.4, 0.2, 0.4, 0.05, lw=1.4)
    ax.text(0.4, -0.02, 'action', ha='center', fontsize=8, fontweight='bold')

def panel_ultrabot(ax):
    ax.set_title('(c) UltraBot (Nat. Comm. 2025)', fontsize=10, fontweight='bold', color='#444')
    ax.text(0.5, 0.97, 'US-only, no multimodal fusion (247k samples)', ha='center', va='top', fontsize=7, style='italic', transform=ax.transAxes, color='#666')
    draw_module(ax, 0.3, 0.76, 0.4, 0.09, 'US image', fc=COLORS['us'], fontsize=9, fontweight='bold')
    draw_module(ax, 0.3, 0.59, 0.4, 0.09, 'ResNet-50 / DenseNet-121', fontsize=7.5)
    draw_arrow(ax, 0.5, 0.76, 0.5, 0.685)
    draw_module(ax, 0.2, 0.4, 0.6, 0.09, '(No fusion - single modality)', fc=FUSION_COLORS['single'], fontsize=7, ec='#cccccc', ls=':')
    draw_arrow(ax, 0.5, 0.59, 0.5, 0.49, ls='--', color='#999')
    draw_module(ax, 0.13, 0.2, 0.34, 0.09, 'Decision Model\n(12-class action)', fontsize=6.5)
    draw_module(ax, 0.53, 0.2, 0.34, 0.09, 'Stage Transition\n(binary)', fontsize=6.5)
    draw_arrow(ax, 0.4, 0.49, 0.3, 0.29)
    draw_arrow(ax, 0.6, 0.49, 0.7, 0.29)
    draw_arrow(ax, 0.5, 0.2, 0.5, 0.05, lw=1.4)
    ax.text(0.5, -0.02, 'discrete action class', ha='center', fontsize=8, fontweight='bold')

def panel_ccol_ours(ax):
    ax.set_title('(d) CCoL (ours, deployed): 4 modalities - modality-token CSA + ultrasound residual bypass + MCC + 3D Diffusion Policy', fontsize=10.5, fontweight='bold', color='#206020')
    mx, mw, mh = (0.015, 0.105, 0.115)
    ys = [0.78, 0.63, 0.48, 0.27]
    draw_module(ax, mx, ys[0], mw, mh, 'Point\nCloud', fc=COLORS['pc'], fontsize=7.5)
    draw_module(ax, mx, ys[1], mw, mh, 'Proprio', fc=COLORS['proprio'], fontsize=7.5)
    draw_module(ax, mx, ys[2], mw, mh, 'Language', fc=COLORS['lang'], fontsize=7.5)
    draw_module(ax, mx, ys[3], mw, mh, 'US image', fc=COLORS['us'], fontsize=7.5, ec='#d62728', ls=(0, (4, 2)))
    ex, ew = (0.16, 0.135)
    draw_module(ax, ex, ys[0], ew, mh, 'PointNet\nmax-pool\n-> 1 tok (d)', fontsize=6.3)
    draw_module(ax, ex, ys[1], ew, mh, 'MLP\n-> 1 tok (d)', fontsize=6.3)
    draw_module(ax, ex, ys[2], ew, mh, 'RoBERTa\n[CLS]\n-> 1 tok (d)', fontsize=6.3)
    draw_module(ax, ex, ys[3], ew, mh, 'ViM-Tiny\n(frozen)\n-> 1 tok (d)', fontsize=6.3, ec='#d62728', ls=(0, (4, 2)))
    for y in ys:
        draw_arrow(ax, mx + mw, y + mh / 2, ex, y + mh / 2)
    cx, cw = (0.335, 0.2)
    draw_module(ax, cx, 0.47, cw, 0.41, 'Modality-token\nBidirectional CSA\n\nbase = [PC, proprio]\n<->\nguide = [language]\n\n(3 aligned tokens)', fc=FUSION_COLORS['csa_rich'], fontsize=7.0, fontweight='bold')
    for y in ys[:3]:
        draw_arrow(ax, ex + ew, y + mh / 2, cx, y + mh / 2, lw=1.4)
    draw_arrow(ax, ex + ew, ys[3] + mh / 2, cx + cw, ys[3] + mh / 2, color='#d62728', ls='--', lw=1.4)
    ax.text((ex + ew + cx + cw) / 2, ys[3] + mh + 0.015, 'residual bypass (US out of CSA)', ha='center', va='bottom', fontsize=6.3, color='#d62728', style='italic')
    fx, fw = (0.575, 0.1)
    draw_module(ax, fx, 0.3, fw, 0.3, 'concat\n\n[ CSA 3d ]\n+\n[ US d ]\n\n= 4d', fc=FUSION_COLORS['fused'], fontsize=6.8, fontweight='bold')
    draw_arrow(ax, cx + cw, 0.62, fx, 0.55, lw=1.4)
    draw_arrow(ax, cx + cw, ys[3] + mh / 2, fx, 0.37, color='#d62728', ls='--', lw=1.4)
    ox, ow = (0.7, 0.115)
    draw_module(ax, ox, 0.36, ow, 0.18, 'MCC\nNeuralODE\non FUSED 4d\n(midpoint, 4 steps)', fontsize=6.6, fontweight='bold', fc=FUSION_COLORS['fused'])
    draw_arrow(ax, fx + fw, 0.45, ox, 0.45, lw=1.4)
    dx, dw = (0.835, 0.15)
    draw_module(ax, dx, 0.36, dw, 0.18, '3D Diffusion\nPolicy\n(DDIM 10-step,\nx0-pred, FiLM)', fontsize=6.6, fontweight='bold')
    draw_arrow(ax, ox + ow, 0.45, dx, 0.45, lw=1.4)
    draw_arrow(ax, dx + dw / 2, 0.36, dx + dw / 2, 0.2, lw=1.5)
    draw_module(ax, dx, 0.07, dw, 0.12, 'action chunk\n(8 x 7 pose)', fontsize=7.5, fontweight='bold')
    draw_arrow(ax, dx + dw / 2, 0.07, dx + dw / 2, -0.01, lw=1.5)
    ax.text(cx + cw / 2, 0.43, 'rich alignment on the\nmodality whose semantics\nmatch the physical base', ha='center', va='top', fontsize=6.0, color='#206020')
    ax.text((ex + ew + cx + cw) / 2, ys[3] - 0.03, 'US conditions the decoder directly,\nnever drives the alignment', ha='center', va='top', fontsize=6.0, color='#a02020')

def main():
    fig = plt.figure(figsize=(17, 9.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.15], hspace=0.3, wspace=0.3, top=0.93, bottom=0.06, left=0.03, right=0.985)
    for cols, fn in [((0, 2), panel_ccol_conf), ((2, 4), panel_ultradp), ((4, 6), panel_ultrabot)]:
        a = fig.add_subplot(gs[0, cols[0]:cols[1]])
        a.set_xlim(0, 1)
        a.set_ylim(-0.05, 1)
        a.axis('off')
        fn(a)
    ad = fig.add_subplot(gs[1, 0:6])
    ad.set_xlim(0, 1)
    ad.set_ylim(-0.05, 1)
    ad.axis('off')
    panel_ccol_ours(ad)
    legend_handles = [mpatches.Patch(color=FUSION_COLORS['csa_rich'], label='Bidirectional CSA (conf: patch-level / ours: modality-level)'), mpatches.Patch(color=FUSION_COLORS['fused'], label='Fused latent / MCC-smoothed condition (ours)'), mpatches.Patch(color=FUSION_COLORS['concat'], label='Simple concat (UltraDP)'), mpatches.Patch(color=FUSION_COLORS['single'], label='Single modality (UltraBot)'), mpatches.Patch(facecolor='#fff', edgecolor='#d62728', ls='--', label='Ultrasound side-channel (bypass / guidance)')]
    fig.legend(handles=legend_handles, loc='lower center', ncol=5, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.002))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    OUT_PAPER.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PNG, dpi=180, bbox_inches='tight')
    plt.savefig(OUT_PDF, bbox_inches='tight')
    plt.savefig(OUT_PAPER, bbox_inches='tight')
    print(f'Saved {OUT_PNG}\nSaved {OUT_PDF}\nSaved {OUT_PAPER}')
if __name__ == '__main__':
    main()
