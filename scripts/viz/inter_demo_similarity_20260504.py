from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import zarr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from termcolor import cprint
DATA_ROOT = Path('/path/to/carotid_data')
SRC_TRAIN = DATA_ROOT / 'carotid_demo.zarr'
SRC_VAL = DATA_ROOT / 'carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_v0_data')
DEMO_ORDER = ['20260428_110244_ok_qxx', '20260428_164606_ok_qxx', '20260428_171945_ok_qxx', '20260428_195348_ok_qxx', '20260428_205502_ok_qxx', '20260428_102409_ok_qxx']

def load_episodes():
    eps = []
    for zpath in [SRC_TRAIN, SRC_VAL]:
        r = zarr.open(str(zpath), 'r')
        state = r['data/state'][:]
        action = r['data/action'][:, :7]
        ep_ends = r['meta/episode_ends'][:]
        starts = np.concatenate([[0], ep_ends[:-1]])
        for s, e in zip(starts, ep_ends):
            eps.append({'state': state[s:e], 'action': action[s:e]})
    assert len(eps) == 6, f'expected 6 demos, got {len(eps)}'
    return eps

def mean_per_frame_l2_xyz(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    idx = np.linspace(0, len(b) - 1, n).astype(int)
    return float(np.linalg.norm(a[:, :3] - b[idx, :3], axis=1).mean())

def hausdorff_xyz(a: np.ndarray, b: np.ndarray) -> float:
    A = a[:, :3]
    B = b[:, :3]
    da = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    return float(max(da.min(axis=1).max(), da.min(axis=0).max()))

def dtw_xyz(a: np.ndarray, b: np.ndarray) -> float:
    A = a[:, :3]
    B = b[:, :3]
    n, m = (len(A), len(B))
    cost = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / max(n, m))

def action_summary(a: np.ndarray) -> dict:
    xyz = a[:, :3]
    delta = np.diff(xyz, axis=0)
    speed = np.linalg.norm(delta, axis=1)
    accel = np.diff(speed)
    return {'len': len(a), 'path_length_m': float(speed.sum()), 'mean_speed_m_per_step': float(speed.mean()), 'max_speed_m_per_step': float(speed.max()), 'mean_abs_accel': float(np.abs(accel).mean())}

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eps = load_episodes()
    n = 6
    L2 = np.zeros((n, n))
    H = np.zeros((n, n))
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = (eps[i]['state'], eps[j]['state'])
            L2[i, j] = mean_per_frame_l2_xyz(a, b)
            H[i, j] = hausdorff_xyz(a, b)
            D[i, j] = dtw_xyz(a, b)
        cprint(f'row {i} done ({DEMO_ORDER[i]})', 'cyan')
    csv_path = OUT_DIR / '22_inter_demo_similarity.csv'
    with open(csv_path, 'w') as f:
        f.write('metric,from_demo,to_demo,value\n')
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                f.write(f'l2_mean_xyz,{DEMO_ORDER[i]},{DEMO_ORDER[j]},{L2[i, j]:.6f}\n')
                f.write(f'hausdorff_xyz,{DEMO_ORDER[i]},{DEMO_ORDER[j]},{H[i, j]:.6f}\n')
                f.write(f'dtw_xyz,{DEMO_ORDER[i]},{DEMO_ORDER[j]},{D[i, j]:.6f}\n')
    cprint(f'Wrote {csv_path}', 'green')
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    short_labels = [d[9:15] for d in DEMO_ORDER]
    for ax, mat, title in [(axes[0], L2, 'Mean per-frame L2 xyz (m)'), (axes[1], H, 'Hausdorff xyz (m)'), (axes[2], D, 'DTW xyz / max(n,m)')]:
        im = ax.imshow(mat, cmap='viridis_r', aspect='equal')
        ax.set_xticks(range(n))
        ax.set_xticklabels(short_labels, rotation=45)
        ax.set_yticks(range(n))
        ax.set_yticklabels(short_labels)
        ax.set_title(title)
        ax.add_patch(plt.Rectangle((-0.5, 4.5), n, 1, fill=False, edgecolor='red', lw=2))
        ax.add_patch(plt.Rectangle((4.5, -0.5), 1, n, fill=False, edgecolor='red', lw=2))
        for i in range(n):
            for j in range(n):
                if i == j:
                    ax.text(j, i, '—', ha='center', va='center', color='gray')
                else:
                    ax.text(j, i, f'{mat[i, j]:.3f}', ha='center', va='center', color='white' if mat[i, j] > mat[mat > 0].mean() else 'black', fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.045)
    fig.suptitle('Inter-demo trajectory distance (val ep = ep5 = 102409, marked red)', fontsize=11)
    plt.tight_layout()
    plot_path = OUT_DIR / '22_inter_demo_similarity.png'
    plt.savefig(plot_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    cprint(f'Wrote {plot_path}', 'green')
    md_path = OUT_DIR / '22_inter_demo_similarity.md'
    with open(md_path, 'w') as f:
        f.write('# Inter-demo trajectory similarity (v0 6-demo phantom corpus)\n\n')
        f.write('Purpose: quantitatively confirm or refute the "near-duplicate val" claim used\n')
        f.write('throughout the v0 caveats (Tables 5–8, §5.3).\n\n')
        f.write('Episodes (DEMO_ORDER):\n')
        for i, d in enumerate(DEMO_ORDER):
            tag = '  ← val zarr' if i == 5 else ''
            f.write(f'  - ep{i}: {d}{tag}\n')
        f.write('\n## Distances from val ep (ep5 = 102409) to each train ep\n\n')
        f.write('| train ep | l2_mean (m) | hausdorff (m) | dtw |\n')
        f.write('|---|---|---|---|\n')
        for j in range(5):
            f.write(f'| ep{j} ({DEMO_ORDER[j][9:15]}) | {L2[5, j]:.4f} | {H[5, j]:.4f} | {D[5, j]:.4f} |\n')
        closest_l2 = int(np.argmin(L2[5, :5]))
        closest_dtw = int(np.argmin(D[5, :5]))
        f.write(f'\nClosest train ep by **L2_mean**: ep{closest_l2} ({DEMO_ORDER[closest_l2]})\n')
        f.write(f'Closest train ep by **DTW**: ep{closest_dtw} ({DEMO_ORDER[closest_dtw]})\n')
        L2_to_train = np.sort(L2[5, :5])
        gap = L2_to_train[1] / max(L2_to_train[0], 1e-09)
        f.write(f'\nGap (2nd-closest / closest) on L2_mean = {gap:.2f}\n')
        if gap > 2.0:
            f.write('\n→ **Strong evidence of near-duplicate**: the val ep is at least 2× closer to one specific\n')
            f.write("train demo than to the next-closest. The 'near-duplicate val' caveat in §5.3 is supported.\n")
        elif gap > 1.5:
            f.write('\n→ **Moderate evidence of near-duplicate**: closest train demo is noticeably nearer than the rest.\n')
        else:
            f.write('\n→ **Weak evidence**: distances are roughly uniform; the val ep is not obviously a near-duplicate.\n')
            f.write("   The 'near-duplicate val' caveat may overstate the bias.\n")
        f.write('\n## Per-demo action statistics\n\n')
        f.write('| ep | len | path_length(m) | mean_speed | max_speed | mean_abs_accel |\n')
        f.write('|---|---|---|---|---|---|\n')
        for i, e in enumerate(eps):
            s = action_summary(e['state'])
            f.write(f"| ep{i} | {s['len']} | {s['path_length_m']:.3f} | {s['mean_speed_m_per_step']:.4f} | {s['max_speed_m_per_step']:.4f} | {s['mean_abs_accel']:.5f} |\n")
        f.write('\n## LaTeX one-liner (for §5.3 caveat strengthening)\n```\n')
        if gap > 2.0:
            f.write(f'The val episode lies $\\sim${L2[5, closest_l2] * 100:.1f}\\,cm (mean per-frame xyz) from its closest training demo and ')
            f.write(f'$\\sim${L2_to_train[1] * 100:.1f}\\,cm from the next-closest, ')
            f.write(f'a {gap:.1f}\\!$\\times$ gap that quantitatively supports the ')
            f.write("``near-duplicate validation'' caveat used throughout this section.\n")
        else:
            f.write(f"Pairwise trajectory distances among the 6 phantom demos are roughly uniform (L2 gap {gap:.1f}\\!$\\times$); the v0 validation ep is not strongly closer to any single training demo, so the bias attributed to ``near-duplicate validation'' is mild rather than severe.\n")
        f.write('```\n')
    cprint(f'Wrote {md_path}', 'green')
if __name__ == '__main__':
    main()
