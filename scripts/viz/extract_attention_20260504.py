from __future__ import annotations
import argparse
import csv
import os
import sys
import time
from pathlib import Path
import dill
import hydra
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_v0_data')
DEFAULT_RUN = 'ccol_full_20260503'
BASE_LABELS = ['pc', 'state']
GUIDE_LABELS = ['lang', 'us']
PHASE_BOUNDARIES = [(0, 80, 'locate'), (80, 170, 'slide'), (170, 250, 'rotate')]
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))

def load_policy(run_dir: Path, device: str):
    from train import TrainDP3Workspace
    ckpts = list((run_dir / 'checkpoints').glob('epoch=*.ckpt'))
    ckpt_path = max(ckpts, key=lambda p: p.stat().st_mtime) if ckpts else run_dir / 'checkpoints' / 'latest.ckpt'
    payload = torch.load(ckpt_path, map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    cfg.training.device = device
    cfg.dataloader.num_workers = 0
    cfg.task.dataset.zarr_path = VAL_ZARR
    cfg.task.dataset.val_ratio = 0.0
    workspace = TrainDP3Workspace(cfg, output_dir=str(run_dir))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    normalizer = dataset.get_normalizer()
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.set_normalizer(normalizer)
    policy.eval()
    policy.to(device)
    return (cfg, dataset, policy, ckpt_path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--run', default=DEFAULT_RUN, help='run dir name under training_runs/')
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RUNS_DIR / args.run
    cfg, dataset, policy, ckpt = load_policy(run_dir, args.device)
    print(f'loaded {ckpt}')
    cross_attn = policy.obs_encoder.cross_attn
    if not (hasattr(cross_attn, 'cross_attn_b2g') and hasattr(cross_attn, 'cross_attn_g2b')):
        raise RuntimeError('policy is not a bidirectional CCoL — no cross_attn_b2g/g2b')
    cap = {'b2g': [], 'g2b': []}

    def make_hook(name):

        def hook(module, inputs, output):
            cap[name].append(output[1].detach().cpu())
        return hook
    h1 = cross_attn.cross_attn_b2g.register_forward_hook(make_hook('b2g'))
    h2 = cross_attn.cross_attn_g2b.register_forward_hook(make_hook('g2b'))
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    n_obs = cfg.n_obs_steps
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(args.device, non_blocking=True))
            obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            _ = policy.predict_action(obs_dict)
    h1.remove()
    h2.remove()
    dt = time.time() - t0
    print(f"hooked {len(cap['b2g'])} b2g + {len(cap['g2b'])} g2b captures in {dt:.1f}s")
    n_inf_steps_b2g = len(cap['b2g']) // len(loader)
    n_inf_steps_g2b = len(cap['g2b']) // len(loader)
    print(f'  inferred {n_inf_steps_b2g} b2g + {n_inf_steps_g2b} g2b captures per window')

    def reshape_dir(captures, n_steps):
        T = len(captures) // n_steps
        per_cap = np.stack([c.numpy().mean(axis=0) for c in captures], axis=0)
        first_shape = per_cap.shape[1:]
        arr = per_cap.reshape(T, n_steps, *first_shape)
        return arr.mean(axis=1)
    b2g = reshape_dir(cap['b2g'], n_inf_steps_b2g)
    g2b = reshape_dir(cap['g2b'], n_inf_steps_g2b)
    T = b2g.shape[0]
    print(f'  per-window attention shape: b2g={b2g.shape}, g2b={g2b.shape}')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, mat, dir_name, q_lab, k_lab in [(axes[0], b2g.mean(0), 'base ← guide  (CA1, base attends to guide)', BASE_LABELS, GUIDE_LABELS), (axes[1], g2b.mean(0), 'guide ← base  (CA2, guide attends to base)', GUIDE_LABELS, BASE_LABELS)]:
        im = ax.imshow(mat, vmin=0, vmax=1, cmap='viridis', aspect='auto')
        ax.set_xticks(range(len(k_lab)))
        ax.set_xticklabels(k_lab)
        ax.set_yticks(range(len(q_lab)))
        ax.set_yticklabels(q_lab)
        ax.set_xlabel('source token (K, V)')
        ax.set_ylabel('query token (Q)')
        ax.set_title(dir_name, fontsize=10)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f'{mat[i, j]:.2f}', ha='center', va='center', color='white' if mat[i, j] < 0.5 else 'black', fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f'CCoL bidirectional CA — mean attention over val episode\n(ccol_full v0 ckpt, {T} windows)', fontsize=11)
    plt.tight_layout()
    out1 = OUT_DIR / '21_attention_heatmaps.png'
    plt.savefig(out1, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out1}')
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    PHASE_COLORS = {'locate': '#fff3d4', 'slide': '#d4e8ff', 'rotate': '#d8f0d4'}
    ax = axes[0]
    for s, e, name in PHASE_BOUNDARIES:
        ax.axvspan(s, e, color=PHASE_COLORS.get(name, '#eee'), alpha=0.45, zorder=0)
    for i, q in enumerate(BASE_LABELS):
        for j, k in enumerate(GUIDE_LABELS):
            highlight = q == 'state' and k == 'us'
            ax.plot(b2g[:, i, j], lw=2.4 if highlight else 1.0, color='#d62728' if highlight else None, alpha=1.0 if highlight else 0.6, label=f'{q} ← {k} (key)' if highlight else f'{q} ← {k}', zorder=3 if highlight else 2)
    ax.set_ylabel('CA1 weight (base ← guide)', fontsize=10)
    ax.legend(loc='upper right', fontsize=9, ncol=4, framealpha=0.92)
    ax.grid(alpha=0.25, zorder=1)
    for s, _, _ in PHASE_BOUNDARIES[1:]:
        ax.axvline(s, color='#666', linestyle=':', linewidth=0.8, zorder=2)
    for s, e, name in PHASE_BOUNDARIES:
        ax.text((s + e) / 2, 1.02, name, ha='center', va='bottom', transform=ax.get_xaxis_transform(), fontsize=10, color='#444', fontweight='bold')
    locate_val = b2g[PHASE_BOUNDARIES[0][0]:PHASE_BOUNDARIES[0][1], 1, 1].mean()
    rotate_val = b2g[PHASE_BOUNDARIES[2][0]:PHASE_BOUNDARIES[2][1], 1, 1].mean()
    delta_pct = 100 * (rotate_val - locate_val) / max(locate_val, 1e-06)
    ax.annotate(f'state←us climbs {locate_val:.2f}→{rotate_val:.2f}  (+{delta_pct:.0f}%)', xy=(PHASE_BOUNDARIES[2][0] + 30, rotate_val), xytext=(PHASE_BOUNDARIES[1][0] + 5, rotate_val + 0.04), arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.0), fontsize=9.5, color='#a82020', bbox=dict(facecolor='white', edgecolor='#d62728', alpha=0.92, pad=3))
    ax = axes[1]
    for s, e, name in PHASE_BOUNDARIES:
        ax.axvspan(s, e, color=PHASE_COLORS.get(name, '#eee'), alpha=0.45, zorder=0)
    for i, q in enumerate(GUIDE_LABELS):
        for j, k in enumerate(BASE_LABELS):
            ax.plot(g2b[:, i, j], lw=1.1, alpha=0.7, label=f'{q} ← {k}', zorder=3)
    ax.set_ylabel('CA2 weight (guide ← base)', fontsize=10)
    ax.set_xlabel('val window index (≈ 1 control step per window)', fontsize=10)
    ax.legend(loc='upper right', fontsize=9, ncol=4, framealpha=0.92)
    ax.grid(alpha=0.25, zorder=1)
    for s, _, _ in PHASE_BOUNDARIES[1:]:
        ax.axvline(s, color='#666', linestyle=':', linewidth=0.8, zorder=2)
    fig.suptitle(f'CCoL CA attention timecourse — v0 val episode  (ccol_full ckpt; phases shaded)', fontsize=12, y=0.995)
    plt.tight_layout()
    out2 = OUT_DIR / '21_attention_timecourse.png'
    plt.savefig(out2, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out2}')
    md_path = OUT_DIR / '21_attention_summary.md'
    with open(md_path, 'w') as f:
        f.write('# CCoL bidirectional CA — attention summary on val episode\n\n')
        f.write(f'Source ckpt: {ckpt}\n')
        f.write(f'Val zarr: {VAL_ZARR} ({T} windows)\n\n')
        f.write('## Mean attention (over all val windows)\n\n')
        f.write('### CA1: base ← guide\n\n')
        f.write('| Query \\ Key | ' + ' | '.join(GUIDE_LABELS) + ' |\n')
        f.write('|---|' + '|'.join(['---'] * len(GUIDE_LABELS)) + '|\n')
        m = b2g.mean(0)
        for i, q in enumerate(BASE_LABELS):
            f.write(f'| **{q}** | ' + ' | '.join((f'{m[i, j]:.3f}' for j in range(m.shape[1]))) + ' |\n')
        f.write('\n### CA2: guide ← base\n\n')
        f.write('| Query \\ Key | ' + ' | '.join(BASE_LABELS) + ' |\n')
        f.write('|---|' + '|'.join(['---'] * len(BASE_LABELS)) + '|\n')
        m = g2b.mean(0)
        for i, q in enumerate(GUIDE_LABELS):
            f.write(f'| **{q}** | ' + ' | '.join((f'{m[i, j]:.3f}' for j in range(m.shape[1]))) + ' |\n')
        f.write('\n## Per-phase mean attention\n\n')
        for s, e, name in PHASE_BOUNDARIES:
            sub_b = b2g[s:e].mean(0)
            sub_g = g2b[s:e].mean(0)
            f.write(f'\n### {name} (windows {s}..{e})\n\n')
            f.write('- CA1 b←g: ' + ' | '.join((f'{q}←{k}: {sub_b[i, j]:.3f}' for i, q in enumerate(BASE_LABELS) for j, k in enumerate(GUIDE_LABELS))) + '\n')
            f.write('- CA2 g←b: ' + ' | '.join((f'{q}←{k}: {sub_g[i, j]:.3f}' for i, q in enumerate(GUIDE_LABELS) for j, k in enumerate(BASE_LABELS))) + '\n')
    print(f'Wrote {md_path}')
if __name__ == '__main__':
    main()
