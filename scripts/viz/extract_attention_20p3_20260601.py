from __future__ import annotations
import argparse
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
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_main')
DEFAULT_RUN = 'M3_A_vim_p1_20p3_20260530'
BASE_LABELS_ALL = ['pc', 'state']
GUIDE_LABELS_ALL = ['lang', 'us']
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

def episode_window_bounds(val_zarr, n_windows):
    import zarr
    ee = np.asarray(zarr.open(val_zarr, 'r')['meta/episode_ends'][:])
    lengths = np.diff(np.concatenate([[0], ee]))
    offset = (int(lengths.sum()) - n_windows) / len(lengths)
    assert abs(offset - round(offset)) < 1e-06, f'non-integer window offset {offset}'
    wpe = lengths - int(round(offset))
    bounds = np.concatenate([[0], np.cumsum(wpe)]).astype(int).tolist()
    assert bounds[-1] == n_windows, f'bounds end {bounds[-1]} != n_windows {n_windows}'
    return bounds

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
    print(f"hooked {len(cap['b2g'])} b2g + {len(cap['g2b'])} g2b captures in {time.time() - t0:.1f}s")
    n_inf_b2g = len(cap['b2g']) // len(loader)
    n_inf_g2b = len(cap['g2b']) // len(loader)

    def reshape_dir(captures, n_steps):
        T = len(captures) // n_steps
        per_cap = np.stack([c.numpy().mean(axis=0) for c in captures], axis=0)
        arr = per_cap.reshape(T, n_steps, *per_cap.shape[1:])
        return arr.mean(axis=1)
    b2g = reshape_dir(cap['b2g'], n_inf_b2g)
    g2b = reshape_dir(cap['g2b'], n_inf_g2b)
    T = b2g.shape[0]
    ep_bounds = episode_window_bounds(VAL_ZARR, T)
    n_base, n_guide = (b2g.shape[1], b2g.shape[2])
    base_labels = BASE_LABELS_ALL[:n_base]
    guide_labels = GUIDE_LABELS_ALL[:n_guide]
    us_in_fusion = 'us' in guide_labels
    print(f'per-window attention: b2g={b2g.shape}, g2b={g2b.shape}; episode bounds={ep_bounds}')
    print(f"  CSA tokens: base={base_labels}, guide={guide_labels}  (US {('IN' if us_in_fusion else 'BYPASSED around')} fusion)")
    last_guide = guide_labels[-1]
    fig, axes = plt.subplots(1, 2, figsize=(4.6 + 1.4 * n_guide, 4.2))
    for ax, mat, dir_name, q_lab, k_lab in [(axes[0], b2g.mean(0), 'base <- guide  (CA1, base attends to guide)', base_labels, guide_labels), (axes[1], g2b.mean(0), 'guide <- base  (CA2, guide attends to base)', guide_labels, base_labels)]:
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
    tag = 'guide=[lang]; US bypassed (B-option)' if not us_in_fusion else 'guide=[lang, us]'
    fig.suptitle(f'CCoL$^{{ViM}}$ bidirectional CSA — mean attention over 20/3 val\n(3 episodes, {T} windows; {tag})', fontsize=10.5)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(OUT_DIR / f'21_attention_heatmaps.{ext}', dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote 21_attention_heatmaps.{{png,pdf}}')
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)
    ep_shade = ['#f3f3f3', '#e8eef7']
    ax = axes[0]
    for e in range(len(ep_bounds) - 1):
        ax.axvspan(ep_bounds[e], ep_bounds[e + 1], color=ep_shade[e % 2], alpha=0.6, zorder=0)
    for i, q in enumerate(base_labels):
        for j, k in enumerate(guide_labels):
            hl = q == 'state' and j == n_guide - 1
            ax.plot(b2g[:, i, j], lw=2.4 if hl else 1.0, color='#d62728' if hl else None, alpha=1.0 if hl else 0.6, label=f'{q} <- {k} (key)' if hl else f'{q} <- {k}', zorder=3 if hl else 2)
    ax.set_ylabel('CA1 weight (base <- guide)', fontsize=10)
    ax.legend(loc='upper right', fontsize=9, ncol=max(2, n_base * n_guide), framealpha=0.92)
    ax.grid(alpha=0.25, zorder=1)
    for b in ep_bounds[1:-1]:
        ax.axvline(b, color='#c0392b', linestyle='--', linewidth=1.0, zorder=2)
    for e in range(len(ep_bounds) - 1):
        ax.text((ep_bounds[e] + ep_bounds[e + 1]) / 2, 1.02, f'val episode {e + 1}', ha='center', va='bottom', transform=ax.get_xaxis_transform(), fontsize=10, color='#444', fontweight='bold')
    ax = axes[1]
    for e in range(len(ep_bounds) - 1):
        ax.axvspan(ep_bounds[e], ep_bounds[e + 1], color=ep_shade[e % 2], alpha=0.6, zorder=0)
    for i, q in enumerate(guide_labels):
        for j, k in enumerate(base_labels):
            ax.plot(g2b[:, i, j], lw=1.4, alpha=0.8, label=f'{q} <- {k}', zorder=3)
    ax.set_ylabel('CA2 weight (guide <- base)', fontsize=10)
    ax.set_xlabel('val window index (1 control step per window; 3 held-out episodes)', fontsize=10)
    ax.legend(loc='upper right', fontsize=9, ncol=max(2, n_base * n_guide), framealpha=0.92)
    ax.grid(alpha=0.25, zorder=1)
    for b in ep_bounds[1:-1]:
        ax.axvline(b, color='#c0392b', linestyle='--', linewidth=1.0, zorder=2)
    fig.suptitle('CCoL$^{ViM}$ CSA attention time-course — 20/3 val (episode dividers dashed)', fontsize=12, y=0.995)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(OUT_DIR / f'21_attention_timecourse.{ext}', dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote 21_attention_timecourse.{{png,pdf}}')
    md = OUT_DIR / '21_attention_summary.md'
    with open(md, 'w') as f:
        f.write('# CCoL^ViM bidirectional CSA — attention summary on 20/3 val\n\n')
        f.write(f'Source ckpt: {ckpt}\nVal zarr: {VAL_ZARR} ({T} windows, {len(ep_bounds) - 1} episodes)\n')
        f.write(f"CSA tokens: base={base_labels}, guide={guide_labels}  (US {('in' if us_in_fusion else 'BYPASSED around')} fusion)\n\n")
        f.write('## Mean attention (all val windows)\n\n### CA1: base <- guide\n\n')
        f.write('| Query \\ Key | ' + ' | '.join(guide_labels) + ' |\n|---|' + '|'.join(['---'] * len(guide_labels)) + '|\n')
        m = b2g.mean(0)
        for i, q in enumerate(base_labels):
            f.write(f'| **{q}** | ' + ' | '.join((f'{m[i, j]:.3f}' for j in range(m.shape[1]))) + ' |\n')
        f.write('\n### CA2: guide <- base\n\n')
        f.write('| Query \\ Key | ' + ' | '.join(base_labels) + ' |\n|---|' + '|'.join(['---'] * len(base_labels)) + '|\n')
        m = g2b.mean(0)
        for i, q in enumerate(guide_labels):
            f.write(f'| **{q}** | ' + ' | '.join((f'{m[i, j]:.3f}' for j in range(m.shape[1]))) + ' |\n')
        f.write(f'\n## state<-{last_guide} (CA1) per held-out episode\n\n')
        for e in range(len(ep_bounds) - 1):
            seg = b2g[ep_bounds[e]:ep_bounds[e + 1], 1, n_guide - 1].mean()
            f.write(f'- val episode {e + 1} (windows {ep_bounds[e]}..{ep_bounds[e + 1]}): state<-{last_guide} = {seg:.3f}\n')
    print(f'Wrote {md}')
if __name__ == '__main__':
    main()
