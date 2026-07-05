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
from sklearn.manifold import TSNE
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_v0_data')
ARCHS = ['dp3_baseline', 'dp3_us', 'ablation_concat', 'ablation_no_ode', 'ccol_full']
DATE_TAG = '_20260503'
PHASE_BOUNDARIES = [(0, 80, 'locate'), (80, 170, 'slide'), (170, 999, 'rotate')]
PHASE_COLOR = {'locate': '#e8a200', 'slide': '#3a6abf', 'rotate': '#3aa040'}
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
    return (cfg, dataset, policy)

def extract_latents(cfg, dataset, policy, device: str) -> np.ndarray:
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    captured: list[torch.Tensor] = []

    def hook(_mod, _inp, out):
        if isinstance(out, tuple):
            out = out[0]
        captured.append(out.detach().cpu())
    handle = policy.obs_encoder.register_forward_hook(hook)
    try:
        loader = torch.utils.data.DataLoader(dataset, batch_size=min(cfg.dataloader.batch_size, len(dataset)), shuffle=False, num_workers=0)
        n_obs = cfg.n_obs_steps
        with torch.no_grad():
            for batch in loader:
                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
                _ = policy.predict_action(obs_dict)
    finally:
        handle.remove()
    feats = torch.cat(captured, dim=0).numpy()
    if feats.ndim > 2:
        feats = feats.reshape(feats.shape[0], -1)
    return feats

def tsne_2d(x: np.ndarray, seed: int=0) -> np.ndarray:
    n = x.shape[0]
    perp = max(5, min(30, n // 4))
    return TSNE(n_components=2, perplexity=perp, random_state=seed, init='pca', learning_rate='auto', n_iter=1000).fit_transform(x)

def phase_for_window(i: int, phases) -> str:
    for s, e, name in phases:
        if s <= i < e:
            return name
    return phases[-1][2]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arch_feats: dict[str, np.ndarray] = {}
    arch_dims: dict[str, int] = {}
    n_windows = None
    for arch in ARCHS:
        run_dir = RUNS_DIR / f'{arch}{DATE_TAG}'
        if not run_dir.exists():
            print(f'[skip] {run_dir} not found')
            continue
        print(f'=== {arch} ===')
        try:
            t0 = time.time()
            cfg, ds, policy = load_policy(run_dir, args.device)
            feats = extract_latents(cfg, ds, policy, args.device)
            print(f'  latents shape: {feats.shape}  dt={time.time() - t0:.1f}s')
            arch_feats[arch] = feats
            arch_dims[arch] = feats.shape[1]
            if n_windows is None:
                n_windows = feats.shape[0]
            del policy
            torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f'[error] {arch}: {e}')
    if not arch_feats:
        print('ERROR: no arch latents collected')
        return
    print('\nRunning t-SNE per arch...')
    arch_2d: dict[str, np.ndarray] = {}
    for arch, feats in arch_feats.items():
        t0 = time.time()
        arch_2d[arch] = tsne_2d(feats, seed=args.seed)
        print(f'  {arch}: t-SNE dt={time.time() - t0:.1f}s')
    n_w = next(iter(arch_2d.values())).shape[0]
    phases_per_window = [phase_for_window(i, PHASE_BOUNDARIES) for i in range(n_w)]
    colors_per_window = [PHASE_COLOR[p] for p in phases_per_window]
    n_panels = len(arch_2d)
    cols = min(5, n_panels)
    rows = int(np.ceil(n_panels / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.4 * rows + 0.5), squeeze=False)
    panel_order = [a for a in ARCHS if a in arch_2d]
    for k, arch in enumerate(panel_order):
        r, c = divmod(k, cols)
        ax = axes[r][c]
        emb = arch_2d[arch]
        ax.scatter(emb[:, 0], emb[:, 1], c=colors_per_window, s=14, alpha=0.8, edgecolors='none')
        ax.set_title(f'{arch}\n(D={arch_dims[arch]})', fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_alpha(0.3)
    for k in range(n_panels, rows * cols):
        r, c = divmod(k, cols)
        axes[r][c].set_visible(False)
    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=PHASE_COLOR[p], markersize=9, label=p) for p in ['locate', 'slide', 'rotate']]
    fig.legend(handles=handles, loc='upper center', ncol=3, fontsize=10, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle('Fused-latent t-SNE per architecture (v0 val ep, 243 windows)', fontsize=12, y=1.06)
    plt.tight_layout()
    out = OUT_DIR / '33_latent_tsne_5arch.png'
    plt.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')
if __name__ == '__main__':
    main()
