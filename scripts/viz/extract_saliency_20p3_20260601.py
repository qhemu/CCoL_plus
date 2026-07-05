from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path
import dill
import hydra
import numpy as np
import torch
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_main')
DEFAULT_RUN = 'M3_A_vim_p1_20p3_20260530'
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

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--run', default=DEFAULT_RUN)
    p.add_argument('--max_windows', type=int, default=-1, help='cap window count for quick debugging; -1 = all')
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RUNS_DIR / args.run
    cfg, dataset, policy, ckpt = load_policy(run_dir, args.device)
    print(f'[load] {ckpt}')
    obs_encoder = policy.obs_encoder
    n_obs = cfg.n_obs_steps
    if obs_encoder.use_language and obs_encoder.lang_encoder._cached_cls is None:
        obs_encoder.lang_encoder.encode_text(obs_encoder.language_instruction, device=args.device)
        print(f'[lang] cached CLS for: {obs_encoder.language_instruction!r}')
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    T = len(loader)
    if args.max_windows > 0:
        T = min(T, args.max_windows)
    print(f'[run] {T} val windows, n_obs={n_obs}')
    sal_us = np.zeros((T, 224, 224), dtype=np.float32)
    sal_pc = np.zeros((T, 1024), dtype=np.float32)
    t0 = time.time()
    for w_idx, batch in enumerate(loader):
        if w_idx >= T:
            break
        batch = dict_apply(batch, lambda x: x.to(args.device, non_blocking=True))
        obs_dict_full = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
        obs_in = {}
        for k, v in obs_dict_full.items():
            if v.shape[1] >= n_obs:
                v_last = v[:, n_obs - 1]
            else:
                v_last = v[:, -1]
            if k in ('us_img', 'point_cloud'):
                v_last = v_last.detach().clone().requires_grad_(True)
            else:
                v_last = v_last.detach()
            obs_in[k] = v_last
        for p_ in obs_encoder.parameters():
            p_.requires_grad = False
        obs_encoder.eval()
        try:
            normalizer = policy.normalizer
            obs_for_encode = obs_in
            if hasattr(normalizer, 'normalize'):
                obs_for_encode = normalizer.normalize(obs_in) if False else obs_in
        except Exception:
            obs_for_encode = obs_in
        fused = obs_encoder(obs_for_encode)
        scalar = (fused ** 2).sum()
        scalar.backward()
        with torch.no_grad():
            g_us = obs_in['us_img'].grad.detach()
            sal_us[w_idx] = g_us.abs().mean(dim=1)[0].cpu().numpy()
            g_pc = obs_in['point_cloud'].grad.detach()
            sal_pc[w_idx] = g_pc.norm(dim=-1)[0].cpu().numpy()
        if obs_in['us_img'].grad is not None:
            obs_in['us_img'].grad = None
        if obs_in['point_cloud'].grad is not None:
            obs_in['point_cloud'].grad = None
        if (w_idx + 1) % 20 == 0:
            dt = time.time() - t0
            eta = dt * (T - w_idx - 1) / (w_idx + 1)
            print(f'  [{w_idx + 1:3d}/{T}] {dt:5.0f}s  eta {eta:.0f}s  us_max={sal_us[w_idx].max():.3e}  pc_max={sal_pc[w_idx].max():.3e}')
    np.save(OUT_DIR / '50_saliency_us.npy', sal_us)
    np.save(OUT_DIR / '50_saliency_pc.npy', sal_pc)
    meta = {'n_windows': T, 'ckpt': str(ckpt), 'phase_boundaries': PHASE_BOUNDARIES, 'scalar_target': '||F_t||^2 (CSA-fused, post-CSA pre-MCC)', 'us_aggregate': '|grad|.mean(channel)  → (224,224)', 'pc_aggregate': '||grad||_2 per point  → (1024,)', 'wall_clock_s': round(time.time() - t0, 1)}
    with (OUT_DIR / '50_saliency_meta.json').open('w') as f:
        json.dump(meta, f, indent=2, default=str)
    print(f'\n[done] {time.time() - t0:.0f}s')
    print(f"  saved {OUT_DIR / '50_saliency_us.npy'}")
    print(f"  saved {OUT_DIR / '50_saliency_pc.npy'}")
    print(f"  saved {OUT_DIR / '50_saliency_meta.json'}")
if __name__ == '__main__':
    main()
