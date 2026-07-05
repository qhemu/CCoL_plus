import argparse
import csv
import os
import sys
import time
from pathlib import Path
import dill
import torch
import zarr
import numpy as np
import hydra
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_v0_data')
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))

def find_runs():
    runs = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith('smoke_'):
            continue
        if not d.name.endswith('_20260503'):
            continue
        ckpt_dir = d / 'checkpoints'
        if not ckpt_dir.exists():
            continue
        tag = d.name.replace('_20260503', '')
        runs.append((tag, d))
    return runs

def load_workspace_and_eval(run_dir: Path, device: str):
    from train import TrainDP3Workspace
    ckpts = list((run_dir / 'checkpoints').glob('epoch=*.ckpt'))
    if ckpts:
        ckpt_path = max(ckpts, key=lambda p: p.stat().st_mtime)
    else:
        ckpt_path = run_dir / 'checkpoints' / 'latest.ckpt'
    if not ckpt_path.exists():
        return {'error': f'no ckpt in {run_dir}'}
    print(f'  loading {ckpt_path.name}')
    payload = torch.load(ckpt_path, map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    cfg.training.device = device
    cfg.dataloader.num_workers = 0
    workspace = TrainDP3Workspace(cfg, output_dir=str(run_dir))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    cfg.task.dataset.zarr_path = VAL_ZARR
    cfg.task.dataset.val_ratio = 0.0
    return _run_eval(workspace, cfg, device)

def _run_eval(workspace, cfg, device):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    n_eval = len(dataset)
    print(f'  val samples: {n_eval}')
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(cfg.dataloader.batch_size, n_eval), shuffle=False, num_workers=0, pin_memory=False)
    normalizer = dataset.get_normalizer()
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.set_normalizer(normalizer)
    policy.eval()
    policy.to(device)
    total_recon, total_mse, n_seen = (0.0, 0.0, 0)
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            loss, _ = policy.compute_loss(batch)
            n = batch['action'].shape[0]
            total_recon += float(loss) * n
            obs_dict = {k: v[:, :cfg.n_obs_steps] for k, v in batch['obs'].items()}
            pred = policy.predict_action(obs_dict)
            pred_action = pred['action_pred']
            gt_action = batch['action']
            mse = torch.nn.functional.mse_loss(pred_action, gt_action).item()
            total_mse += mse * n
            n_seen += n
    dt = time.time() - t0
    return {'n_samples': n_seen, 'recon_loss': total_recon / max(n_seen, 1), 'sample_mse': total_mse / max(n_seen, 1), 'eval_seconds': round(dt, 1)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0', help='cuda:0 or cpu')
    args = p.parse_args()
    runs = find_runs()
    print(f'Found {len(runs)} v0 runs\n')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, run_dir in runs:
        print(f'=== {tag} ({run_dir.name}) ===')
        try:
            metrics = load_workspace_and_eval(run_dir, args.device)
            print(f'  → {metrics}')
            rows.append({'run': tag, 'run_dir': run_dir.name, **metrics})
        except Exception as e:
            import traceback
            traceback.print_exc()
            rows.append({'run': tag, 'run_dir': run_dir.name, 'error': str(e)})
    csv_path = OUT_DIR / '13_eval_all_runs.csv'
    keys = ['run', 'run_dir', 'n_samples', 'recon_loss', 'sample_mse', 'eval_seconds', 'error']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print(f'\nWrote {csv_path}')
    md_path = OUT_DIR / '13_eval_all_runs.md'
    with open(md_path, 'w') as f:
        f.write('# v0 carotid_tmm runs — sample MSE on held-out val zarr\n\n')
        f.write(f'Eval set: `{VAL_ZARR}` (1 ep, 250 frames)\n')
        f.write(f'Device: `{args.device}`\n\n')
        f.write('| run | n | recon_loss | sample_mse | seconds | err |\n')
        f.write('|---|---|---|---|---|---|\n')
        for r in rows:
            recon = r.get('recon_loss', '—')
            mse = r.get('sample_mse', '—')
            recon_s = f'{recon:.5g}' if isinstance(recon, (float, int)) else recon
            mse_s = f'{mse:.5g}' if isinstance(mse, (float, int)) else mse
            f.write(f"| {r['run']} | {r.get('n_samples', '-')} | {recon_s} | {mse_s} | {r.get('eval_seconds', '-')} | {r.get('error', '')} |\n")
    print(f'Wrote {md_path}')
if __name__ == '__main__':
    main()
