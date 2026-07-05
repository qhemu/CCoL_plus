from __future__ import annotations
import csv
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
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_m0p5_data')
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))
DT_S = 0.007

def find_runs():
    runs = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith('smoke_'):
            continue
        if not d.name.endswith('_m0p5_20260510'):
            continue
        ckpt_dir = d / 'checkpoints'
        if not ckpt_dir.exists():
            continue
        epoch_ckpts = list(ckpt_dir.glob('epoch=*.ckpt'))
        if not epoch_ckpts:
            continue
        max_ep = max((int(p.name.split('epoch=')[1].split('-')[0]) for p in epoch_ckpts))
        if max_ep < 300:
            print(f'[skip] {d.name}: only epoch={max_ep} ckpt — still training')
            continue
        runs.append((d.name.replace('_m0p5_20260510', ''), d))
    return runs

def load_policy(run_dir: Path, device: str):
    from train import TrainDP3Workspace
    ckpts = list((run_dir / 'checkpoints').glob('epoch=*.ckpt'))
    ckpt_path = max(ckpts, key=lambda p: p.stat().st_mtime)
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

def quat_geodesic_deg(q_pred: torch.Tensor, q_gt: torch.Tensor) -> torch.Tensor:
    qp = q_pred / q_pred.norm(dim=-1, keepdim=True).clamp(min=1e-08)
    qg = q_gt / q_gt.norm(dim=-1, keepdim=True).clamp(min=1e-08)
    cos = (qp * qg).sum(dim=-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(cos))

def compute_jerk(xyz: torch.Tensor, dt: float) -> torch.Tensor:
    if xyz.shape[1] < 4:
        return torch.zeros(xyz.shape[0], device=xyz.device)
    j = xyz[:, 3:] - 3 * xyz[:, 2:-1] + 3 * xyz[:, 1:-2] - xyz[:, :-3]
    return j.norm(dim=-1).sum(dim=-1) / dt ** 3

def evaluate_extended(cfg, dataset, policy, device):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    n_obs = cfg.n_obs_steps
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(cfg.dataloader.batch_size, len(dataset)), shuffle=False, num_workers=0)
    gt_traj_list = []
    for batch in loader:
        gt_traj_list.append(batch['action'][..., :3].reshape(-1, 3).cpu())
    gt_traj = torch.cat(gt_traj_list, dim=0).to(device)
    per_window_jerk = []
    pose_err_step = []
    rot_err_step = []
    min_dist_step = []
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            pred = policy.predict_action(obs_dict)
            pred_action = pred['action_pred']
            gt_action = batch['action']
            xyz_p = pred_action[..., :3]
            xyz_g = gt_action[..., :3]
            q_p = pred_action[..., 3:7]
            q_g = gt_action[..., 3:7]
            per_window_jerk.append(compute_jerk(xyz_p, DT_S).cpu())
            err_xyz = (xyz_p - xyz_g).norm(dim=-1).flatten().cpu()
            pose_err_step.append(err_xyz)
            rot_err = quat_geodesic_deg(q_p, q_g).flatten().cpu()
            rot_err_step.append(rot_err)
            xyz_p_flat = xyz_p.reshape(-1, 3)
            d = torch.cdist(xyz_p_flat, gt_traj)
            min_d = d.min(dim=-1).values.cpu()
            min_dist_step.append(min_d)
    return {'jerk_per_window': torch.cat(per_window_jerk).numpy(), 'pose_err_step_m': torch.cat(pose_err_step).numpy(), 'rot_err_step_deg': torch.cat(rot_err_step).numpy(), 'min_dist_to_gt_traj_step_m': torch.cat(min_dist_step).numpy()}

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = find_runs()
    print(f'Found {len(runs)} runs')
    saved = {}
    summary_rows = []
    for tag, run_dir in runs:
        print(f'=== {tag} ===')
        t0 = time.time()
        cfg, dataset, policy = load_policy(run_dir, 'cuda:0')
        data = evaluate_extended(cfg, dataset, policy, 'cuda:0')
        dt = time.time() - t0
        for k, v in data.items():
            saved[f'{tag}__{k}'] = v
        summary_rows.append({'arch': tag, 'n_windows': len(data['jerk_per_window']), 'n_steps': len(data['pose_err_step_m']), 'mean_jerk': float(data['jerk_per_window'].mean()), 'mean_pose_err_mm': float(data['pose_err_step_m'].mean() * 1000), 'mean_min_dist_to_gt_traj_mm': float(data['min_dist_to_gt_traj_step_m'].mean() * 1000), 'TMR_at_5mm': float((data['min_dist_to_gt_traj_step_m'] < 0.005).mean()), 'TMR_at_10mm': float((data['min_dist_to_gt_traj_step_m'] < 0.01).mean()), 'TMR_at_15mm': float((data['min_dist_to_gt_traj_step_m'] < 0.015).mean()), 'PTFR_at_5mm_10deg': float(((data['pose_err_step_m'] < 0.005) & (data['rot_err_step_deg'] < 10.0)).mean()), 'eval_seconds': round(dt, 1)})
        print(f"  done in {dt:.1f}s; TMR@5mm={summary_rows[-1]['TMR_at_5mm']:.3f}, PTFR@5mm/10deg={summary_rows[-1]['PTFR_at_5mm_10deg']:.3f}")
        del policy
        torch.cuda.empty_cache()
    npz_path = OUT_DIR / '16_extended_v0_arrays.npz'
    np.savez(npz_path, **saved)
    print(f'Saved {npz_path}')
    csv_path = OUT_DIR / '16_extended_v0_summary.csv'
    keys = list(summary_rows[0].keys())
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)
    print(f'Saved {csv_path}')
if __name__ == '__main__':
    main()
