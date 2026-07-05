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
P1_RUN_DIR = RUNS_DIR / 'ccol_full_nousfusion_m0p5_20260510'
HEAD_PATH = str(RUNS_DIR / 'us_guidance_head_20260511' / 'best_head.pt')
EPS_XYZ_M = 0.005
EPS_ROT_DEG = 10.0
EPS_SKIN_M = 0.005
DT_S = 0.007
PROBE_APERTURE_LATERAL_M = 0.046
PROBE_APERTURE_ELEVATIONAL_M = 0.008
EPS_DEPTH_M = 0.005
EPS_LAT_M = PROBE_APERTURE_LATERAL_M / 2
EPS_ELEV_M = PROBE_APERTURE_ELEVATIONAL_M / 2
STRENGTH_SWEEP = [0.0, 0.3, 0.5, 1.0]
LATERAL_SCALE = 0.023
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))

def quat_geodesic_deg(q_pred: torch.Tensor, q_gt: torch.Tensor) -> torch.Tensor:
    dot = (q_pred * q_gt).sum(dim=-1).abs().clamp(-1, 1)
    return 2.0 * torch.rad2deg(torch.acos(dot))

def load_policy(strength: float, device: str):
    from train import TrainDP3Workspace
    ckpts = list((P1_RUN_DIR / 'checkpoints').glob('epoch=*.ckpt'))
    ckpt_path = max(ckpts, key=lambda p: p.stat().st_mtime)
    from omegaconf import OmegaConf, open_dict
    payload = torch.load(ckpt_path, map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    cfg.training.device = device
    cfg.dataloader.num_workers = 0
    cfg.task.dataset.zarr_path = VAL_ZARR
    cfg.task.dataset.val_ratio = 0.0
    with open_dict(cfg.policy):
        cfg.policy.use_us_guidance = strength > 0
        cfg.policy.us_guidance_head_path = HEAD_PATH if strength > 0 else None
        cfg.policy.us_guidance_strength = float(strength)
        cfg.policy.us_guidance_lateral_axis = 1
        cfg.policy.us_guidance_lateral_scale = LATERAL_SCALE
    workspace = TrainDP3Workspace(cfg, output_dir=str(P1_RUN_DIR))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    normalizer = dataset.get_normalizer()
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.set_normalizer(normalizer)
    policy.eval()
    policy.to(device)
    return (cfg, dataset, policy)

def evaluate_one(cfg, dataset, policy, device):
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
    total_TSR = 0
    total_TSR_aniso = 0
    total_jerk = 0.0
    err_lat_sum = err_elev_sum = err_depth_sum = 0.0
    sd_cdr_sum = theta_perp_sum = 0.0
    n_windows = 0
    n_steps = 0
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            obs_dict = {k: v.to(device) for k, v in batch['obs'].items()}
            gt_action = batch['action'].to(device)
            result = policy.predict_action(obs_dict)
            pred_action = result['action_pred']
            B, T, _ = pred_action.shape
            for b in range(B):
                pred_xyz = pred_action[b, :, 0:3]
                gt_xyz = gt_action[b, :, 0:3]
                pred_quat = pred_action[b, :, 3:7]
                gt_quat = gt_action[b, :, 3:7]
                err = pred_xyz - gt_xyz
                err_lat_sum += err[:, 1].abs().mean().item()
                err_elev_sum += err[:, 0].abs().mean().item()
                err_depth_sum += err[:, 2].abs().mean().item()
                in_lat = err[:, 1].abs() < EPS_LAT_M
                in_elev = err[:, 0].abs() < EPS_ELEV_M
                in_depth = err[:, 2].abs() < EPS_DEPTH_M
                rot_err_deg = quat_geodesic_deg(pred_quat, gt_quat)
                in_rot = rot_err_deg < EPS_ROT_DEG
                in_aniso_tube = in_lat & in_elev & in_depth & in_rot
                total_TSR_aniso += in_aniso_tube.float().mean().item()
                in_xyz = err.norm(dim=-1) < EPS_XYZ_M
                in_iso_tube = in_xyz & in_rot
                total_TSR += in_iso_tube.float().mean().item()
                if T >= 4:
                    jerk = pred_xyz[3:] - 3 * pred_xyz[2:-1] + 3 * pred_xyz[1:-2] - pred_xyz[:-3]
                    total_jerk += jerk.norm(dim=-1).sum().item() / DT_S ** 3
                n_windows += 1
                n_steps += T
    n = max(n_windows, 1)
    return {'TSR': total_TSR / n, 'TSR_aniso': total_TSR_aniso / n, 'err_lat_mean_mm': err_lat_sum / n * 1000, 'err_elev_mean_mm': err_elev_sum / n * 1000, 'err_depth_mean_mm': err_depth_sum / n * 1000, 'Jerk_mean_per_window': total_jerk / n, 'n_windows': n_windows, 'n_steps': n_steps, 'eval_seconds': round(time.time() - t0, 1)}

def main():
    device = 'cuda:0'
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for strength in STRENGTH_SWEEP:
        print(f'\n=== Strength {strength} ===')
        try:
            cfg, dataset, policy = load_policy(strength, device)
        except Exception as e:
            print(f'  load failed: {e}')
            rows.append({'strength': strength, 'error': str(e)[:200]})
            continue
        try:
            metrics = evaluate_one(cfg, dataset, policy, device)
            print(f"  TSR={metrics['TSR']:.4f}  TSR_aniso={metrics['TSR_aniso']:.4f}  Jerk={metrics['Jerk_mean_per_window']:.0f}  err_lat={metrics['err_lat_mean_mm']:.2f}mm  ({metrics['eval_seconds']}s)")
            rows.append({'strength': strength, **metrics, 'error': ''})
        except Exception as e:
            print(f'  eval failed: {e}')
            import traceback
            traceback.print_exc()
            rows.append({'strength': strength, 'error': str(e)[:200]})
        del policy, dataset
        torch.cuda.empty_cache()
    out_csv = OUT_DIR / '22_p3_guided_metrics.csv'
    with open(out_csv, 'w', newline='') as f:
        if rows:
            keys = list(rows[0].keys())
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    print(f'\nSaved {out_csv}')
if __name__ == '__main__':
    main()
