from __future__ import annotations
import argparse
import copy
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
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_main')
ARCHS = ['M3_dp3_baseline_20p3_20260530', 'M3_dp3_us_20p3_20260530', 'M3_A_vim_p1_20p3_20260530', 'M3_B_resnet18_p1_20p3_20260530', 'M3_abl_discPen_20p3_20260530']
PC_LEVELS = [1024, 512, 256, 128]
US_DROPOUT = [0.0, 0.25, 0.5, 0.75, 1.0]
US_GAUSS = [0.0, 0.05, 0.1, 0.2]
RNG_SEED = 12345
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))
from diffusion_policy_3d.common.sampler import SequenceSampler
from eval_task_aligned_metrics_23demo_20260521 import load_policy, quat_geodesic_deg, probe_axis_from_quat_wxyz, PROBE_LATERAL_AXIS, PROBE_ELEVATIONAL_AXIS, PROBE_DEPTH_AXIS, EPS_XYZ_M, EPS_ROT_DEG, EPS_LAT_M, EPS_ELEV_M, EPS_DEPTH_M, EPS_SKIN_M, DT_S

def apply_corruption(obs_dict, ctype, severity, gen):
    out = {k: v.clone() for k, v in obs_dict.items()}
    if ctype == 'pc_subsample':
        N_keep = int(severity)
        if N_keep >= 1024:
            return out
        pc = out['point_cloud']
        idx = torch.randperm(1024, generator=gen, device=pc.device)[:N_keep]
        idx_full = idx[torch.arange(1024, device=pc.device) % N_keep]
        out['point_cloud'] = pc[:, :, idx_full, :]
    elif ctype == 'us_dropout':
        if 'us_img' not in out or severity <= 0:
            return out
        us = out['us_img']
        B, T = us.shape[:2]
        prob = (1 - severity) * torch.ones((B, T), device=us.device)
        keep = torch.bernoulli(prob, generator=gen)
        shape_extra = (1,) * (us.dim() - 2)
        mask = keep.view(B, T, *shape_extra).to(us.dtype)
        out['us_img'] = us * mask
    elif ctype == 'us_gauss':
        if 'us_img' not in out or severity <= 0:
            return out
        us = out['us_img'].float()
        scale = 255.0 if us.max() > 1.5 else 1.0
        n = us / scale
        noise = torch.randn(n.shape, device=n.device, generator=gen) * severity
        n = (n + noise).clamp(0.0, 1.0)
        out['us_img'] = (n * scale).to(out['us_img'].dtype)
    else:
        raise ValueError(f'unknown corruption {ctype}')
    return out

def compute_metrics_batch(pred_action, gt_action):
    xyz_p, xyz_g = (pred_action[..., :3], gt_action[..., :3])
    q_p, q_g = (pred_action[..., 3:7], gt_action[..., 3:7])
    xyz_err = (xyz_p - xyz_g).norm(dim=-1)
    rot_err = quat_geodesic_deg(q_p, q_g)
    inside = (xyz_err < EPS_XYZ_M) & (rot_err < EPS_ROT_DEG)
    err_vec = xyz_p - xyz_g
    ax_lat = probe_axis_from_quat_wxyz(q_g, PROBE_LATERAL_AXIS)
    ax_elev = probe_axis_from_quat_wxyz(q_g, PROBE_ELEVATIONAL_AXIS)
    ax_dep = probe_axis_from_quat_wxyz(q_g, PROBE_DEPTH_AXIS)
    err_lat = (err_vec * ax_lat).sum(dim=-1).abs()
    err_elev = (err_vec * ax_elev).sum(dim=-1).abs()
    err_dep = (err_vec * ax_dep).sum(dim=-1).abs()
    inside_a = (err_lat < EPS_LAT_M) & (err_elev < EPS_ELEV_M) & (err_dep < EPS_DEPTH_M) & (rot_err < EPS_ROT_DEG)
    return {'n_in_tube': int(inside.sum()), 'n_in_aniso': int(inside_a.sum()), 'n_total': int(inside.numel()), 'err_lat_sum_m': float(err_lat.sum()), 'err_count': int(err_lat.numel()), 'rot_err_sum_deg': float(rot_err.sum()), 'rot_err_count': int(rot_err.numel())}

def evaluate_with_corruption(cfg, dataset, policy, device, ctype, severity, seed):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    n_obs = cfg.n_obs_steps
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(cfg.dataloader.batch_size, len(dataset)), shuffle=False, num_workers=0)
    gen = torch.Generator(device=device).manual_seed(seed)
    agg = {'n_in_tube': 0, 'n_in_aniso': 0, 'n_total': 0, 'err_lat_sum_m': 0.0, 'err_count': 0, 'rot_err_sum_deg': 0.0, 'rot_err_count': 0}
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            obs_dict = apply_corruption(obs_dict, ctype, severity, gen)
            pred = policy.predict_action(obs_dict)
            pa, ga = (pred['action_pred'], batch['action'])
            m = compute_metrics_batch(pa, ga)
            for k in agg:
                agg[k] += m[k]
    return {'PTFR': agg['n_in_tube'] / max(agg['n_total'], 1), 'TSR_aniso': agg['n_in_aniso'] / max(agg['n_total'], 1), 'err_lat_mean_mm': 1000 * agg['err_lat_sum_m'] / max(agg['err_count'], 1), 'rot_err_mean_deg': agg['rot_err_sum_deg'] / max(agg['rot_err_count'], 1)}

def episode_subsets(dataset):
    subsets = []
    for ep in range(dataset.replay_buffer.n_episodes):
        d = copy.copy(dataset)
        mask = np.zeros(dataset.replay_buffer.n_episodes, dtype=bool)
        mask[ep] = True
        d.sampler = SequenceSampler(replay_buffer=dataset.replay_buffer, sequence_length=dataset.horizon, pad_before=dataset.pad_before, pad_after=dataset.pad_after, episode_mask=mask)
        d.train_mask = mask
        d.is_training = False
        subsets.append(d)
    return subsets

def evaluate_episode_equal(cfg, dataset, policy, device, ctype, severity, seed):
    per_episode = []
    for ep, ds in enumerate(episode_subsets(dataset)):
        torch.manual_seed(seed + ep)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + ep)
        per_episode.append(evaluate_with_corruption(cfg, ds, policy, device, ctype, severity, seed + ep))
    return {k: float(np.mean([m[k] for m in per_episode])) for k in per_episode[0]}

def run_pc_sweep(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for arch in ARCHS:
        run_dir = RUNS_DIR / arch
        print(f'\n=== [pc] {arch} ===')
        cfg, dataset, policy, ckpt = load_policy(run_dir, args.device)
        print(f'  loaded {ckpt.name}, ds size {len(dataset)}')
        for n in PC_LEVELS:
            t0 = time.time()
            m = evaluate_episode_equal(cfg, dataset, policy, args.device, 'pc_subsample', n, RNG_SEED)
            dt = time.time() - t0
            print(f"  N={n:4d}: PTFR={m['PTFR'] * 100:5.2f}%  TSR_a={m['TSR_aniso'] * 100:5.2f}%  err_lat={m['err_lat_mean_mm']:.2f}mm  rot_err={m['rot_err_mean_deg']:.2f}°  dt={dt:.1f}s")
            rows.append({'arch': arch, 'n_points': n, 'eval_seconds': round(dt, 1), **m})
        del policy
        torch.cuda.empty_cache()
    out = OUT_DIR / 'exp1_pc_sparsity.csv'
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'[wrote] {out}')

def run_us_sweep(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for arch in ARCHS:
        is_baseline = 'dp3_baseline' in arch
        run_dir = RUNS_DIR / arch
        print(f'\n=== [us] {arch} ===')
        cfg, dataset, policy, ckpt = load_policy(run_dir, args.device)
        print(f'  loaded {ckpt.name}, ds size {len(dataset)}')
        sweeps = [('us_dropout', US_DROPOUT), ('us_gauss', US_GAUSS)]
        for ctype, sevs in sweeps:
            for s in sevs:
                if is_baseline and s > 0:
                    continue
                t0 = time.time()
                m = evaluate_episode_equal(cfg, dataset, policy, args.device, ctype, s, RNG_SEED)
                dt = time.time() - t0
                print(f"  {ctype}={s}: PTFR={m['PTFR'] * 100:5.2f}%  TSR_a={m['TSR_aniso'] * 100:5.2f}%  err_lat={m['err_lat_mean_mm']:.2f}mm  rot_err={m['rot_err_mean_deg']:.2f}°  dt={dt:.1f}s")
                rows.append({'arch': arch, 'ctype': ctype, 'severity': s, 'eval_seconds': round(dt, 1), **m})
        del policy
        torch.cuda.empty_cache()
    out = OUT_DIR / 'exp2_perturbation.csv'
    if args.arch and out.exists():
        with out.open(newline='') as f:
            previous = [r for r in csv.DictReader(f) if r['arch'] != args.arch]
        rows = previous + rows
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'[wrote] {out}')
import eval_task_aligned_metrics_23demo_20260521 as _eta
_eta.VAL_ZARR = VAL_ZARR

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--mode', choices=['pc', 'us', 'both'], default='both')
    p.add_argument('--arch', default=None, help='Evaluate one run and merge it into an existing CSV.')
    args = p.parse_args()
    if args.arch:
        ARCHS[:] = [args.arch]
    if args.mode in ('pc', 'both'):
        run_pc_sweep(args)
    if args.mode in ('us', 'both'):
        run_us_sweep(args)
    print('\n[done]')
if __name__ == '__main__':
    main()
