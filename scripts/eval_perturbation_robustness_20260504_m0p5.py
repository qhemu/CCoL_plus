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
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_m0p5_data')
ARCHS = ['dp3_baseline', 'dp3_us', 'ablation_concat', 'ablation_no_ode', 'ccol_full', 'ccol_full_nousfusion', 'ccol_full_3modal', 'ccol_full_nousfusion_us8d', 'ccol_full_nousfusion_nolang', 'ccol_full_nousfusion_resnet18']
SEVERITIES = {'us_dropout': [0.0, 0.25, 0.5, 0.75, 1.0], 'us_gauss': [0.0, 0.05, 0.1, 0.2], 'proprio_jit': [0.0, 0.002, 0.005, 0.01], 'pc_subsample': [1024, 512, 256, 128]}
EPS_XYZ_M = 0.005
EPS_ROT_DEG = 10.0
EPS_SKIN_M = 0.005
DT_S = 0.007
RNG_SEED = 12345
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))
from eval_task_aligned_metrics_20260504 import quat_geodesic_deg, probe_z_from_quat_wxyz, surface_pca_normal, compute_jerk

def apply_corruption(obs_dict, ctype, severity, gen):
    out = {k: v.clone() for k, v in obs_dict.items()}
    if ctype == 'us_dropout':
        if 'us_img' not in out or severity <= 0:
            return out
        us = out['us_img']
        B, T = us.shape[:2]
        prob = (1 - severity) * torch.ones((B, T), device=us.device)
        keep = torch.bernoulli(prob, generator=gen)
        mask = keep.view(B, T, 1, 1, 1).to(us.dtype)
        out['us_img'] = us * mask
    elif ctype == 'us_gauss':
        if 'us_img' not in out or severity <= 0:
            return out
        us = out['us_img']
        noise = torch.randn(us.shape, device=us.device, generator=gen) * severity
        out['us_img'] = (us + noise).clamp(0.0, 1.0)
    elif ctype == 'proprio_jit':
        if severity <= 0:
            return out
        ap = out['agent_pos']
        noise = torch.zeros_like(ap)
        noise[..., :3] = torch.randn(ap[..., :3].shape, device=ap.device, generator=gen) * severity
        out['agent_pos'] = ap + noise
    elif ctype == 'pc_subsample':
        N_keep = int(severity)
        if N_keep >= 1024:
            return out
        pc = out['point_cloud']
        B, T, _, C = pc.shape
        idx = torch.randperm(1024, generator=gen, device=pc.device)[:N_keep]
        idx_full = idx[torch.arange(1024, device=pc.device) % N_keep]
        out['point_cloud'] = pc[:, :, idx_full, :]
    else:
        raise ValueError(f'unknown corruption type {ctype}')
    return out

def compute_metrics_one_batch(pred_action, gt_action, pc_obs):
    xyz_p, xyz_g = (pred_action[..., :3], gt_action[..., :3])
    q_p, q_g = (pred_action[..., 3:7], gt_action[..., 3:7])
    xyz_err = (xyz_p - xyz_g).norm(dim=-1)
    rot_err = quat_geodesic_deg(q_p, q_g)
    inside = (xyz_err < EPS_XYZ_M) & (rot_err < EPS_ROT_DEG)
    n_in = int(inside.sum())
    n_total = int(inside.numel())
    dist = torch.cdist(xyz_p, pc_obs).min(dim=-1).values
    n_skin = int((dist < EPS_SKIN_M).sum())
    jerk = float(compute_jerk(xyz_p, DT_S).sum())
    n_win = pred_action.shape[0]
    n_surface = surface_pca_normal(pc_obs).unsqueeze(1).expand(-1, q_p.shape[1], -1)
    pz = probe_z_from_quat_wxyz(q_p)
    cos = (pz * n_surface).sum(dim=-1).abs().clamp(max=1.0)
    theta = torch.rad2deg(torch.acos(cos))
    theta_sum = float(theta.sum())
    theta_count = int(theta.numel())
    return {'n_in_tube': n_in, 'n_total': n_total, 'n_in_skin': n_skin, 'jerk_sum': jerk, 'n_win': n_win, 'theta_sum_deg': theta_sum, 'theta_count': theta_count}

def evaluate_with_corruption(cfg, dataset, policy, device, ctype, severity, seed):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    n_obs = cfg.n_obs_steps
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(cfg.dataloader.batch_size, len(dataset)), shuffle=False, num_workers=0)
    gen = torch.Generator(device=device).manual_seed(seed)
    agg = {'n_in_tube': 0, 'n_total': 0, 'n_in_skin': 0, 'jerk_sum': 0.0, 'n_win': 0, 'theta_sum_deg': 0.0, 'theta_count': 0}
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            obs_dict = apply_corruption(obs_dict, ctype, severity, gen)
            pred = policy.predict_action(obs_dict)
            pa, ga = (pred['action_pred'], batch['action'])
            pc_obs = batch['obs']['point_cloud'][:, -1, :, :3]
            m = compute_metrics_one_batch(pa, ga, pc_obs)
            for k in agg:
                agg[k] += m[k]
    return {'TSR': agg['n_in_tube'] / max(agg['n_total'], 1), 'SD_CDR': agg['n_in_skin'] / max(agg['n_total'], 1), 'Jerk_mean': agg['jerk_sum'] / max(agg['n_win'], 1), 'theta_perp_deg': agg['theta_sum_deg'] / max(agg['theta_count'], 1), 'n_windows': agg['n_win']}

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
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for arch in ARCHS:
        run_dir = RUNS_DIR / f'{arch}_m0p5_20260510'
        if not run_dir.exists():
            print(f'[skip] {arch} — run dir missing')
            continue
        epoch_ckpts = list((run_dir / 'checkpoints').glob('epoch=*.ckpt'))
        max_ep = max((int(p.name.split('epoch=')[1].split('-')[0]) for p in epoch_ckpts), default=-1)
        if max_ep < 300:
            print(f'[skip] {arch} — only epoch={max_ep} ckpt, still training')
            continue
        print(f'\n=== Loading {arch} ===')
        try:
            cfg, dataset, policy, ckpt = load_policy(run_dir, args.device)
            print(f'  loaded {ckpt.name}, ds size {len(dataset)}')
        except Exception as e:
            print(f'  load failed: {e}')
            continue
        for ctype, sevs in SEVERITIES.items():
            for s in sevs:
                t0 = time.time()
                try:
                    metrics = evaluate_with_corruption(cfg, dataset, policy, args.device, ctype, s, RNG_SEED)
                    dt = time.time() - t0
                    print(f"  {arch}  {ctype}={s}: TSR={metrics['TSR'] * 100:.1f}% SD-CDR={metrics['SD_CDR'] * 100:.1f}% Jerk={metrics['Jerk_mean']:.0f} θ⊥={metrics['theta_perp_deg']:.1f}° dt={dt:.1f}s")
                    rows.append({'arch': arch, 'ctype': ctype, 'severity': s, 'eval_seconds': round(dt, 1), **metrics})
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    rows.append({'arch': arch, 'ctype': ctype, 'severity': s, 'error': str(e)})
        del policy
        torch.cuda.empty_cache()
    keys = ['arch', 'ctype', 'severity', 'n_windows', 'TSR', 'SD_CDR', 'Jerk_mean', 'theta_perp_deg', 'eval_seconds', 'error']
    csv_path = OUT_DIR / '19_perturbation_eval.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print(f'\nWrote {csv_path}')
    md_path = OUT_DIR / '19_perturbation_eval.md'
    with open(md_path, 'w') as f:
        f.write(f'# v0 robustness (Prong C) — modality-perturbation sweep\n\n')
        f.write(f'Eval set: {VAL_ZARR}  (1 ep, 250 frames, 243 horizon windows)\n\n')
        f.write('## Per-cell raw\n\n')
        f.write('| arch | ctype | sev | TSR | SD-CDR | Jerk | θ⊥ |\n')
        f.write('|---|---|---|---|---|---|---|\n')
        for r in rows:
            if 'error' in r:
                continue
            f.write(f"| {r['arch']} | {r['ctype']} | {r['severity']} | {r['TSR'] * 100:.1f} | {r['SD_CDR'] * 100:.1f} | {r['Jerk_mean']:.0f} | {r['theta_perp_deg']:.1f} |\n")
        f.write('\n## Robustness AUC (∫ metric over severity axis)\n\n')
        f.write('| arch | ctype | TSR_AUC | SD-CDR_AUC | Jerk_AUC | θ⊥_AUC |\n')
        f.write('|---|---|---|---|---|---|\n')
        for arch in ARCHS:
            for ctype in SEVERITIES.keys():
                cells = [r for r in rows if r['arch'] == arch and r['ctype'] == ctype and ('TSR' in r)]
                if not cells:
                    continue
                cells.sort(key=lambda r: r['severity'])
                tsr_auc = float(np.mean([r['TSR'] for r in cells]))
                sd_auc = float(np.mean([r['SD_CDR'] for r in cells]))
                jk_auc = float(np.mean([r['Jerk_mean'] for r in cells]))
                th_auc = float(np.mean([r['theta_perp_deg'] for r in cells]))
                f.write(f'| {arch} | {ctype} | {tsr_auc * 100:.1f} | {sd_auc * 100:.1f} | {jk_auc:.0f} | {th_auc:.1f} |\n')
    print(f'Wrote {md_path}')
    metrics_to_plot = [('TSR', 'TSR (%)', lambda r: r['TSR'] * 100, 'max'), ('SD_CDR', 'SD-CDR (%)', lambda r: r['SD_CDR'] * 100, 'max'), ('Jerk_mean', 'Jerk', lambda r: r['Jerk_mean'], 'min'), ('theta_perp_deg', 'θ⊥ (°)', lambda r: r['theta_perp_deg'], 'min')]
    ctypes = list(SEVERITIES.keys())
    fig, axes = plt.subplots(len(ctypes), len(metrics_to_plot), figsize=(16, 12), squeeze=False)
    colors = {'dp3_baseline': 'tab:gray', 'dp3_us': 'tab:blue', 'ablation_concat': 'tab:orange', 'ablation_no_ode': 'tab:green', 'ccol_full': 'tab:red'}
    for i, ct in enumerate(ctypes):
        for j, (mkey, mlabel, getter, _) in enumerate(metrics_to_plot):
            ax = axes[i][j]
            for arch in ARCHS:
                cells = [r for r in rows if r['arch'] == arch and r['ctype'] == ct and (mkey in r)]
                if not cells:
                    continue
                cells.sort(key=lambda r: r['severity'])
                xs = [c['severity'] for c in cells]
                ys = [getter(c) for c in cells]
                ax.plot(xs, ys, marker='o', color=colors.get(arch, None), label=arch, lw=1.4)
            if i == 0:
                ax.set_title(mlabel, fontsize=11)
            if j == 0:
                ax.set_ylabel(ct, fontsize=11)
            ax.grid(alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(loc='best', fontsize=8)
    fig.suptitle('Prong C: modality-perturbation sweep on v0 ckpts', fontsize=13)
    plt.tight_layout()
    plot_path = OUT_DIR / '19_perturbation_grid.png'
    plt.savefig(plot_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {plot_path}')
if __name__ == '__main__':
    main()
