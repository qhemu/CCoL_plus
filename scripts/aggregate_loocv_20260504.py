from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
import dill
import hydra
import numpy as np
import torch
import wandb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
LOOCV_DATA = Path('/path/to/carotid_data/loocv')
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_v0_data')
DATE_TAG = '20260504'
ARCHS = ['dp3_baseline', 'dp3_us', 'ablation_concat', 'ablation_no_ode', 'ccol_full']
FOLDS = list(range(6))
EPS_XYZ_M = 0.005
EPS_ROT_DEG = 10.0
EPS_SKIN_M = 0.005
DT_S = 0.007
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))
from eval_task_aligned_metrics_20260504 import quat_geodesic_deg, probe_z_from_quat_wxyz, surface_pca_normal, compute_jerk

def find_best_ckpt(run_dir: Path) -> Path | None:
    ckpts = list((run_dir / 'checkpoints').glob('epoch=*.ckpt'))
    if not ckpts:
        latest = run_dir / 'checkpoints' / 'latest.ckpt'
        return latest if latest.exists() else None

    def score(p):
        try:
            tail = p.name.split('test_mean_score=')[1].split('.ckpt')[0]
            return float(tail)
        except Exception:
            return -1000000000.0
    return max(ckpts, key=score)

def load_workspace(run_dir: Path, ckpt_path: Path, val_zarr: Path, device: str):
    from train import TrainDP3Workspace
    payload = torch.load(ckpt_path, map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    cfg.training.device = device
    cfg.dataloader.num_workers = 0
    cfg.task.dataset.zarr_path = str(val_zarr)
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

def evaluate_one(cfg, dataset, policy, device):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(cfg.dataloader.batch_size, len(dataset)), shuffle=False, num_workers=0)
    n_obs = cfg.n_obs_steps
    tsr_in = sd_in = total = 0
    jerk_sum = 0.0
    n_win = 0
    theta_sum = 0.0
    theta_count = 0
    mse_sum = 0.0
    n_mse = 0
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            pred = policy.predict_action(obs_dict)
            pa, ga = (pred['action_pred'], batch['action'])
            B, H, _ = pa.shape
            xyz_p, xyz_g = (pa[..., :3], ga[..., :3])
            q_p, q_g = (pa[..., 3:7], ga[..., 3:7])
            xyz_err = (xyz_p - xyz_g).norm(dim=-1)
            rot_err = quat_geodesic_deg(q_p, q_g)
            inside = (xyz_err < EPS_XYZ_M) & (rot_err < EPS_ROT_DEG)
            tsr_in += int(inside.sum())
            total += int(inside.numel())
            pc = batch['obs']['point_cloud'][:, -1, :, :3]
            dist = torch.cdist(xyz_p, pc).min(dim=-1).values
            sd_in += int((dist < EPS_SKIN_M).sum())
            jerk_sum += float(compute_jerk(xyz_p, DT_S).sum())
            n_win += B
            n_surface = surface_pca_normal(pc).unsqueeze(1).expand(-1, H, -1)
            pz = probe_z_from_quat_wxyz(q_p)
            cos = (pz * n_surface).sum(dim=-1).abs().clamp(max=1.0)
            theta = torch.rad2deg(torch.acos(cos))
            theta_sum += float(theta.sum())
            theta_count += int(theta.numel())
            mse = torch.nn.functional.mse_loss(pa, ga).item()
            mse_sum += mse * B
            n_mse += B
    return {'TSR': tsr_in / max(total, 1), 'SD_CDR': sd_in / max(total, 1), 'Jerk_mean': jerk_sum / max(n_win, 1), 'theta_perp_deg': theta_sum / max(theta_count, 1), 'sample_mse': mse_sum / max(n_mse, 1), 'n_windows': n_win, 'n_steps': total}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for arch in ARCHS:
        for fold in FOLDS:
            tag = f'loocv_{arch}_fold{fold}_{DATE_TAG}'
            run_dir = RUNS_DIR / tag
            if not run_dir.exists():
                print(f'[skip] {tag} — run dir missing')
                continue
            ckpt = find_best_ckpt(run_dir)
            if ckpt is None:
                print(f'[skip] {tag} — no ckpt')
                continue
            val_zarr = LOOCV_DATA / f'fold{fold}' / 'carotid_val.zarr'
            print(f'=== {tag}  ckpt={ckpt.name} ===')
            try:
                t0 = time.time()
                cfg, ds, policy = load_workspace(run_dir, ckpt, val_zarr, args.device)
                metrics = evaluate_one(cfg, ds, policy, args.device)
                dt = time.time() - t0
                print(f'  → {metrics}  dt={dt:.1f}s')
                rows.append({'arch': arch, 'fold': fold, 'ckpt': ckpt.name, 'eval_seconds': round(dt, 1), **metrics})
                del policy
                torch.cuda.empty_cache()
            except Exception as e:
                import traceback
                traceback.print_exc()
                rows.append({'arch': arch, 'fold': fold, 'ckpt': ckpt.name if ckpt else 'none', 'error': str(e)})
    keys = ['arch', 'fold', 'ckpt', 'n_windows', 'n_steps', 'TSR', 'SD_CDR', 'Jerk_mean', 'theta_perp_deg', 'sample_mse', 'eval_seconds', 'error']
    pf_path = OUT_DIR / '18_loocv_per_fold.csv'
    with open(pf_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print(f'\nWrote {pf_path}')
    agg = {}
    for arch in ARCHS:
        sub = [r for r in rows if r['arch'] == arch and 'TSR' in r]
        if not sub:
            continue

        def stat(k):
            xs = [r[k] for r in sub]
            return (float(np.mean(xs)), float(np.std(xs)), len(xs))
        agg[arch] = {'TSR_mean_std': stat('TSR'), 'SD_CDR_mean_std': stat('SD_CDR'), 'Jerk_mean_std': stat('Jerk_mean'), 'theta_perp_mean_std': stat('theta_perp_deg'), 'mse_mean_std': stat('sample_mse')}
    summary_csv = OUT_DIR / '18_loocv_summary.csv'
    with open(summary_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['arch', 'n_folds', 'TSR_mean', 'TSR_std', 'SD_CDR_mean', 'SD_CDR_std', 'Jerk_mean', 'Jerk_std', 'theta_perp_mean', 'theta_perp_std', 'mse_mean', 'mse_std'])
        for arch in ARCHS:
            if arch not in agg:
                continue
            a = agg[arch]
            tm, ts, n = a['TSR_mean_std']
            sm, ss, _ = a['SD_CDR_mean_std']
            jm, js, _ = a['Jerk_mean_std']
            thm, ths, _ = a['theta_perp_mean_std']
            mm, ms, _ = a['mse_mean_std']
            w.writerow([arch, n, tm, ts, sm, ss, jm, js, thm, ths, mm, ms])
    print(f'Wrote {summary_csv}')
    md_path = OUT_DIR / '18_loocv_summary.md'
    with open(md_path, 'w') as f:
        f.write(f'# LOOCV summary — 6-fold leave-one-demo, eval at best test_mean_score ckpt\n\n')
        f.write(f'Folds: {len(FOLDS)}; archs: {len(ARCHS)}\n\n')
        f.write('| arch | n folds | TSR (%, mean±std) | SD-CDR (%, mean±std) | Jerk (mean±std) | θ⊥ (°, mean±std) | sample MSE (mean±std) |\n')
        f.write('|---|---|---|---|---|---|---|\n')
        for arch in ARCHS:
            if arch not in agg:
                continue
            a = agg[arch]
            tm, ts, n = a['TSR_mean_std']
            sm, ss, _ = a['SD_CDR_mean_std']
            jm, js, _ = a['Jerk_mean_std']
            thm, ths, _ = a['theta_perp_mean_std']
            mm, ms, _ = a['mse_mean_std']
            f.write(f'| {arch} | {n} | {tm * 100:.2f}±{ts * 100:.2f} | {sm * 100:.2f}±{ss * 100:.2f} | {jm:.2g}±{js:.2g} | {thm:.2f}±{ths:.2f} | {mm:.2e}±{ms:.2e} |\n')
        f.write('\n## LaTeX rows (paste into 5-Experiments.tex tab:loocv)\n```\n')
        for arch in ARCHS:
            if arch not in agg:
                continue
            a = agg[arch]
            tag = arch.replace('_', '\\_')
            tm, ts, _ = a['TSR_mean_std']
            sm, ss, _ = a['SD_CDR_mean_std']
            jm, js, _ = a['Jerk_mean_std']
            thm, ths, _ = a['theta_perp_mean_std']
            f.write(f'\\texttt{{{tag}}} & {tm * 100:.1f}$\\pm${ts * 100:.1f} & {sm * 100:.1f}$\\pm${ss * 100:.1f} & {jm:.0f}$\\pm${js:.0f} & {thm:.1f}$\\pm${ths:.1f} \\\\\n')
        f.write('```\n')
    print(f'Wrote {md_path}')
    metrics_to_plot = [('TSR', 'TSR (%)', lambda r: r['TSR'] * 100), ('SD_CDR', 'SD-CDR (%)', lambda r: r['SD_CDR'] * 100), ('Jerk_mean', 'Jerk (m/s³)', lambda r: r['Jerk_mean']), ('theta_perp_deg', 'θ⊥ (°)', lambda r: r['theta_perp_deg'])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (key, lbl, getter) in zip(axes.flat, metrics_to_plot):
        data = []
        labels = []
        for arch in ARCHS:
            sub = [r for r in rows if r['arch'] == arch and key in r]
            if not sub:
                continue
            data.append([getter(r) for r in sub])
            labels.append(arch)
        ax.boxplot(data, labels=labels, showmeans=True)
        ax.set_ylabel(lbl)
        ax.tick_params(axis='x', rotation=20)
        ax.grid(alpha=0.3)
    fig.suptitle('LOOCV — per-arch boxplot across 6 folds (each box = 6 points)')
    plt.tight_layout()
    box_path = OUT_DIR / '18_loocv_box.png'
    plt.savefig(box_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {box_path}')
if __name__ == '__main__':
    main()
