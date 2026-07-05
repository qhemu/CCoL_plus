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
from scipy import stats
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
LOOCV_DATA = Path('/path/to/carotid_data/v1/loocv')
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_v0_data')
ARCHS = ['dp3_baseline', 'dp3_us', 'ablation_concat', 'ablation_no_ode', 'ccol_full']
SEEDS = [42, 43, 44]
EPS_XYZ_M = 0.005
EPS_ROT_DEG = 10.0
EPS_SKIN_M = 0.005
DT_S = 0.007
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))
from eval_task_aligned_metrics_20260504 import quat_geodesic_deg, probe_z_from_quat_wxyz, surface_pca_normal, compute_jerk

def find_runs(date_tag: str, phase: str | None=None):
    found = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir() or not d.name.startswith('loocv_v1_') or (not d.name.endswith(f'_{date_tag}')):
            continue
        rest = d.name[len('loocv_v1_'):]
        run_phase = None
        if rest.startswith('p') and '_' in rest and rest[1:rest.index('_')].isdigit():
            run_phase = rest[1:rest.index('_')]
            rest = rest[rest.index('_') + 1:]
        if phase is not None and run_phase != phase:
            continue
        arch = next((a for a in ARCHS if rest.startswith(f'{a}_')), None)
        if arch is None:
            continue
        rest_after_arch = rest[len(f'{arch}_'):]
        seg = rest_after_arch.rsplit(f'_{date_tag}', 1)[0]
        seed_idx = seg.rfind('_seed')
        if seed_idx < 0:
            continue
        fold = seg[:seed_idx]
        try:
            seed = int(seg[seed_idx + len('_seed'):])
        except ValueError:
            continue
        if (d / 'checkpoints').exists():
            found.append((arch, fold, seed, run_phase, d))
    return found

def find_best_ckpt(run_dir: Path) -> Path | None:
    ckpts = list((run_dir / 'checkpoints').glob('epoch=*.ckpt'))
    if not ckpts:
        latest = run_dir / 'checkpoints' / 'latest.ckpt'
        return latest if latest.exists() else None

    def score(p):
        try:
            return float(p.name.split('test_mean_score=')[1].split('.ckpt')[0])
        except Exception:
            return -1000000000.0
    return max(ckpts, key=score)

def load_workspace(run_dir, ckpt_path, val_zarr, device):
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
    n_in_tube = n_in_skin = n_total = 0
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
            n_in_tube += int(inside.sum())
            n_total += int(inside.numel())
            pc = batch['obs']['point_cloud'][:, -1, :, :3]
            dist = torch.cdist(xyz_p, pc).min(dim=-1).values
            n_in_skin += int((dist < EPS_SKIN_M).sum())
            jerk_sum += float(compute_jerk(xyz_p, DT_S).sum())
            n_win += B
            n_surf = surface_pca_normal(pc).unsqueeze(1).expand(-1, H, -1)
            pz = probe_z_from_quat_wxyz(q_p)
            cos = (pz * n_surf).sum(dim=-1).abs().clamp(max=1.0)
            theta = torch.rad2deg(torch.acos(cos))
            theta_sum += float(theta.sum())
            theta_count += int(theta.numel())
            mse = torch.nn.functional.mse_loss(pa, ga).item()
            mse_sum += mse * B
            n_mse += B
    return {'TSR': n_in_tube / max(n_total, 1), 'SD_CDR': n_in_skin / max(n_total, 1), 'Jerk': jerk_sum / max(n_win, 1), 'theta': theta_sum / max(theta_count, 1), 'mse': mse_sum / max(n_mse, 1)}

def welch_test(a, b):
    if len(a) < 2 or len(b) < 2:
        return (float('nan'), float('nan'), float('nan'))
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    sa, sb = (float(np.std(a, ddof=1)), float(np.std(b, ddof=1)))
    pooled = np.sqrt((sa ** 2 + sb ** 2) / 2)
    d = (float(np.mean(a)) - float(np.mean(b))) / pooled if pooled > 0 else float('nan')
    return (float(t_stat), float(p_val), float(d))

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--date', required=True, help='DATE tag of v1 runs to aggregate (matches run_loocv_v1.sh)')
    p.add_argument('--phase', choices=['1', '2'], default=None, help="filter to runs from a specific phase ('1' or '2'); default: include both")
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = find_runs(args.date, phase=args.phase)
    print(f'Found {len(runs)} v1 runs for date={args.date}' + (f' (phase={args.phase})' if args.phase else ''))
    rows = []
    for arch, fold, seed, phase, run_dir in runs:
        ckpt = find_best_ckpt(run_dir)
        if ckpt is None:
            continue
        val_zarr = LOOCV_DATA / fold / 'carotid_val.zarr'
        if not val_zarr.exists():
            print(f'[skip] {fold} val zarr missing')
            continue
        print(f"=== {arch} {fold} seed={seed} (phase={phase or '?'}) ===")
        try:
            t0 = time.time()
            cfg, ds, policy = load_workspace(run_dir, ckpt, val_zarr, args.device)
            metrics = evaluate_one(cfg, ds, policy, args.device)
            print(f'  → {metrics}  dt={time.time() - t0:.1f}s')
            rows.append({'arch': arch, 'fold': fold, 'seed': seed, 'phase': phase or '', **metrics})
            del policy
            torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            traceback.print_exc()
            rows.append({'arch': arch, 'fold': fold, 'seed': seed, 'error': str(e)})
    keys = ['arch', 'fold', 'seed', 'TSR', 'SD_CDR', 'Jerk', 'theta', 'mse', 'error']
    pf_path = OUT_DIR / '40_loocv_v1_per_run.csv'
    with open(pf_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print(f'Wrote {pf_path}')
    agg = {}
    for arch in ARCHS:
        sub = [r for r in rows if r['arch'] == arch and 'TSR' in r]
        if not sub:
            continue
        agg[arch] = {m: (float(np.mean([r[m] for r in sub])), float(np.std([r[m] for r in sub])), len(sub)) for m in ['TSR', 'SD_CDR', 'Jerk', 'theta', 'mse']}
    tests = {}
    if 'ccol_full' in agg:
        full = [r for r in rows if r['arch'] == 'ccol_full' and 'TSR' in r]
        for arch in ARCHS:
            if arch == 'ccol_full' or arch not in agg:
                continue
            other = [r for r in rows if r['arch'] == arch and 'TSR' in r]
            tests[arch] = {}
            for m in ['TSR', 'SD_CDR', 'Jerk', 'theta', 'mse']:
                a = [r[m] for r in full]
                b = [r[m] for r in other]
                t, p, d = welch_test(a, b)
                tests[arch][m] = {'t': t, 'p': p, 'cohen_d': d}
    md_path = OUT_DIR / '40_loocv_v1_summary.md'
    with open(md_path, 'w') as f:
        f.write(f'# v1 LOOCV summary (date={args.date})\n\n')
        f.write(f'n folds × n seeds = n samples per arch.\n\n')
        f.write('## Per-arch mean ± std\n\n')
        f.write('| arch | n | TSR(%) | SD-CDR(%) | Jerk | θ⊥(°) | MSE |\n')
        f.write('|---|---|---|---|---|---|---|\n')
        for arch in ARCHS:
            if arch not in agg:
                continue
            a = agg[arch]
            tm, ts, n = a['TSR']
            sm, ss, _ = a['SD_CDR']
            jm, js, _ = a['Jerk']
            thm, ths, _ = a['theta']
            mm, ms, _ = a['mse']
            f.write(f'| {arch} | {n} | {tm * 100:.2f}±{ts * 100:.2f} | {sm * 100:.2f}±{ss * 100:.2f} | {jm:.2g}±{js:.2g} | {thm:.2f}±{ths:.2f} | {mm:.2e}±{ms:.2e} |\n')
        if tests:
            f.write("\n## Welch's t-test: ccol_full vs each ablation\n\n")
            f.write("| ablation | metric | t | p | Cohen's d | sig? |\n")
            f.write('|---|---|---|---|---|---|\n')
            for arch, mtests in tests.items():
                for m, st in mtests.items():
                    sig = '**p<0.05**' if not np.isnan(st['p']) and st['p'] < 0.05 else 'n.s.'
                    f.write(f"| {arch} | {m} | {st['t']:.2f} | {st['p']:.3f} | {st['cohen_d']:+.2f} | {sig} |\n")
        f.write('\n## LaTeX rows for tab:loocv_v1 (paste into 5-Experiments.tex)\n```\n')
        for arch in ARCHS:
            if arch not in agg:
                continue
            a = agg[arch]
            tag = arch.replace('_', '\\_')
            f.write(f"\\texttt{{{tag}}} & {a['TSR'][0] * 100:.1f}$\\pm${a['TSR'][1] * 100:.1f} & {a['SD_CDR'][0] * 100:.1f}$\\pm${a['SD_CDR'][1] * 100:.1f} & {a['Jerk'][0]:.0f}$\\pm${a['Jerk'][1]:.0f} & {a['theta'][0]:.1f}$\\pm${a['theta'][1]:.1f} \\\\\n")
        f.write('```\n')
    print(f'Wrote {md_path}')
    if rows:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        plots = [('TSR', 'TSR (%)', lambda v: v * 100, axes[0, 0]), ('SD_CDR', 'SD-CDR (%)', lambda v: v * 100, axes[0, 1]), ('Jerk', 'Jerk', lambda v: v, axes[1, 0]), ('theta', 'θ⊥ (°)', lambda v: v, axes[1, 1])]
        for key, lbl, scale, ax in plots:
            data = []
            labels = []
            for arch in ARCHS:
                sub = [scale(r[key]) for r in rows if r['arch'] == arch and key in r]
                if sub:
                    data.append(sub)
                    labels.append(arch)
            ax.boxplot(data, labels=labels, showmeans=True)
            ax.set_ylabel(lbl)
            ax.tick_params(axis='x', rotation=20)
            ax.grid(alpha=0.3)
        fig.suptitle(f'v1 LOOCV — per-arch boxplot (n = folds × seeds), date={args.date}')
        plt.tight_layout()
        bx = OUT_DIR / '40_loocv_v1_box.png'
        plt.savefig(bx, dpi=140, bbox_inches='tight')
        plt.close(fig)
        print(f'Wrote {bx}')
if __name__ == '__main__':
    main()
