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
LOC_FRAC, ROT_FRAC = (0.32, 0.68)
PHASES = ['locate', 'slide', 'rotate']
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))
from eval_task_aligned_metrics_23demo_20260521 import load_policy, quat_geodesic_deg, probe_axis_from_quat_wxyz, PROBE_LATERAL_AXIS, PROBE_ELEVATIONAL_AXIS, PROBE_DEPTH_AXIS, EPS_XYZ_M, EPS_ROT_DEG, EPS_LAT_M, EPS_ELEV_M, EPS_DEPTH_M, EPS_SKIN_M
from diffusion_policy_3d.common.sampler import SequenceSampler
import eval_task_aligned_metrics_23demo_20260521 as _eta
_eta.VAL_ZARR = VAL_ZARR

def episode_subsets(ds):
    n_ep = ds.replay_buffer.n_episodes
    subs = []
    for k in range(n_ep):
        d = copy.copy(ds)
        mask = np.zeros(n_ep, dtype=bool)
        mask[k] = True
        d.sampler = SequenceSampler(replay_buffer=ds.replay_buffer, sequence_length=ds.horizon, pad_before=ds.pad_before, pad_after=ds.pad_after, episode_mask=mask)
        d.train_mask = mask
        d.is_training = False
        subs.append(d)
    return subs

def phase_of_in_episode(w_idx, n_win):
    sl = int(round(LOC_FRAC * n_win))
    rot = int(round(ROT_FRAC * n_win))
    return 'locate' if w_idx < sl else 'slide' if w_idx < rot else 'rotate'

def evaluate_per_phase(cfg, dataset, policy, device):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    n_obs = cfg.n_obs_steps
    init = lambda: {'n_in_tube': 0, 'n_in_aniso': 0, 'n_total': 0, 'n_skin': 0, 'err_lat_sum_m': 0.0, 'err_count': 0, 'rot_err_sum_deg': 0.0, 'rot_err_count': 0, 'n_windows': 0}
    episode_aggs = []
    with torch.no_grad():
        for ep, sub in enumerate(episode_subsets(dataset)):
            torch.manual_seed(12345 + ep)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(12345 + ep)
            agg = {p: init() for p in PHASES}
            n_win = len(sub)
            loader = torch.utils.data.DataLoader(sub, batch_size=1, shuffle=False, num_workers=0)
            for w_idx, batch in enumerate(loader):
                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
                pred = policy.predict_action(obs_dict)
                pa = pred['action_pred']
                ga = batch['action']
                xyz_p = pa[..., :3]
                xyz_g = ga[..., :3]
                q_p = pa[..., 3:7]
                q_g = ga[..., 3:7]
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
                pc = batch['obs']['point_cloud'][:, -1, :, :3]
                dist = torch.cdist(xyz_p, pc).min(dim=-1).values
                n_skin = int((dist < EPS_SKIN_M).sum())
                ph = phase_of_in_episode(w_idx, n_win)
                a = agg[ph]
                a['n_in_tube'] += int(inside.sum())
                a['n_in_aniso'] += int(inside_a.sum())
                a['n_total'] += int(inside.numel())
                a['n_skin'] += n_skin
                a['err_lat_sum_m'] += float(err_lat.sum())
                a['err_count'] += int(err_lat.numel())
                a['rot_err_sum_deg'] += float(rot_err.sum())
                a['rot_err_count'] += int(rot_err.numel())
                a['n_windows'] += int(pa.shape[0])
            episode_aggs.append(agg)
    out = {}
    for name in PHASES:
        per_ep = []
        for agg in episode_aggs:
            a = agg[name]
            per_ep.append({'PTFR': a['n_in_tube'] / max(a['n_total'], 1), 'TSR_aniso': a['n_in_aniso'] / max(a['n_total'], 1), 'SD_CDR': a['n_skin'] / max(a['n_total'], 1), 'err_lat_mean_mm': 1000 * a['err_lat_sum_m'] / max(a['err_count'], 1), 'rot_err_mean_deg': a['rot_err_sum_deg'] / max(a['rot_err_count'], 1)})
        out[name] = {**{k: float(np.mean([m[k] for m in per_ep])) for k in per_ep[0]}, 'n_windows': sum((a[name]['n_windows'] for a in episode_aggs))}
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--arch', default=None, help='Evaluate one run and merge it into an existing CSV.')
    args = p.parse_args()
    if args.arch:
        ARCHS[:] = [args.arch]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for arch in ARCHS:
        run_dir = RUNS_DIR / arch
        print(f'\n=== {arch} ===')
        cfg, dataset, policy, ckpt = load_policy(run_dir, args.device)
        print(f'  loaded {ckpt.name}, ds size {len(dataset)}')
        t0 = time.time()
        per_phase = evaluate_per_phase(cfg, dataset, policy, args.device)
        dt = time.time() - t0
        for ph in PHASES:
            m = per_phase[ph]
            print(f"  {ph:>6s}: PTFR={m['PTFR'] * 100:5.2f}%  TSR_a={m['TSR_aniso'] * 100:5.2f}%  err_lat={m['err_lat_mean_mm']:.2f}mm  rot_err={m['rot_err_mean_deg']:.2f}deg  SD-CDR={m['SD_CDR'] * 100:.2f}%  n_w={m['n_windows']}")
            rows.append({'arch': arch, 'phase': ph, 'eval_seconds': round(dt, 1), **m})
        del policy
        torch.cuda.empty_cache()
    out = OUT_DIR / 'exp3_per_phase.csv'
    if args.arch and out.exists():
        with out.open(newline='') as f:
            previous = [r for r in csv.DictReader(f) if r['arch'] != args.arch]
        rows = previous + rows
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f'\n[wrote] {out}')
if __name__ == '__main__':
    main()
