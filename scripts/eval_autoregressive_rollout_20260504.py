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
import zarr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_v0_data')
ARCHS = ['dp3_baseline', 'dp3_us', 'ablation_concat', 'ablation_no_ode', 'ccol_full']
ROLLOUT_STEPS = 200
EPS_TUBE_M = 0.005
EPS_TUBE_DEG = 10.0
DT_S = 0.007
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
    return (cfg, policy, ckpt_path)

def load_val_raw(device: str):
    r = zarr.open(VAL_ZARR, 'r')
    state = r['data/state'][:]
    action = r['data/action'][:, :7]
    pc = r['data/point_cloud'][:]
    us = r['data/us_img'][:]
    wr = r['data/wrench'][:]
    us_chw = (us.astype(np.float32) / 255.0).transpose(0, 3, 1, 2)
    return {'state': state, 'action': action, 'pc': pc.astype(np.float32), 'us': us_chw, 'wrench': wr.astype(np.float32)}

def autoregressive_rollout(policy, cfg, raw, device, n_rollout_steps=ROLLOUT_STEPS, n_action_steps=None):
    n_obs = cfg.n_obs_steps
    if n_action_steps is None:
        n_action_steps = cfg.n_action_steps
    T_total = raw['state'].shape[0]
    assert n_rollout_steps + n_obs < T_total, f'need n_rollout_steps+{n_obs} <= {T_total}, got {n_rollout_steps}'
    rollout_states = list(raw['state'][:n_obs])
    gt_states = list(raw['state'][:n_obs])
    use_us = bool(getattr(policy.obs_encoder, 'use_us_img', False))
    use_wrench = bool(getattr(policy.obs_encoder, 'use_wrench', False))
    chunk_actions = None
    chunk_idx = 0
    drift_xyz_per_step = []
    drift_rot_deg_per_step = []
    pred_states_per_step = []
    gt_states_per_step = []
    for k in range(n_rollout_steps):
        t = n_obs + k
        if chunk_actions is None or chunk_idx >= n_action_steps:
            obs_proprio = np.stack(rollout_states[-n_obs:], axis=0)
            obs_pc = raw['pc'][t - n_obs:t]
            obs_us = raw['us'][t - n_obs:t]
            obs_wrench = raw['wrench'][t - n_obs:t]
            obs_dict = {'agent_pos': torch.from_numpy(obs_proprio).unsqueeze(0).float().to(device), 'point_cloud': torch.from_numpy(obs_pc).unsqueeze(0).float().to(device)}
            if use_us:
                obs_dict['us_img'] = torch.from_numpy(obs_us).unsqueeze(0).float().to(device)
            if use_wrench:
                obs_dict['wrench'] = torch.from_numpy(obs_wrench).unsqueeze(0).float().to(device)
            with torch.no_grad():
                pred = policy.predict_action(obs_dict)
            chunk_actions = pred['action_pred'][0].cpu().numpy()
            chunk_idx = 0
        next_state = chunk_actions[chunk_idx].copy()
        chunk_idx += 1
        rollout_states.append(next_state)
        gt = raw['state'][t]
        gt_states.append(gt)
        pred_states_per_step.append(next_state)
        gt_states_per_step.append(gt)
        drift_xyz = float(np.linalg.norm(next_state[:3] - gt[:3]))
        qp = next_state[3:7]
        qg = gt[3:7]
        qp = qp / (np.linalg.norm(qp) + 1e-08)
        qg = qg / (np.linalg.norm(qg) + 1e-08)
        cos_q = float(min(1.0, abs(np.dot(qp, qg))))
        drift_rot_deg = float(np.degrees(2.0 * np.arccos(cos_q)))
        drift_xyz_per_step.append(drift_xyz)
        drift_rot_deg_per_step.append(drift_rot_deg)
    drift_xyz_arr = np.array(drift_xyz_per_step)
    drift_rot_arr = np.array(drift_rot_deg_per_step)
    in_tube = (drift_xyz_arr < EPS_TUBE_M) & (drift_rot_arr < EPS_TUBE_DEG)
    tube_exit_idx = -1
    for i, ok in enumerate(in_tube):
        if not ok:
            tube_exit_idx = i
            break
    return {'pred_states': np.array(pred_states_per_step), 'gt_states': np.array(gt_states_per_step), 'drift_xyz': drift_xyz_arr, 'drift_rot_deg': drift_rot_arr, 'max_drift_xyz_m': float(drift_xyz_arr.max()), 'final_drift_xyz_m': float(drift_xyz_arr[-1]), 'mean_drift_xyz_m': float(drift_xyz_arr.mean()), 'tube_steps_before_exit': tube_exit_idx if tube_exit_idx >= 0 else len(in_tube), 'in_tube_fraction': float(in_tube.mean())}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--rollout_steps', type=int, default=ROLLOUT_STEPS)
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_val_raw(args.device)
    print(f"val zarr loaded: T={raw['state'].shape[0]}, requested rollout={args.rollout_steps}")
    rows = []
    traces = {}
    for arch in ARCHS:
        run_dir = RUNS_DIR / f'{arch}_20260503'
        if not run_dir.exists():
            print(f'[skip] {arch} — run dir missing')
            continue
        print(f'\n=== {arch} ===')
        try:
            cfg, policy, ckpt = load_policy(run_dir, args.device)
            print(f'  loaded {ckpt.name}')
            t0 = time.time()
            r = autoregressive_rollout(policy, cfg, raw, args.device, n_rollout_steps=args.rollout_steps)
            dt = time.time() - t0
            print(f"  rollout done in {dt:.1f}s — max_drift={r['max_drift_xyz_m'] * 1000:.1f}mm, final_drift={r['final_drift_xyz_m'] * 1000:.1f}mm, in-tube={r['in_tube_fraction'] * 100:.1f}%, steps_before_exit={r['tube_steps_before_exit']}")
            rows.append({'arch': arch, 'max_drift_xyz_mm': r['max_drift_xyz_m'] * 1000, 'final_drift_xyz_mm': r['final_drift_xyz_m'] * 1000, 'mean_drift_xyz_mm': r['mean_drift_xyz_m'] * 1000, 'tube_steps_before_exit': r['tube_steps_before_exit'], 'in_tube_fraction': r['in_tube_fraction'], 'eval_seconds': round(dt, 1)})
            traces[arch] = r
            del policy
            torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            traceback.print_exc()
            rows.append({'arch': arch, 'error': str(e)})
    keys = ['arch', 'max_drift_xyz_mm', 'final_drift_xyz_mm', 'mean_drift_xyz_mm', 'tube_steps_before_exit', 'in_tube_fraction', 'eval_seconds', 'error']
    csv_path = OUT_DIR / '20_autoregressive_rollout.csv'
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print(f'\nWrote {csv_path}')
    md_path = OUT_DIR / '20_autoregressive_rollout.md'
    with open(md_path, 'w') as f:
        f.write(f'# Prong D — autoregressive rollout drift on v0 ckpts\n\n')
        f.write(f'Eval set: {VAL_ZARR}  (1 ep)\n')
        f.write(f'Rollout: {args.rollout_steps} steps from t={2}; replan every n_action_steps; sensors (PC, US, wrench) replayed from val zarr; agent_pos fed by model.\n\n')
        f.write('| arch | max drift (mm) | mean drift (mm) | final drift (mm) | tube steps before exit | in-tube % |\n')
        f.write('|---|---|---|---|---|---|\n')
        for r in rows:
            if 'error' in r:
                continue
            f.write(f"| {r['arch']} | {r['max_drift_xyz_mm']:.1f} | {r['mean_drift_xyz_mm']:.1f} | {r['final_drift_xyz_mm']:.1f} | {r['tube_steps_before_exit']} | {r['in_tube_fraction'] * 100:.1f} |\n")
        f.write('\n## LaTeX snippet for tab:v0_autoregressive\n```\n')
        for r in rows:
            if 'error' in r:
                continue
            tag = r['arch'].replace('_', '\\_')
            f.write(f"\\texttt{{{tag}}} & {r['mean_drift_xyz_mm']:.1f} & {r['max_drift_xyz_mm']:.1f} & {r['final_drift_xyz_mm']:.1f} & {r['tube_steps_before_exit']} & {r['in_tube_fraction'] * 100:.1f} \\\\\n")
        f.write('```\n')
    print(f'Wrote {md_path}')
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    colors = {'dp3_baseline': 'tab:gray', 'dp3_us': 'tab:blue', 'ablation_concat': 'tab:orange', 'ablation_no_ode': 'tab:green', 'ccol_full': 'tab:red'}
    for arch in ARCHS:
        if arch not in traces:
            continue
        d = traces[arch]
        axes[0].plot(d['drift_xyz'] * 1000, color=colors.get(arch), label=arch, lw=1.4)
        axes[1].plot(d['drift_rot_deg'], color=colors.get(arch), label=arch, lw=1.4)
    axes[0].axhline(EPS_TUBE_M * 1000, color='black', ls=':', alpha=0.5, label=f'5 mm tube')
    axes[0].set_ylabel('xyz drift (mm)')
    axes[0].legend(loc='upper left', fontsize=9)
    axes[0].grid(alpha=0.3)
    axes[1].axhline(EPS_TUBE_DEG, color='black', ls=':', alpha=0.5, label='10° tube')
    axes[1].set_ylabel('quat drift (deg)')
    axes[1].set_xlabel('rollout step')
    axes[1].legend(loc='upper left', fontsize=9)
    axes[1].grid(alpha=0.3)
    fig.suptitle(f'Prong D: autoregressive rollout drift over {args.rollout_steps} steps')
    plt.tight_layout()
    plot_path = OUT_DIR / '20_autoregressive_rollout.png'
    plt.savefig(plot_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {plot_path}')
if __name__ == '__main__':
    main()
