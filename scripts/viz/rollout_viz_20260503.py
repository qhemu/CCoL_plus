import argparse
import os
import sys
import time
from pathlib import Path
import dill
import torch
import zarr
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hydra
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_v0_data')
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))

def load_policy(run_dir: Path, device: str):
    from train import TrainDP3Workspace
    ckpts = list((run_dir / 'checkpoints').glob('epoch=*.ckpt'))
    if ckpts:
        ckpt_path = max(ckpts, key=lambda p: p.stat().st_mtime)
    else:
        ckpt_path = run_dir / 'checkpoints' / 'latest.ckpt'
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

def receding_horizon_rollout(cfg, dataset, policy, device):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    n_obs = cfg.n_obs_steps
    n_act = cfg.n_action_steps
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    pred_traj_list, gt_traj_list, idx_list = ([], [], [])
    with torch.no_grad():
        for i, batch in enumerate(loader):
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            pred = policy.predict_action(obs_dict)
            pred_action = pred['action_pred'][0].cpu().numpy()
            gt_action = batch['action'][0].cpu().numpy()
            pred_traj_list.append(pred_action[:n_act])
            gt_traj_list.append(gt_action[:n_act])
            idx_list.append(i)
    return (np.array(pred_traj_list), np.array(gt_traj_list), np.array(idx_list))

def plot_rollout(records, out_path):
    fig, axes = plt.subplots(7, 1, figsize=(13, 12), sharex=True)
    labels = ['x (m)', 'y (m)', 'z (m)', 'qw', 'qx', 'qy', 'qz']
    any_tag = next(iter(records))
    gt = records[any_tag]['gt']
    n_win, hor, _ = gt.shape
    t = np.arange(n_win)
    phase_bounds = [(0, 80, 'locate', '#fff3d4'), (80, 170, 'slide', '#d4e8ff'), (170, 250, 'rotate', '#d8f0d4')]
    for j in range(7):
        ymin, ymax = (-1000000000.0, 1000000000.0)
        for a, b, _, c in phase_bounds:
            axes[j].axvspan(a, min(b, n_win), color=c, alpha=0.55, zorder=0)
    for j in range(7):
        axes[j].plot(t, gt[:, 0, j], lw=1.6, color='black', alpha=0.85, label='GT')
    colors = {'ccol_full': 'tab:red', 'dp3_baseline': 'tab:gray', 'dp3_us': 'tab:blue', 'ablation_concat': 'tab:orange', 'ablation_no_ode': 'tab:green'}
    for tag, rec in records.items():
        pred = rec['pred']
        c = colors.get(tag, None)
        for j in range(7):
            axes[j].plot(t, pred[:, 0, j], lw=1.1, color=c, alpha=0.9, label=tag)
    for j, lbl in enumerate(labels):
        axes[j].set_ylabel(lbl, fontsize=10)
        axes[j].grid(alpha=0.25, zorder=1)
        for a, _, _, _ in phase_bounds[1:]:
            axes[j].axvline(a, color='#888', linestyle=':', linewidth=0.8, zorder=1)
    for a, b, name, _ in phase_bounds:
        axes[0].text((a + min(b, n_win)) / 2, axes[0].get_ylim()[1], name, ha='center', va='bottom', fontsize=10, color='#444', fontweight='bold')
    axes[0].legend(loc='upper right', ncol=5, fontsize=9)
    axes[-1].set_xlabel('window index (≈ 1 control step per window; phases shaded)', fontsize=10)
    fig.suptitle('Rollout viz on v0 val zarr — predicted vs GT (first action of each horizon window)', fontsize=12, y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)

def plot_xyz_3d(records, out_path):
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')
    any_tag = next(iter(records))
    gt = records[any_tag]['gt'][:, 0, :3]
    n_win = gt.shape[0]
    phase_bounds = [(0, 80, 'locate', '#c89c00'), (80, 170, 'slide', '#3a6abf'), (170, 250, 'rotate', '#3aa040')]
    for a, b, name, c in phase_bounds:
        b = min(b, n_win)
        if a >= b:
            continue
        ax.plot(gt[a:b, 0], gt[a:b, 1], gt[a:b, 2], color=c, lw=2.4, alpha=0.85, label=f'GT — {name}')
    ax.scatter(gt[0, 0], gt[0, 1], gt[0, 2], s=110, c='lime', edgecolor='black', linewidth=1.5, label='start', zorder=10)
    ax.scatter(gt[-1, 0], gt[-1, 1], gt[-1, 2], s=110, c='red', edgecolor='black', linewidth=1.5, marker='X', label='end', zorder=10)
    colors = {'ccol_full': 'tab:red', 'dp3_baseline': 'tab:gray', 'dp3_us': 'tab:blue', 'ablation_concat': 'tab:orange', 'ablation_no_ode': 'tab:green'}
    for tag, rec in records.items():
        p = rec['pred'][:, 0, :3]
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=colors.get(tag, None), lw=1.2, alpha=0.85, linestyle='--', label=tag)
    rx, ry, rz = (np.ptp(gt[:, 0]), np.ptp(gt[:, 1]), np.ptp(gt[:, 2]))
    mx = max(rx, ry, rz, 1e-06)
    try:
        ax.set_box_aspect((rx / mx, ry / mx, rz / mx))
    except Exception:
        pass
    ax.view_init(elev=22, azim=-65)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.legend(loc='upper left', fontsize=9, framealpha=0.92)
    ax.set_title('EE trajectory — GT (phase-segmented, solid) vs predicted (dashed)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', default='ccol_full,dp3_baseline,dp3_us', help='comma-separated run tags (without _20260503 suffix)')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = {}
    for tag in args.runs.split(','):
        run_dir = RUNS_DIR / f'{tag}_20260503'
        if not run_dir.exists():
            print(f'  skip {tag}: dir missing')
            continue
        print(f'\n=== {tag} ===')
        t0 = time.time()
        cfg, dataset, policy, ckpt = load_policy(run_dir, args.device)
        print(f'  loaded {ckpt.name}, ds size {len(dataset)}')
        pred, gt, _ = receding_horizon_rollout(cfg, dataset, policy, args.device)
        mse = ((pred - gt) ** 2).mean()
        records[tag] = {'pred': pred, 'gt': gt, 'mse': float(mse)}
        print(f'  windows={pred.shape[0]} horizon={pred.shape[1]} dt={time.time() - t0:.1f}s mse={mse:.5g}')
        del policy
        torch.cuda.empty_cache()
    if records:
        print('\nPlotting...')
        plot_rollout(records, OUT_DIR / '14_rollout_pred_vs_gt_per_axis.png')
        plot_xyz_3d(records, OUT_DIR / '14_rollout_pred_vs_gt_3d.png')
        print(f'Saved 14_rollout_*.png to {OUT_DIR}')
if __name__ == '__main__':
    main()
