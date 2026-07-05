import argparse
import os
import sys
import time
from pathlib import Path
import dill
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hydra
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_main')
ARCH_LABEL = {'M3_dp3_baseline_20p3_20260530': 'dp3_baseline', 'M3_dp3_us_20p3_20260530': 'dp3_us', 'M3_A_vim_p1_20p3_20260530': 'CCoL (ViM, ours)', 'M3_B_resnet18_p1_20p3_20260530': 'CCoL (ResNet18)'}
ARCH_COLOR = {'M3_dp3_baseline_20p3_20260530': 'tab:gray', 'M3_dp3_us_20p3_20260530': 'tab:blue', 'M3_A_vim_p1_20p3_20260530': 'tab:red', 'M3_B_resnet18_p1_20p3_20260530': 'tab:green'}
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
    pred_traj_list, gt_traj_list = ([], [])
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            pred = policy.predict_action(obs_dict)
            pred_traj_list.append(pred['action_pred'][0].cpu().numpy()[:n_act])
            gt_traj_list.append(batch['action'][0].cpu().numpy()[:n_act])
    return (np.array(pred_traj_list), np.array(gt_traj_list))

def episode_window_bounds(val_zarr, n_windows):
    import zarr
    ee = np.asarray(zarr.open(val_zarr, 'r')['meta/episode_ends'][:])
    lengths = np.diff(np.concatenate([[0], ee]))
    offset = (int(lengths.sum()) - n_windows) / len(lengths)
    assert abs(offset - round(offset)) < 1e-06, f'non-integer window offset {offset}'
    wpe = lengths - int(round(offset))
    bounds = np.concatenate([[0], np.cumsum(wpe)]).astype(int).tolist()
    assert bounds[-1] == n_windows, f'bounds end {bounds[-1]} != n_windows {n_windows}'
    return bounds

def plot_per_axis(records, ep_bounds, out_path):
    fig, axes = plt.subplots(7, 1, figsize=(13, 12), sharex=True)
    labels = ['x (m)', 'y (m)', 'z (m)', 'qw', 'qx', 'qy', 'qz']
    any_tag = next(iter(records))
    gt = records[any_tag]['gt']
    n_win = gt.shape[0]
    t = np.arange(n_win)
    ep_shade = ['#f3f3f3', '#e8eef7']
    for j in range(7):
        for e in range(len(ep_bounds) - 1):
            axes[j].axvspan(ep_bounds[e], ep_bounds[e + 1], color=ep_shade[e % 2], alpha=0.6, zorder=0)
        axes[j].plot(t, gt[:, 0, j], lw=1.7, color='black', alpha=0.85, label='GT')
    for tag, rec in records.items():
        pred = rec['pred']
        c = ARCH_COLOR.get(tag, None)
        for j in range(7):
            axes[j].plot(t, pred[:, 0, j], lw=1.0, color=c, alpha=0.9, label=ARCH_LABEL.get(tag, tag))
    for j, lbl in enumerate(labels):
        axes[j].set_ylabel(lbl, fontsize=10)
        axes[j].grid(alpha=0.25, zorder=1)
        for b in ep_bounds[1:-1]:
            axes[j].axvline(b, color='#c0392b', linestyle='--', linewidth=1.0, zorder=2)
    for e in range(len(ep_bounds) - 1):
        axes[0].text((ep_bounds[e] + ep_bounds[e + 1]) / 2, axes[0].get_ylim()[1], f'val episode {e + 1}', ha='center', va='bottom', fontsize=10, color='#444', fontweight='bold')
    axes[0].legend(loc='upper right', ncol=5, fontsize=8)
    axes[-1].set_xlabel('window index (1 control step per window; 3 held-out episodes)', fontsize=10)
    fig.suptitle('20/3 val: predicted vs GT (first action per horizon window)', fontsize=12, y=0.995)
    plt.tight_layout()
    for p in (out_path, out_path.with_suffix('.pdf')):
        plt.savefig(p, dpi=140, bbox_inches='tight')
    plt.close(fig)

def plot_xyz_3d(records, ep_bounds, out_path, hi_tags):
    n_ep = len(ep_bounds) - 1
    fig = plt.figure(figsize=(5.2 * n_ep, 5.0))
    any_tag = next(iter(records))
    gt_all = records[any_tag]['gt'][:, 0, :3]
    for e in range(n_ep):
        a, b = (ep_bounds[e], ep_bounds[e + 1])
        ax = fig.add_subplot(1, n_ep, e + 1, projection='3d')
        gt = gt_all[a:b]
        ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], color='black', lw=2.2, alpha=0.85, label='GT')
        ax.scatter(*gt[0], s=90, c='lime', edgecolor='black', linewidth=1.3, label='start', zorder=10)
        ax.scatter(*gt[-1], s=90, c='red', edgecolor='black', linewidth=1.3, marker='X', label='end', zorder=10)
        for tag in hi_tags:
            if tag not in records:
                continue
            p = records[tag]['pred'][a:b, 0, :3]
            ax.plot(p[:, 0], p[:, 1], p[:, 2], color=ARCH_COLOR.get(tag), lw=1.4, alpha=0.9, linestyle='--', label=ARCH_LABEL.get(tag, tag))
        rx, ry, rz = (np.ptp(gt[:, 0]), np.ptp(gt[:, 1]), np.ptp(gt[:, 2]))
        mx = max(rx, ry, rz, 1e-06)
        try:
            ax.set_box_aspect((rx / mx, ry / mx, rz / mx))
        except Exception:
            pass
        ax.view_init(elev=22, azim=-65)
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Y (m)', fontsize=8)
        ax.set_zlabel('Z (m)', fontsize=8)
        ax.tick_params(labelsize=6)
        ax.set_title(f'val episode {e + 1}', fontsize=10)
        if e == 0:
            ax.legend(loc='upper left', fontsize=7.5, framealpha=0.92)
    fig.suptitle('EE trajectory on 3 held-out val episodes — GT (solid) vs predicted (dashed)', fontsize=11)
    plt.tight_layout()
    for p in (out_path, out_path.with_suffix('.pdf')):
        plt.savefig(p, dpi=140, bbox_inches='tight')
    plt.close(fig)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', default=','.join(ARCH_LABEL.keys()), help='comma-separated FULL run-dir names under training_runs/')
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = {}
    for tag in args.runs.split(','):
        run_dir = RUNS_DIR / tag
        if not run_dir.exists():
            print(f'  skip {tag}: dir missing')
            continue
        print(f'\n=== {tag} ===')
        t0 = time.time()
        cfg, dataset, policy, ckpt = load_policy(run_dir, args.device)
        print(f'  loaded {ckpt.name}, ds size {len(dataset)}')
        pred, gt = receding_horizon_rollout(cfg, dataset, policy, args.device)
        mse = float(((pred - gt) ** 2).mean())
        records[tag] = {'pred': pred, 'gt': gt, 'mse': mse}
        print(f'  windows={pred.shape[0]} horizon={pred.shape[1]} dt={time.time() - t0:.1f}s mse={mse:.5g}')
        del policy
        torch.cuda.empty_cache()
    if records:
        any_tag = next(iter(records))
        ep_bounds = episode_window_bounds(VAL_ZARR, records[any_tag]['gt'].shape[0])
        print(f'\nepisode window bounds: {ep_bounds}  (=> {len(ep_bounds) - 1} episodes)')
        plot_per_axis(records, ep_bounds, OUT_DIR / '14_rollout_pred_vs_gt_per_axis.png')
        hi = [t for t in ('M3_A_vim_p1_20p3_20260530', 'M3_dp3_baseline_20p3_20260530') if t in records]
        plot_xyz_3d(records, ep_bounds, OUT_DIR / '14_rollout_pred_vs_gt_3d.png', hi or list(records))
        print(f'Saved 14_rollout_*.{{png,pdf}} to {OUT_DIR}')
        for tag, rec in records.items():
            print(f"  {ARCH_LABEL.get(tag, tag):22s} mse={rec['mse']:.5g}")
if __name__ == '__main__':
    main()
