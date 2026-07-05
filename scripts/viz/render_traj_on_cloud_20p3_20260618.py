import sys
import os
from pathlib import Path
import numpy as np
import torch
import dill
import hydra
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
CALIB = '/path/to/calibration_results/calibration_results0428.yaml'
OUT = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_data')
NPZ = OUT / '65_traj_arrays.npz'
EP0_END = 249
EP0_WIN = 242
CLOUD_STRIDE = 4
ELEV, AZIM = (18.0, -72.0)
TRAJ_OFFSET_CM = (0.0, 0.0, 0.0)
METHODS = [('M3_dp3_us_20p3_20260530', 'DP3+US', '#d62728'), ('M3_flowpolicy_20p3_20260530', 'FlowPolicy+US', '#9467bd'), ('M3_A_vim_p1_20p3_20260530', 'CCoL (ours)', '#1a9e3b')]
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))
import zarr

def load_T_cam_base():
    c = yaml.safe_load(open(CALIB))
    return np.linalg.inv(np.array(c['T_base_cam']['matrix'], dtype=np.float64))

def transform(pts, T):
    h = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    return (T @ h.T).T[:, :3]

def to_viz(pts):
    return np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], axis=1)

def load_policy(run_dir, device):
    from train import TrainDP3Workspace
    ck = max((run_dir / 'checkpoints').glob('epoch=*.ckpt'), key=lambda p: p.stat().st_mtime)
    pl = torch.load(ck, map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = pl['cfg']
    cfg.training.device = device
    cfg.dataloader.num_workers = 0
    cfg.task.dataset.zarr_path = VAL_ZARR
    cfg.task.dataset.val_ratio = 0.0
    ws = TrainDP3Workspace(cfg, output_dir=str(run_dir))
    ws.load_payload(pl, exclude_keys=None, include_keys=None)
    ds = hydra.utils.instantiate(cfg.task.dataset)
    pol = ws.ema_model if cfg.training.use_ema else ws.model
    pol.set_normalizer(ds.get_normalizer())
    pol.eval()
    pol.to(device)
    return (cfg, ds, pol)

def rollout(cfg, ds, pol, device, n_max):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    n_obs = cfg.n_obs_steps
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    pred, gt = ([], [])
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            r = pol.predict_action(obs)
            pred.append(r['action_pred'][0, 0, :3].cpu().numpy())
            gt.append(batch['action'][0, 0, :3].cpu().numpy())
            if len(pred) >= n_max:
                break
    return (np.array(pred), np.array(gt))

def compute():
    device = 'cuda:0'
    T_cb = load_T_cam_base()
    out = {}
    gt_xyz = None
    for tag, lbl, _ in METHODS:
        print(f'[{lbl}] rollout (ep0) ...', flush=True)
        cfg, ds, pol = load_policy(RUNS_DIR / tag, device)
        pred, gt = rollout(cfg, ds, pol, device, EP0_WIN)
        out[tag] = transform(pred, T_cb)
        gt_xyz = gt
        del pol
        torch.cuda.empty_cache()
    out['gt_cam'] = transform(gt_xyz, T_cb)
    np.savez(NPZ, **out)
    return out

def main():
    if not NPZ.exists():
        compute()
    data = np.load(NPZ)
    T_cb = load_T_cam_base()
    T_bc = np.linalg.inv(T_cb)
    gt_base = transform(data['gt_cam'], T_bc)
    preds_base = {tag: transform(data[tag], T_bc) for tag, _, _ in METHODS}
    z = zarr.open(VAL_ZARR, 'r')
    pcrgb = z['data/point_cloud'][0:EP0_END:CLOUD_STRIDE, :, :]
    pc = pcrgb[..., :3].reshape(-1, 3)
    rgb = pcrgb[..., 3:6].reshape(-1, 3).astype(np.float32)
    rgb = np.clip(rgb / (255.0 if rgb.max() > 1.5 else 1.0), 0, 1)
    pcv = to_viz(pc)
    off = np.array(TRAJ_OFFSET_CM, dtype=np.float64) / 100.0
    gtv = to_viz(gt_base + off)
    predsv = {tag: to_viz(preds_base[tag] + off) for tag, _, _ in METHODS}
    rng = pcv.max(0) - pcv.min(0)
    fig = plt.figure(figsize=(6.2 * len(METHODS), 6.4))
    for i, (tag, lbl, color) in enumerate(METHODS):
        ax = fig.add_subplot(1, len(METHODS), i + 1, projection='3d')
        ax.scatter(pcv[:, 0], pcv[:, 1], pcv[:, 2], c=rgb, s=2.5, alpha=0.45, linewidths=0, depthshade=True)
        ax.plot(gtv[:, 0], gtv[:, 1], gtv[:, 2], color='black', lw=2.0, alpha=0.8, label='GT path')
        p = predsv[tag]
        ax.plot(p[:, 0], p[:, 1], p[:, 2], color=color, lw=3.0, alpha=0.98, label=lbl + ' pred')
        ax.scatter([p[0, 0]], [p[0, 1]], [p[0, 2]], s=70, c='lime', edgecolor='k', lw=1.2, label='start')
        ax.scatter([p[-1, 0]], [p[-1, 1]], [p[-1, 2]], s=70, c=color, edgecolor='k', lw=1.2, marker='X', label='end')
        ax.view_init(elev=ELEV, azim=AZIM)
        try:
            ax.set_box_aspect(tuple(rng))
        except Exception:
            pass
        ax.set_title(lbl, fontsize=13, fontweight='bold', color=color, pad=0)
        ax.set_xlabel('x (m)', fontsize=8)
        ax.set_ylabel('z=depth (m)', fontsize=8)
        ax.set_zlabel('-y=up (m)', fontsize=8)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=8, loc='upper left')
    fig.suptitle(f'Predicted EE trajectory on the RGB cloud (3D) — val ep0 (0509) · view(elev={ELEV}, azim={AZIM}) · offset={TRAJ_OFFSET_CM} cm', fontsize=12.5, fontweight='bold', y=1.0)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    pth = OUT / '65_traj_on_cloud_20p3.png'
    fig.savefig(pth, dpi=150, bbox_inches='tight')
    print('saved', pth)
if __name__ == '__main__':
    main()
