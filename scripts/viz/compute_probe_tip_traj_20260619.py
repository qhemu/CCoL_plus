import sys
import os
import json
from pathlib import Path
import numpy as np
import torch
import dill
import hydra
import yaml
from PIL import Image
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
CALIB = '/path/to/calibration_results/calibration_results0428.yaml'
OUT = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_data')
NPZ_TIP = OUT / '65_traj_probetip_arrays.npz'
EP0_WIN = 242
FX, FY, CX, CY = (608.646179, 609.158203, 325.76593, 240.067123)
DEPTH_SCALE = 0.001
WORK_SPACE = [[-0.17, 0.21], [-0.03, 0.268], [0.48, 0.95]]
DEMO_DIR = '/path/to/carotid_data/carotid/data/20260509_154121_ok_qxx'
METHODS = [('M3_dp3_us_20p3_20260530', 'DP3+US'), ('M3_flowpolicy_20p3_20260530', 'FlowPolicy+US'), ('M3_A_vim_p1_20p3_20260530', 'CCoL (ours)')]
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))

def load_T_cam_base():
    c = yaml.safe_load(open(CALIB))
    return np.linalg.inv(np.array(c['T_base_cam']['matrix'], dtype=np.float64))

def transform(pts, T):
    h = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    return (T @ h.T).T[:, :3]

def probe_z_from_quat_wxyz(q):
    w, x, y, z = (q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    pz = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    return pz / (np.linalg.norm(pz, axis=-1, keepdims=True) + 1e-09)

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

def rollout7(cfg, ds, pol, device, n_max):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    n_obs = cfg.n_obs_steps
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    pred, gt = ([], [])
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            r = pol.predict_action(obs)
            pred.append(r['action_pred'][0, 0, :7].cpu().numpy())
            gt.append(batch['action'][0, 0, :7].cpu().numpy())
            if len(pred) >= n_max:
                break
    return (np.array(pred), np.array(gt))

def load_skin_cam():
    keys = sorted((int(k) for k in json.load(open(DEMO_DIR + '/data.json')).keys()))
    fk = keys[len(keys) // 2]
    dt = f'{DEMO_DIR}/depth/{fk}.txt'
    depth = np.loadtxt(dt) if os.path.exists(dt) else np.array(Image.open(f'{DEMO_DIR}/depth/{fk}.png')).astype(float)
    rgb = np.array(Image.open(f'{DEMO_DIR}/rgb/{fk}.png'))
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth * DEPTH_SCALE
    m0 = z > 0
    x = (u - CX) * z / FX
    y = (v - CY) * z / FY
    xyz = np.stack([x[m0], y[m0], z[m0]], -1)
    c = rgb[m0] / 255.0
    m = (xyz[:, 0] > WORK_SPACE[0][0]) & (xyz[:, 0] < WORK_SPACE[0][1]) & (xyz[:, 1] > WORK_SPACE[1][0]) & (xyz[:, 1] < WORK_SPACE[1][1]) & (xyz[:, 2] > WORK_SPACE[2][0]) & (xyz[:, 2] < WORK_SPACE[2][1])
    xyz, c = (xyz[m], c[m])
    r, g, b = (c[:, 0], c[:, 1], c[:, 2])
    skin = (r > 0.45) & (r > b + 0.08) & (g >= b) & ~((r > 0.78) & (g > 0.78) & (b > 0.78))
    return xyz[skin]

def nearest_mean(tip, skin):
    try:
        from scipy.spatial import cKDTree
        return cKDTree(skin).query(tip)[0].mean()
    except Exception:
        s = skin[np.random.RandomState(0).choice(len(skin), min(4000, len(skin)), replace=False)]
        return np.sqrt(((tip[:, None, :] - s[None]) ** 2).sum(-1).min(1)).mean()

def fit_L(gt7, T_cb, skin):
    xyz, pz = (gt7[:, :3], probe_z_from_quat_wxyz(gt7[:, 3:7]))
    best = (1000000000.0, 0.0)
    for L in np.linspace(-0.3, 0.3, 121):
        m = nearest_mean(transform(xyz + L * pz, T_cb), skin)
        if m < best[0]:
            best = (m, L)
    return best

def main():
    device = 'cuda:0'
    T_cb = load_T_cam_base()
    skin = load_skin_cam()
    print('skin pts:', len(skin), flush=True)
    pred7s, gt7 = ({}, None)
    for tag, lbl in METHODS:
        print(f'[{lbl}] rollout7 ...', flush=True)
        cfg, ds, pol = load_policy(RUNS_DIR / tag, device)
        p7, g7 = rollout7(cfg, ds, pol, device, EP0_WIN)
        pred7s[tag] = p7
        gt7 = g7
        del pol
        torch.cuda.empty_cache()
    dist, L = fit_L(gt7, T_cb, skin)
    print(f'fitted probe length L = {L * 100:.2f} cm  (GT tip->skin mean = {dist * 100:.2f} cm)', flush=True)
    save = {'L': np.array(L)}
    pz_gt = probe_z_from_quat_wxyz(gt7[:, 3:7])
    save['gt_cam'] = transform(gt7[:, :3] + L * pz_gt, T_cb)
    save['gt_cam_ee'] = transform(gt7[:, :3], T_cb)
    for tag, lbl in METHODS:
        p7 = pred7s[tag]
        pz = probe_z_from_quat_wxyz(p7[:, 3:7])
        save[tag] = transform(p7[:, :3] + L * pz, T_cb)
        save[tag + '_ee'] = transform(p7[:, :3], T_cb)
        d_tip = nearest_mean(save[tag], skin) * 100
        print(f'  {lbl}: tip->skin mean = {d_tip:.2f} cm', flush=True)
    np.savez(NPZ_TIP, **save)
    print('saved', NPZ_TIP, flush=True)
if __name__ == '__main__':
    main()
