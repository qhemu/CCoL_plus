import sys
import os
from pathlib import Path
import numpy as np
import torch
import dill
import hydra
import yaml
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
CALIB = '/path/to/calibration_results/calibration_results0428.yaml'
NPZ = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_data/65_traj_arrays.npz')
EP0_WIN = 242
NEW = ['M3_abl_noCSA_20p3_20260530', 'M3_abl_noODE_20p3_20260530', 'M3_abl_discPen_20p3_20260530']
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))

def load_T_cam_base():
    c = yaml.safe_load(open(CALIB))
    return np.linalg.inv(np.array(c['T_base_cam']['matrix'], dtype=np.float64))

def transform(pts, T):
    h = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    return (T @ h.T).T[:, :3]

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
    pred = []
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            r = pol.predict_action(obs)
            pred.append(r['action_pred'][0, 0, :3].cpu().numpy())
            if len(pred) >= n_max:
                break
    return np.array(pred)

def main():
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required to extract the ViM trajectory cache.')
    device = 'cuda:0'
    print(f'using device: {device}', flush=True)
    T_cb = load_T_cam_base()
    cache = dict(np.load(NPZ))
    for tag in NEW:
        if tag in cache:
            print(f'[{tag}] already cached, skip')
            continue
        print(f'[{tag}] rollout ...', flush=True)
        cfg, ds, pol = load_policy(RUNS_DIR / tag, device)
        pred = rollout(cfg, ds, pol, device, EP0_WIN)
        cache[tag] = transform(pred, T_cb)
        del pol
        torch.cuda.empty_cache()
        print(f'[{tag}] done, {len(pred)} steps', flush=True)
    np.savez(NPZ, **cache)
    print('saved', NPZ, 'keys:', list(cache.keys()), flush=True)
if __name__ == '__main__':
    main()
