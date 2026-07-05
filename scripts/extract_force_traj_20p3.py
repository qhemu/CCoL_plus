import sys, os
from pathlib import Path
import numpy as np, torch
SCR = '/path/to/CCoL_plus/scripts'
PROJ = '/path/to/CCoL_plus/carotid_3da'
VAL = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
DEV = 'cuda:0'
RUNS = {'full': 'M3_A_vim_p1_20p3_20260530', 'F1': 'M3_abl_forceWrench_20p3_20260530'}
os.chdir(PROJ)
sys.path.insert(0, PROJ)
sys.path.insert(0, SCR)
import importlib
ev = importlib.import_module('eval_extended_metrics_23demo_20260520')
ev.VAL_ZARR = VAL
from diffusion_policy_3d.common.pytorch_util import dict_apply
out, gt_saved = ({}, None)
for tag, name in RUNS.items():
    print(f'=== {tag}: {name} ===', flush=True)
    cfg, dataset, policy = ev.load_policy(Path(SCR) / 'training_runs' / name, DEV)
    n_obs = cfg.n_obs_steps
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(16, len(dataset)), shuffle=False, num_workers=0)
    pred0, gt0, pspeed = ([], [], [])
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(DEV))
            obs = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            pr = policy.predict_action(obs)['action_pred']
            gt = batch['action']
            pred0.append(pr[:, 0, :3].cpu().numpy())
            gt0.append(gt[:, 0, :3].cpu().numpy())
            pspeed.append((pr[:, 1:, :3] - pr[:, :-1, :3]).norm(dim=-1).mean(1).cpu().numpy())
    out[tag] = np.concatenate(pred0)
    out[tag + '_speed'] = np.concatenate(pspeed)
    if gt_saved is None:
        gt_saved = np.concatenate(gt0)
    del policy
    torch.cuda.empty_cache()
out['gt'] = gt_saved
out['win_ends'] = np.array([242, 466, 709])
np.savez('/tmp/force_traj_20p3.npz', **out)
print('saved /tmp/force_traj_20p3.npz', {k: np.asarray(v).shape for k, v in out.items()})
