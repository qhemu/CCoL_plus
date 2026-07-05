import sys
import os
from pathlib import Path
import numpy as np
import torch
import dill
import hydra
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
CCA_VAL_ZARR = '/path/to/CCoL_plus/scripts/cca_label/inference_output/cca_masks_val_20p3.zarr'
OUT = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_data/20p3_imagemetrics_arrays.npz')
SUFFIX = '_20p3_20260530'
WANT = ['M3_dp3_baseline', 'M3_dp3_us', 'M3_flowpolicy', 'M3_A_vim_p1', 'M3_B_resnet18_p1', 'M3_abl_discPen', 'M3_abl_noCSA', 'M3_abl_noODE']
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))
import zarr

def find_runs():
    runs = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir() or not d.name.endswith(SUFFIX):
            continue
        tag = d.name.replace(SUFFIX, '')
        if tag not in WANT:
            continue
        if list((d / 'checkpoints').glob('epoch=*.ckpt')):
            runs.append((tag, d))
    return runs

def load_policy(run_dir, device):
    from train import TrainDP3Workspace
    ckpt = max((run_dir / 'checkpoints').glob('epoch=*.ckpt'), key=lambda p: p.stat().st_mtime)
    payload = torch.load(ckpt, map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    cfg.training.device = device
    cfg.dataloader.num_workers = 0
    cfg.task.dataset.zarr_path = VAL_ZARR
    cfg.task.dataset.val_ratio = 0.0
    ws = TrainDP3Workspace(cfg, output_dir=str(run_dir))
    ws.load_payload(payload, exclude_keys=None, include_keys=None)
    ds = hydra.utils.instantiate(cfg.task.dataset)
    pol = ws.ema_model if cfg.training.use_ema else ws.model
    pol.set_normalizer(ds.get_normalizer())
    pol.eval()
    pol.to(device)
    return (cfg, ds, pol)

def probe_z_from_quat_wxyz(q):
    w, x, y, z = (q[..., 0], q[..., 1], q[..., 2], q[..., 3])
    pz = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dim=-1)
    return pz / pz.norm(dim=-1, keepdim=True).clamp(min=1e-08)

def surface_pca_normal(pc):
    c = pc - pc.mean(dim=1, keepdim=True)
    cov = torch.einsum('bni,bnj->bij', c, c) / (pc.shape[1] - 1)
    _, evec = torch.linalg.eigh(cov)
    n = evec[..., 0]
    flip = (n[..., 2] < 0).float() * -2 + 1
    return n * flip.unsqueeze(-1)

def us_entropy_per_frame(us):
    g = us.astype(np.float32).mean(-1)
    ent = np.zeros(len(g), dtype=np.float64)
    for i in range(len(g)):
        h, _ = np.histogram(g[i], bins=64, range=(0, 255))
        p = h / max(h.sum(), 1)
        p = p[p > 0]
        ent[i] = -(p * np.log2(p)).sum()
    return ent

def main():
    device = 'cuda:0'
    val = zarr.open(VAL_ZARR, 'r')
    val_xyz = val['data/action'][:, :3].astype(np.float32)
    N = len(val_xyz)
    mask_px = zarr.open(CCA_VAL_ZARR, 'r')['data/mask_clean_px'][:N].astype(np.float32)
    print(f'computing US entropy for {N} frames ...')
    ent = us_entropy_per_frame(val['data/us_img'][:N])
    val_xyz_t = torch.from_numpy(val_xyz).to(device)
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    saved = {}
    for tag, run_dir in find_runs():
        print(f'[{tag}] loading + inferring ...')
        cfg, ds, pol = load_policy(run_dir, device)
        n_obs = cfg.n_obs_steps
        loader = torch.utils.data.DataLoader(ds, batch_size=min(cfg.dataloader.batch_size, len(ds)), shuffle=False, num_workers=0)
        theta_s, mask_s, ent_s = ([], [], [])
        with torch.no_grad():
            for batch in loader:
                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                obs = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
                pred = pol.predict_action(obs)['action_pred']
                xyz_p, q_p = (pred[..., :3], pred[..., 3:7])
                Hh = xyz_p.shape[1]
                pc = obs['point_cloud'][:, -1, :, :3]
                nsurf = surface_pca_normal(pc).unsqueeze(1).expand(-1, Hh, -1)
                cos = (probe_z_from_quat_wxyz(q_p) * nsurf).sum(-1).abs().clamp(max=1.0)
                theta_s.append(torch.rad2deg(torch.acos(cos)).flatten().cpu().numpy())
                nn = torch.cdist(xyz_p.reshape(-1, 3), val_xyz_t).argmin(-1).cpu().numpy()
                mask_s.append(mask_px[nn])
                ent_s.append(ent[nn])
        saved[f'{tag}__theta_perp_step_deg'] = np.concatenate(theta_s)
        saved[f'{tag}__mask_area_step_px'] = np.concatenate(mask_s)
        saved[f'{tag}__us_entropy_step_bits'] = np.concatenate(ent_s)
        print(f"[{tag}] done; theta_mean={saved[f'{tag}__theta_perp_step_deg'].mean():.2f} deg (expect ~30), mask_mean={saved[f'{tag}__mask_area_step_px'].mean():.0f}px, entropy_mean={saved[f'{tag}__us_entropy_step_bits'].mean():.2f}bits")
        del pol
        torch.cuda.empty_cache()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **saved)
    print('saved', OUT)
if __name__ == '__main__':
    main()
