from __future__ import annotations
import argparse
import json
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
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_23demo_data/gradcam_csa')
ARCHS = ['M3_23demo_dp3_baseline_20260521', 'M3_23demo_dp3_us_20260521', 'M3_23demo_A_vim_p1_20260521', 'M3_23demo_B_resnet18_p1_20260521']
FRAME_INDICES = [40, 125, 210]
PHASE_BOUNDARIES = [(0, 80, 'locate'), (80, 170, 'slide'), (170, 250, 'rotate')]
DECIMATE_N = 128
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
    return (cfg, dataset, policy, ckpt_path)

def get_capabilities(obs_encoder):
    return {'has_us': getattr(obs_encoder, 'use_us_img', False), 'has_lang': getattr(obs_encoder, 'use_language', False), 'has_csa': getattr(obs_encoder, 'use_cross_attn', False), 'us_in_fusion': getattr(obs_encoder, 'use_us_in_fusion', False), 'us_backbone': getattr(obs_encoder.us_encoder, 'backbone_name', '?') if hasattr(obs_encoder, 'us_encoder') and obs_encoder.us_encoder is not None else None}

def decimate_pc(pc: torch.Tensor, n_keep: int, seed: int) -> torch.Tensor:
    B, T, N, C = pc.shape
    g = torch.Generator(device=pc.device).manual_seed(seed)
    idx = torch.randperm(N, generator=g, device=pc.device)[:n_keep]
    sampled = pc[:, :, idx, :]
    n_reps = (N + n_keep - 1) // n_keep
    tiled = sampled.repeat(1, 1, n_reps, 1)[:, :, :N, :]
    return tiled

def predict_horizon_unnormalised(policy, batch, device, n_obs, decimate=False):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
    obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
    if decimate:
        obs_dict = dict(obs_dict)
        obs_dict['point_cloud'] = decimate_pc(obs_dict['point_cloud'], DECIMATE_N, seed=42 + int(batch.get('idx', torch.tensor(0)).item() if isinstance(batch.get('idx', None), torch.Tensor) else 42))
    with torch.no_grad():
        result = policy.predict_action(obs_dict)
    action = result['action']
    return action[0].cpu().numpy()

def collect_us_attribution(obs_encoder, obs_in, caps):
    us_enc = obs_encoder.us_encoder
    name = caps['us_backbone']
    if name == 'resnet18':
        captured = {}

        def hook(_module, _inputs, output):
            output.retain_grad()
            captured['feat'] = output
        h = us_enc.backbone.register_forward_hook(hook)
        try:
            us_img = obs_in['us_img'].detach().clone().requires_grad_(True)
            obs_loc = {**obs_in, 'us_img': us_img}
            fused = obs_encoder(obs_loc)
            scalar = (fused ** 2).sum()
            scalar.backward()
            feat_map = captured['feat']
            grad = feat_map.grad
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = (weights * feat_map.detach()).sum(dim=1)
            cam = torch.relu(cam)
            return cam[0].detach().cpu().numpy()
        finally:
            h.remove()
    elif name and name.startswith('vim'):
        captured = {}

        def hook(_module, _inputs, output):
            captured['hidden'] = output[0] if isinstance(output, tuple) else output
        last_layer = us_enc.backbone.layers[-1]
        h = last_layer.register_forward_hook(hook)
        try:
            with torch.no_grad():
                _ = obs_encoder(obs_in)
            hidden = captured.get('hidden')
            if hidden is None or hidden.dim() != 3:
                print(f'  [warn] ViM hidden_states unexpected shape: {(None if hidden is None else hidden.shape)}')
                return None
            feat = hidden[0]
            M = feat.shape[0]
            n_patch = M - 1
            cls_pos = n_patch // 2
            if cls_pos < M:
                patch_feat = torch.cat([feat[:cls_pos], feat[cls_pos + 1:]], dim=0)
            else:
                patch_feat = feat
            norm = patch_feat.norm(dim=-1).cpu().numpy()
            side = int(round(np.sqrt(patch_feat.shape[0])))
            if side * side != patch_feat.shape[0]:
                print(f'  [warn] ViM patch count {patch_feat.shape[0]} not a square; truncating to {side * side}')
                norm = norm[:side * side]
            return norm.reshape(side, side)
        finally:
            h.remove()
    else:
        return None

def process_arch(run_name: str, device: str) -> dict:
    print(f'\n[arch] {run_name}')
    run_dir = RUNS_DIR / run_name
    cfg, dataset, policy, ckpt = load_policy(run_dir, device)
    obs_encoder = policy.obs_encoder
    caps = get_capabilities(obs_encoder)
    n_obs = cfg.n_obs_steps
    print(f'  caps={caps}  n_obs={n_obs}  ckpt={ckpt.name}')
    if caps['has_lang'] and obs_encoder.lang_encoder._cached_cls is None:
        obs_encoder.lang_encoder.encode_text(obs_encoder.language_instruction, device=device)
        print(f'  [lang] cached CLS for {obs_encoder.language_instruction!r}')
    out = {'arch': run_name, 'ckpt': str(ckpt), 'caps': caps, 'n_obs': n_obs, 'frames': FRAME_INDICES, 'pred_clean': [], 'pred_deg': [], 'gt_action': [], 'us_attr': []}
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    print(f'  windows={len(loader)}; frames={FRAME_INDICES}')
    frame_set = set(FRAME_INDICES)
    found = 0
    t0 = time.time()
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    for w_idx, batch in enumerate(loader):
        if w_idx not in frame_set:
            continue
        batch_dev = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
        obs_dict = {k: v[:, :n_obs] for k, v in batch_dev['obs'].items()}
        with torch.no_grad():
            r_clean = policy.predict_action(obs_dict)
        a_clean = r_clean['action'][0].cpu().numpy()
        obs_dict_deg = dict(obs_dict)
        obs_dict_deg['point_cloud'] = decimate_pc(obs_dict['point_cloud'], DECIMATE_N, seed=1000 + w_idx)
        with torch.no_grad():
            r_deg = policy.predict_action(obs_dict_deg)
        a_deg = r_deg['action'][0].cpu().numpy()
        gt_action = batch_dev['action'][0].cpu().numpy()
        us_attr = None
        if caps['has_us']:
            from diffusion_policy_3d.common.pytorch_util import dict_apply
            obs_in = {}
            for k, v in obs_dict.items():
                obs_in[k] = v[:, n_obs - 1].detach().clone()
            us_attr = collect_us_attribution(obs_encoder, obs_in, caps)
        out['pred_clean'].append(a_clean[:, :7])
        out['pred_deg'].append(a_deg[:, :7])
        out['gt_action'].append(gt_action[:, :7])
        out['us_attr'].append(us_attr)
        found += 1
        if found >= len(FRAME_INDICES):
            break
    dt = time.time() - t0
    print(f"  done {found}/{len(FRAME_INDICES)} frames in {dt:.1f}s   clean[0]={out['pred_clean'][0][0, :3]}  deg[0]={out['pred_deg'][0][0, :3]}")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--archs', nargs='*', default=ARCHS)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {'frames': FRAME_INDICES, 'phase_boundaries': PHASE_BOUNDARIES, 'val_zarr': VAL_ZARR, 'decimate_n': DECIMATE_N, 'runs': {}}
    for run_name in args.archs:
        out = process_arch(run_name, args.device)
        short = run_name.replace('M3_23demo_', '').replace('_20260521', '')
        np.save(OUT_DIR / f'{short}_pred_clean.npy', np.stack(out['pred_clean'], 0))
        np.save(OUT_DIR / f'{short}_pred_deg.npy', np.stack(out['pred_deg'], 0))
        np.save(OUT_DIR / f'{short}_gt_action.npy', np.stack(out['gt_action'], 0))
        if any((u is not None for u in out['us_attr'])):
            np.save(OUT_DIR / f'{short}_us_attr.npy', np.stack([u for u in out['us_attr'] if u is not None], 0))
        meta['runs'][short] = {'ckpt': out['ckpt'], 'caps': out['caps'], 'n_obs': out['n_obs'], 'pred_shape': np.stack(out['pred_clean'], 0).shape, 'us_attr_shape': np.stack([u for u in out['us_attr'] if u is not None], 0).shape if any((u is not None for u in out['us_attr'])) else None}
        del out
        torch.cuda.empty_cache()
    with (OUT_DIR / 'traj_meta.json').open('w') as f:
        json.dump(meta, f, indent=2, default=str)
    print(f'\n[done] outputs in {OUT_DIR}')
if __name__ == '__main__':
    main()
