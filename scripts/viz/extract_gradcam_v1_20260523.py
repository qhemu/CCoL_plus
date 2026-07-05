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
PHASE_BOUNDARIES = [(0, 80, 'locate'), (80, 170, 'slide'), (170, 250, 'rotate')]
FRAME_INDICES = [40, 125, 210]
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

def get_capabilities(obs_encoder) -> dict:
    return {'has_us': getattr(obs_encoder, 'use_us_img', False), 'has_lang': getattr(obs_encoder, 'use_language', False), 'has_csa': getattr(obs_encoder, 'use_cross_attn', False), 'us_in_fusion': getattr(obs_encoder, 'use_us_in_fusion', False)}

def build_single_obs(batch_obs: dict, n_obs: int, device: str) -> dict:
    out = {}
    for k, v in batch_obs.items():
        v_last = v[:, n_obs - 1] if v.shape[1] >= n_obs else v[:, -1]
        out[k] = v_last.detach().clone().to(device)
    return out

def compute_input_grad(obs_encoder, obs_in: dict, grad_keys: list[str]) -> dict[str, torch.Tensor]:
    for p in obs_encoder.parameters():
        p.requires_grad = False
    grad_inputs = {}
    for k in grad_keys:
        v = obs_in[k].detach().clone().requires_grad_(True)
        obs_in[k] = v
        grad_inputs[k] = v
    fused = obs_encoder(obs_in)
    scalar = (fused ** 2).sum()
    scalar.backward()
    return {k: v.grad.detach() for k, v in grad_inputs.items()}

def hook_csa(cross_attn_module):
    cap = {'b2g': [], 'g2b': []}

    def make_hook(name):

        def hook(module, inputs, output):
            cap[name].append(output[1].detach().cpu())
        return hook
    handles = []
    if hasattr(cross_attn_module, 'cross_attn_b2g'):
        handles.append(cross_attn_module.cross_attn_b2g.register_forward_hook(make_hook('b2g')))
    if hasattr(cross_attn_module, 'cross_attn_g2b'):
        handles.append(cross_attn_module.cross_attn_g2b.register_forward_hook(make_hook('g2b')))
    return (cap, handles)

def remove_hooks(handles):
    for h in handles:
        h.remove()

def modality_contribution(obs_encoder, obs_in: dict, modalities: list[str]) -> dict[str, float]:
    contrib = {}
    with torch.no_grad():
        obs_in_full = {k: v.detach() for k, v in obs_in.items()}
        F_full = obs_encoder(obs_in_full)
        f_norm = F_full.norm().item() + 1e-08
        for mod in modalities:
            obs_ablated = {k: v.detach().clone() for k, v in obs_in.items()}
            saved_cls = None
            if mod == 'lang':
                lang_enc = obs_encoder.lang_encoder
                saved_cls = lang_enc._cached_cls.clone()
                lang_enc._cached_cls = torch.zeros_like(saved_cls)
            elif mod in obs_ablated:
                obs_ablated[mod] = torch.zeros_like(obs_ablated[mod])
            else:
                continue
            try:
                F_abl = obs_encoder(obs_ablated)
                contrib[mod] = float((F_full - F_abl).norm().item() / f_norm)
            finally:
                if mod == 'lang' and saved_cls is not None:
                    obs_encoder.lang_encoder._cached_cls = saved_cls
    return contrib

def process_arch(run_name: str, device: str) -> dict:
    run_dir = RUNS_DIR / run_name
    print(f'\n[arch] {run_name}')
    cfg, dataset, policy, ckpt = load_policy(run_dir, device)
    obs_encoder = policy.obs_encoder
    caps = get_capabilities(obs_encoder)
    n_obs = cfg.n_obs_steps
    print(f'  caps={caps}  n_obs={n_obs}  ckpt={ckpt.name}')
    if caps['has_lang'] and obs_encoder.lang_encoder._cached_cls is None:
        obs_encoder.lang_encoder.encode_text(obs_encoder.language_instruction, device=device)
        print(f'  [lang] cached CLS for {obs_encoder.language_instruction!r}')
    modality_keys = ['point_cloud', 'agent_pose']
    if caps['has_us']:
        modality_keys.append('us_img')
    if caps['has_lang']:
        modality_keys.append('lang')
    out = {'arch': run_name, 'ckpt': str(ckpt), 'caps': caps, 'n_obs': n_obs, 'frames': FRAME_INDICES, 'modality_keys': modality_keys, 'pc': np.zeros((len(FRAME_INDICES), 1024), dtype=np.float32), 'us': np.zeros((len(FRAME_INDICES), 224, 224), dtype=np.float32) if caps['has_us'] else None, 'csa_b2g': [], 'csa_g2b': [], 'mc': []}
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    print(f'  dataset windows: {len(loader)}; selecting frames {FRAME_INDICES}')
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    frame_set = set(FRAME_INDICES)
    found = 0
    t0 = time.time()
    for w_idx, batch in enumerate(loader):
        if w_idx not in frame_set:
            continue
        slot = FRAME_INDICES.index(w_idx)
        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
        obs_in = build_single_obs(batch['obs'], n_obs, device)
        grad_keys = ['point_cloud'] + (['us_img'] if caps['has_us'] else [])
        grads = compute_input_grad(obs_encoder, obs_in, grad_keys)
        with torch.no_grad():
            pc_g = grads['point_cloud']
            out['pc'][slot] = pc_g.norm(dim=-1)[0].cpu().numpy()
            if caps['has_us']:
                us_g = grads['us_img']
                out['us'][slot] = us_g.abs().mean(dim=1)[0].cpu().numpy()
        if caps['has_csa']:
            obs_in_eval = build_single_obs(batch['obs'], n_obs, device)
            cross_attn_mod = obs_encoder.cross_attn
            cap, handles = hook_csa(cross_attn_mod)
            with torch.no_grad():
                _ = obs_encoder(obs_in_eval)
            remove_hooks(handles)
            if cap['b2g']:
                w = cap['b2g'][-1][0].numpy()
                out['csa_b2g'].append(w)
            if cap['g2b']:
                w = cap['g2b'][-1][0].numpy()
                out['csa_g2b'].append(w)
        else:
            out['csa_b2g'].append(None)
            out['csa_g2b'].append(None)
        obs_in_mc = build_single_obs(batch['obs'], n_obs, device)
        contrib = modality_contribution(obs_encoder, obs_in_mc, modality_keys)
        out['mc'].append(contrib)
        found += 1
        if found >= len(FRAME_INDICES):
            break
    dt = time.time() - t0
    print(f'  done {found}/{len(FRAME_INDICES)} frames in {dt:.1f}s')
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--archs', nargs='*', default=ARCHS, help='subset of arch run dirs to process')
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_all = {'frames': FRAME_INDICES, 'phase_boundaries': PHASE_BOUNDARIES, 'val_zarr': VAL_ZARR, 'runs': {}}
    for run_name in args.archs:
        out = process_arch(run_name, args.device)
        short = run_name.replace('M3_23demo_', '').replace('_20260521', '')
        np.save(OUT_DIR / f'{short}_pc.npy', out['pc'])
        if out['us'] is not None:
            np.save(OUT_DIR / f'{short}_us.npy', out['us'])
        if out['caps']['has_csa']:
            b2g = np.stack(out['csa_b2g'], axis=0) if all((x is not None for x in out['csa_b2g'])) else None
            g2b = np.stack(out['csa_g2b'], axis=0) if all((x is not None for x in out['csa_g2b'])) else None
            if b2g is not None:
                np.save(OUT_DIR / f'{short}_csa_b2g.npy', b2g)
            if g2b is not None:
                np.save(OUT_DIR / f'{short}_csa_g2b.npy', g2b)
        with (OUT_DIR / f'{short}_mc.json').open('w') as f:
            json.dump(out['mc'], f, indent=2)
        meta_all['runs'][short] = {'ckpt': out['ckpt'], 'caps': out['caps'], 'n_obs': out['n_obs'], 'modality_keys': out['modality_keys']}
        del out
        torch.cuda.empty_cache()
    with (OUT_DIR / 'meta.json').open('w') as f:
        json.dump(meta_all, f, indent=2, default=str)
    print(f'\n[done] outputs in {OUT_DIR}')
if __name__ == '__main__':
    main()
