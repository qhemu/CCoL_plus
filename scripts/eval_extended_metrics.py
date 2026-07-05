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
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
CCA_VAL_ZARR = '/path/to/CCoL_plus/scripts/cca_label/inference_output/cca_masks_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_23demo_data')
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))
DT_S = 0.007
MM_PER_PX_LATERAL = 0.205
MM_PER_PX_DEPTH = 0.179
IMG_HW = 224
IMG_CY = (IMG_HW - 1) / 2.0
IMG_CX = (IMG_HW - 1) / 2.0
COVERAGE_TUBE_M = 0.005

def find_runs(suffix: str):
    runs = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir() or d.name.startswith('smoke_'):
            continue
        if not d.name.endswith(suffix):
            continue
        ckpt_dir = d / 'checkpoints'
        if not ckpt_dir.exists():
            continue
        epoch_ckpts = list(ckpt_dir.glob('epoch=*.ckpt'))
        if not epoch_ckpts:
            continue
        max_ep = max((int(p.name.split('epoch=')[1].split('-')[0]) for p in epoch_ckpts))
        if max_ep < 300:
            print(f'[skip] {d.name}: only epoch={max_ep} ckpt — still training')
            continue
        runs.append((d.name.replace(suffix, ''), d))
    return runs

def load_policy(run_dir: Path, device: str):
    from train import TrainDP3Workspace
    ckpts = list((run_dir / 'checkpoints').glob('epoch=*.ckpt'))
    ckpt_path = max(ckpts, key=lambda p: p.stat().st_mtime)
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
    return (cfg, dataset, policy)

def quat_geodesic_deg(q_pred: torch.Tensor, q_gt: torch.Tensor) -> torch.Tensor:
    qp = q_pred / q_pred.norm(dim=-1, keepdim=True).clamp(min=1e-08)
    qg = q_gt / q_gt.norm(dim=-1, keepdim=True).clamp(min=1e-08)
    cos = (qp * qg).sum(dim=-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(cos))

def compute_jerk(xyz: torch.Tensor, dt: float) -> torch.Tensor:
    if xyz.shape[1] < 4:
        return torch.zeros(xyz.shape[0], device=xyz.device)
    j = xyz[:, 3:] - 3 * xyz[:, 2:-1] + 3 * xyz[:, 1:-2] - xyz[:, :-3]
    return j.norm(dim=-1).sum(dim=-1) / dt ** 3

def compute_smoothness_sim_style(xyz: torch.Tensor):
    if xyz.shape[1] < 3:
        zeros = torch.zeros(xyz.shape[0], device=xyz.device)
        return (zeros, zeros)
    v = xyz[:, 1:] - xyz[:, :-1]
    v_norm = v.norm(dim=-1)
    vel_fluct = v_norm.std(dim=-1)
    c = xyz[:, 2:] - 2 * xyz[:, 1:-1] + xyz[:, :-2]
    c_norm = c.norm(dim=-1)
    acc_fluct = c_norm.std(dim=-1)
    return (vel_fluct, acc_fluct)
SPARC_PAD_LEVEL = 4
SPARC_F_CUTOFF_HZ = 20.0
SPARC_AMP_THRESHOLD = 0.05

def compute_sparc_single(speed: np.ndarray, fs: float) -> float:
    if speed.size < 4 or not np.isfinite(speed).all():
        return 0.0
    s_max = float(speed.max())
    if s_max < 1e-12:
        return 0.0
    n_pad = int(2 ** (np.ceil(np.log2(speed.size)) + SPARC_PAD_LEVEL))
    spec = np.abs(np.fft.rfft(speed, n=n_pad))
    spec_max = float(spec.max())
    if spec_max < 1e-12:
        return 0.0
    spec_n = spec / spec_max
    freqs = np.fft.rfftfreq(n_pad, d=1.0 / fs)
    valid = (freqs <= SPARC_F_CUTOFF_HZ) & (spec_n >= SPARC_AMP_THRESHOLD)
    if not valid.any():
        return 0.0
    last = int(np.where(valid)[0][-1])
    if last < 2:
        return 0.0
    spec_sel = spec_n[:last + 1]
    f_cutoff = float(freqs[last])
    df_norm = float(freqs[1] - freqs[0]) / max(f_cutoff, 1e-12)
    d_spec = np.diff(spec_sel)
    return -float(np.sum(np.sqrt(df_norm ** 2 + d_spec ** 2)))

def compute_sparc(xyz: torch.Tensor, dt: float) -> torch.Tensor:
    if xyz.shape[1] < 4:
        return torch.zeros(xyz.shape[0], device=xyz.device)
    v = (xyz[:, 1:] - xyz[:, :-1]) / dt
    speed = v.norm(dim=-1).cpu().numpy()
    fs = 1.0 / dt
    out = np.empty(speed.shape[0], dtype=np.float32)
    for b in range(speed.shape[0]):
        out[b] = compute_sparc_single(speed[b], fs)
    return torch.from_numpy(out).to(xyz.device)

def compute_mean_speed(xyz: torch.Tensor, dt: float) -> torch.Tensor:
    if xyz.shape[1] < 2:
        return torch.zeros(xyz.shape[0], device=xyz.device)
    v = (xyz[:, 1:] - xyz[:, :-1]) / dt
    return v.norm(dim=-1).mean(dim=-1)
SPARC_COLLAPSE_SPEED_M_PER_S = 0.001

def build_cca_lookup(cca_frame_offset: int):
    val = zarr.open(VAL_ZARR, 'r')
    N_val = val['data/action'].shape[0]
    val_xyz = val['data/action'][:, :3].astype(np.float32)
    cca = zarr.open(CCA_VAL_ZARR, 'r')
    N_cca = cca['data/mask_clean'].shape[0]
    if N_cca - cca_frame_offset < N_val:
        raise ValueError(f'CCA frames ({N_cca}) − offset ({cca_frame_offset}) = {N_cca - cca_frame_offset} < val frames ({N_val}); cannot align.')
    masks = cca['data/mask_clean'][cca_frame_offset:cca_frame_offset + N_val]
    mask_px = cca['data/mask_clean_px'][cca_frame_offset:cca_frame_offset + N_val].astype(np.int64)
    qflag = cca['data/quality_flag'][cca_frame_offset:cca_frame_offset + N_val]
    rows = np.arange(masks.shape[1], dtype=np.float64)[None, :, None]
    cols = np.arange(masks.shape[2], dtype=np.float64)[None, None, :]
    safe_px = np.maximum(mask_px, 1)
    cy = (masks * rows).sum(axis=(1, 2)) / safe_px
    cx = (masks * cols).sum(axis=(1, 2)) / safe_px
    dy_mm = (cy - IMG_CY) * MM_PER_PX_DEPTH
    dx_mm = (cx - IMG_CX) * MM_PER_PX_LATERAL
    idf = np.sqrt(dy_mm ** 2 + dx_mm ** 2)
    idf[mask_px == 0] = np.nan
    cvr = qflag == 0
    return (idf, cvr, val_xyz)

def evaluate_extended(cfg, dataset, policy, device, idf_per_val_frame: np.ndarray, cvr_per_val_frame: np.ndarray, val_xyz: np.ndarray):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    n_obs = cfg.n_obs_steps
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(cfg.dataloader.batch_size, len(dataset)), shuffle=False, num_workers=0)
    gt_traj_list = []
    for batch in loader:
        gt_traj_list.append(batch['action'][..., :3].reshape(-1, 3).cpu())
    gt_traj = torch.cat(gt_traj_list, dim=0).to(device)
    val_xyz_t = torch.from_numpy(val_xyz).to(device)
    per_window_jerk = []
    per_window_vel_fluct = []
    per_window_acc_fluct = []
    pose_err_step = []
    rot_err_step = []
    min_dist_step = []
    idf_step = []
    cvr_step = []
    idf_per_window_std = []
    pred_xyz_all = []
    per_window_sparc = []
    per_window_mean_speed = []
    per_window_sparc_speed_aware = []
    per_window_jerk_gt = []
    per_window_mean_speed_gt = []
    per_window_speed_ratio = []
    per_window_jerk_ratio = []
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            pred = policy.predict_action(obs_dict)
            pred_action = pred['action_pred']
            gt_action = batch['action']
            xyz_p = pred_action[..., :3]
            xyz_g = gt_action[..., :3]
            q_p = pred_action[..., 3:7]
            q_g = gt_action[..., 3:7]
            jerk_pred_per_win = compute_jerk(xyz_p, DT_S)
            per_window_jerk.append(jerk_pred_per_win.cpu())
            vel_f, acc_f = compute_smoothness_sim_style(xyz_p)
            per_window_vel_fluct.append(vel_f.cpu())
            per_window_acc_fluct.append(acc_f.cpu())
            sparc_pred_per_win = compute_sparc(xyz_p, DT_S)
            ms_pred_per_win = compute_mean_speed(xyz_p, DT_S)
            per_window_sparc.append(sparc_pred_per_win.cpu())
            per_window_mean_speed.append(ms_pred_per_win.cpu())
            per_window_sparc_speed_aware.append((sparc_pred_per_win * ms_pred_per_win).cpu())
            jerk_gt_per_win = compute_jerk(xyz_g, DT_S)
            ms_gt_per_win = compute_mean_speed(xyz_g, DT_S)
            per_window_jerk_gt.append(jerk_gt_per_win.cpu())
            per_window_mean_speed_gt.append(ms_gt_per_win.cpu())
            per_window_speed_ratio.append((ms_pred_per_win / ms_gt_per_win.clamp(min=1e-06)).cpu())
            per_window_jerk_ratio.append((jerk_pred_per_win / jerk_gt_per_win.clamp(min=1.0)).cpu())
            err_xyz = (xyz_p - xyz_g).norm(dim=-1).flatten().cpu()
            pose_err_step.append(err_xyz)
            rot_err = quat_geodesic_deg(q_p, q_g).flatten().cpu()
            rot_err_step.append(rot_err)
            xyz_p_flat = xyz_p.reshape(-1, 3)
            d = torch.cdist(xyz_p_flat, gt_traj)
            min_d = d.min(dim=-1).values.cpu()
            min_dist_step.append(min_d)
            d_val = torch.cdist(xyz_p_flat, val_xyz_t)
            nn_val = d_val.argmin(dim=-1).cpu().numpy()
            idf_batch = idf_per_val_frame[nn_val]
            cvr_batch = cvr_per_val_frame[nn_val]
            idf_step.append(idf_batch)
            cvr_step.append(cvr_batch)
            pred_xyz_all.append(xyz_p_flat.cpu().numpy())
            B, H = xyz_p.shape[:2]
            idf_window = idf_batch.reshape(B, H)
            with np.errstate(invalid='ignore'):
                stds = np.array([np.nanstd(idf_window[b]) if np.isfinite(idf_window[b]).any() else np.nan for b in range(B)])
            idf_per_window_std.append(stds)
    pred_xyz_all = np.concatenate(pred_xyz_all, axis=0)
    val_xyz_np = val_xyz
    d_cov = np.linalg.norm(val_xyz_np[:, None, :] - pred_xyz_all[None, :, :], axis=-1)
    min_d_per_val = d_cov.min(axis=-1)
    coverage = float((min_d_per_val < COVERAGE_TUBE_M).mean())
    idf_all = np.concatenate(idf_step)
    cvr_all = np.concatenate(cvr_step)
    t_axis = np.arange(idf_all.shape[0], dtype=np.float64)
    mask_finite = np.isfinite(idf_all)
    if mask_finite.sum() >= 2:
        slope, _ = np.polyfit(t_axis[mask_finite], idf_all[mask_finite], 1)
        idf_drift = float(slope)
    else:
        idf_drift = float('nan')
    return {'jerk_per_window': torch.cat(per_window_jerk).numpy(), 'vel_fluct_per_window_m': torch.cat(per_window_vel_fluct).numpy(), 'acc_fluct_per_window_m': torch.cat(per_window_acc_fluct).numpy(), 'sparc_per_window': torch.cat(per_window_sparc).numpy(), 'mean_speed_per_window_m_per_s': torch.cat(per_window_mean_speed).numpy(), 'sparc_speed_aware_per_window': torch.cat(per_window_sparc_speed_aware).numpy(), 'jerk_gt_per_window': torch.cat(per_window_jerk_gt).numpy(), 'mean_speed_gt_per_window_m_per_s': torch.cat(per_window_mean_speed_gt).numpy(), 'speed_ratio_vs_gt_per_window': torch.cat(per_window_speed_ratio).numpy(), 'jerk_ratio_vs_gt_per_window': torch.cat(per_window_jerk_ratio).numpy(), 'pose_err_step_m': torch.cat(pose_err_step).numpy(), 'rot_err_step_deg': torch.cat(rot_err_step).numpy(), 'min_dist_to_gt_traj_step_m': torch.cat(min_dist_step).numpy(), 'idf_step_mm': idf_all, 'cvr_step': cvr_all, 'idf_per_window_std_mm': np.concatenate(idf_per_window_std), 'idf_drift_mm_per_step': np.array([idf_drift]), 'coverage_at_5mm': np.array([coverage])}

def summarize(tag: str, data: dict) -> dict:
    idf = data['idf_step_mm']
    cvr = data['cvr_step']
    idf_window_std = data['idf_per_window_std_mm']
    sparc = data['sparc_per_window']
    speed = data['mean_speed_per_window_m_per_s']
    sparc_sa = data['sparc_speed_aware_per_window']
    jerk_gt = data['jerk_gt_per_window']
    speed_gt = data['mean_speed_gt_per_window_m_per_s']
    speed_ratio = data['speed_ratio_vs_gt_per_window']
    jerk_ratio = data['jerk_ratio_vs_gt_per_window']
    return {'arch': tag, 'n_windows': len(data['jerk_per_window']), 'n_steps': len(data['pose_err_step_m']), 'mean_jerk': float(data['jerk_per_window'].mean()), 'vel_fluct_mean_mm': float(data['vel_fluct_per_window_m'].mean() * 1000), 'acc_fluct_mean_mm': float(data['acc_fluct_per_window_m'].mean() * 1000), 'SPARC_mean': float(sparc.mean()), 'mean_speed_mm_per_s': float(speed.mean() * 1000), 'SPARC_speed_aware_mean': float(sparc_sa.mean()), 'mean_speed_gt_mm_per_s': float(speed_gt.mean() * 1000), 'Jerk_gt_mean': float(jerk_gt.mean()), 'speed_ratio_vs_gt': float(speed_ratio.mean()), 'jerk_ratio_vs_gt': float(jerk_ratio.mean()), 'mean_pose_err_mm': float(data['pose_err_step_m'].mean() * 1000), 'mean_min_dist_to_gt_traj_mm': float(data['min_dist_to_gt_traj_step_m'].mean() * 1000), 'rot_err_mean_deg': float(data['rot_err_step_deg'].mean()), 'TMR_at_3mm': float((data['min_dist_to_gt_traj_step_m'] < 0.003).mean()), 'TMR_at_3p5mm': float((data['min_dist_to_gt_traj_step_m'] < 0.0035).mean()), 'TMR_at_4mm': float((data['min_dist_to_gt_traj_step_m'] < 0.004).mean()), 'TMR_at_5mm': float((data['min_dist_to_gt_traj_step_m'] < 0.005).mean()), 'TMR_at_10mm': float((data['min_dist_to_gt_traj_step_m'] < 0.01).mean()), 'TMR_at_15mm': float((data['min_dist_to_gt_traj_step_m'] < 0.015).mean()), 'PTFR_at_5mm_10deg': float(((data['pose_err_step_m'] < 0.005) & (data['rot_err_step_deg'] < 10.0)).mean()), 'IDF_mean_mm': float(np.nanmean(idf)) if np.isfinite(idf).any() else float('nan'), 'IDF_median_mm': float(np.nanmedian(idf)) if np.isfinite(idf).any() else float('nan'), 'IDF_p90_mm': float(np.nanpercentile(idf, 90)) if np.isfinite(idf).any() else float('nan'), 'CVR_pct': float(cvr.mean() * 100), 'IDF_stability_mm': float(np.nanmean(idf_window_std)) if np.isfinite(idf_window_std).any() else float('nan'), 'IDF_drift_mm_per_step': float(data['idf_drift_mm_per_step'][0]), 'Coverage_at_5mm_pct': float(data['coverage_at_5mm'][0] * 100)}

def main():
    global VAL_ZARR, CCA_VAL_ZARR
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--run_suffix', default='_20260520', help='Only evaluate run dirs ending in this suffix.')
    parser.add_argument('--cca_frame_offset', type=int, default=0, help='CCA mask frames to skip at the start. Default 0 since the 2026-05-20 SAM2 re-inference was run on the post-drop val zarr (249 frames, 1:1 aligned). Set to 1 only when using the pre-2026-05-20 sidecar that has 250 frames.')
    parser.add_argument('--val_zarr', default=VAL_ZARR, help='Override held-out val zarr (default: %(default)s).')
    parser.add_argument('--cca_val_zarr', default=CCA_VAL_ZARR, help='Override CCA-mask sidecar; MUST match --val_zarr episodes/frames 1:1 (default: %(default)s).')
    args = parser.parse_args()
    VAL_ZARR = args.val_zarr
    CCA_VAL_ZARR = args.cca_val_zarr
    if args.val_zarr != parser.get_default('val_zarr') and args.cca_val_zarr == parser.get_default('cca_val_zarr'):
        print('\n  *** WARNING: --val_zarr overridden but --cca_val_zarr left at default.\n      Image-space metrics (IDF/CVR/Coverage) need CCA masks matching the\n      new val episodes. Regenerate the CCA sidecar and pass --cca_val_zarr,\n      or these numbers will be MISALIGNED.\n')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Building CCA lookup (offset={args.cca_frame_offset}) ...')
    idf_per_val_frame, cvr_per_val_frame, val_xyz = build_cca_lookup(args.cca_frame_offset)
    print(f'  N_val={len(val_xyz)}, finite IDF frames={np.isfinite(idf_per_val_frame).sum()}, CVR-good frames={int(cvr_per_val_frame.sum())}')
    print(f'  IDF (val/expert): mean={np.nanmean(idf_per_val_frame):.3f} mm, median={np.nanmedian(idf_per_val_frame):.3f} mm, max={np.nanmax(idf_per_val_frame):.3f} mm')
    runs = find_runs(args.run_suffix)
    print(f'Found {len(runs)} runs (suffix={args.run_suffix})')
    if not runs:
        print('No runs to evaluate. Exiting.')
        return
    saved = {}
    summary_rows = []
    for tag, run_dir in runs:
        print(f'=== {tag} ===')
        t0 = time.time()
        cfg, dataset, policy = load_policy(run_dir, args.device)
        data = evaluate_extended(cfg, dataset, policy, args.device, idf_per_val_frame, cvr_per_val_frame, val_xyz)
        dt = time.time() - t0
        for k, v in data.items():
            saved[f'{tag}__{k}'] = v
        row = summarize(tag, data)
        row['eval_seconds'] = round(dt, 1)
        summary_rows.append(row)
        print(f"  done in {dt:.1f}s; TMR@4mm={row['TMR_at_4mm']:.3f}, PTFR={row['PTFR_at_5mm_10deg']:.3f}, IDF={row['IDF_mean_mm']:.2f}mm, CVR={row['CVR_pct']:.1f}%, Cov={row['Coverage_at_5mm_pct']:.1f}%, drift={row['IDF_drift_mm_per_step']:+.4f} mm/step")
        del policy
        torch.cuda.empty_cache()
    npz_path = OUT_DIR / '23_extended_arrays.npz'
    np.savez(npz_path, **saved)
    print(f'Saved {npz_path}')
    csv_path = OUT_DIR / '23_extended_summary.csv'
    keys = list(summary_rows[0].keys())
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)
    print(f'Saved {csv_path}')
if __name__ == '__main__':
    main()
