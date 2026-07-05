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
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_23demo_data')
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))
EPS_XYZ_M = 0.005
EPS_ROT_DEG = 10.0
EPS_SKIN_M = 0.005
DT_S = 0.007
PROBE_APERTURE_LATERAL_M = 0.046
PROBE_APERTURE_ELEVATIONAL_M = 0.008
EPS_DEPTH_M = 0.005
EPS_LAT_M = PROBE_APERTURE_LATERAL_M / 2
EPS_ELEV_M = PROBE_APERTURE_ELEVATIONAL_M / 2
PROBE_LATERAL_AXIS = 0
PROBE_ELEVATIONAL_AXIS = 1
PROBE_DEPTH_AXIS = 2

def find_runs(suffix: str='_20260520'):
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

def quat_geodesic_deg(q_pred: torch.Tensor, q_gt: torch.Tensor) -> torch.Tensor:
    qp = q_pred / q_pred.norm(dim=-1, keepdim=True).clamp(min=1e-08)
    qg = q_gt / q_gt.norm(dim=-1, keepdim=True).clamp(min=1e-08)
    cos = (qp * qg).sum(dim=-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(cos))

def probe_z_from_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = (q[..., 0], q[..., 1], q[..., 2], q[..., 3])
    pz = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dim=-1)
    return pz / pz.norm(dim=-1, keepdim=True).clamp(min=1e-08)

def probe_axis_from_quat_wxyz(q: torch.Tensor, axis_idx: int) -> torch.Tensor:
    w, x, y, z = (q[..., 0], q[..., 1], q[..., 2], q[..., 3])
    if axis_idx == 0:
        ax = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], dim=-1)
    elif axis_idx == 1:
        ax = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], dim=-1)
    elif axis_idx == 2:
        ax = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dim=-1)
    else:
        raise ValueError(f'axis_idx must be 0/1/2, got {axis_idx}')
    return ax / ax.norm(dim=-1, keepdim=True).clamp(min=1e-08)

def surface_pca_normal(pc: torch.Tensor) -> torch.Tensor:
    centred = pc - pc.mean(dim=1, keepdim=True)
    cov = torch.einsum('bni,bnj->bij', centred, centred) / (pc.shape[1] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    n = eigvecs[..., 0]
    flip = (n[..., 2] < 0).float() * -2 + 1
    return n * flip.unsqueeze(-1)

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
SPARC_COLLAPSE_SPEED_M_PER_S = 0.001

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

def evaluate(cfg, dataset, policy, device):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    loader = torch.utils.data.DataLoader(dataset, batch_size=min(cfg.dataloader.batch_size, len(dataset)), shuffle=False, num_workers=0)
    n_obs = cfg.n_obs_steps
    tsr_steps_inside = 0
    tsr_aniso_steps_inside = 0
    err_lat_sum_m = 0.0
    err_elev_sum_m = 0.0
    err_depth_sum_m = 0.0
    err_count = 0
    sd_steps_contact = 0
    total_steps = 0
    jerk_sum = 0.0
    vel_fluct_sum_m = 0.0
    acc_fluct_sum_m = 0.0
    sparc_sum = 0.0
    mean_speed_sum = 0.0
    sparc_speed_aware_sum = 0.0
    jerk_gt_sum = 0.0
    mean_speed_gt_sum = 0.0
    speed_ratio_sum = 0.0
    jerk_ratio_sum = 0.0
    n_windows = 0
    theta_sum_deg = 0.0
    theta_count = 0
    rot_err_sum_deg = 0.0
    rot_err_count = 0
    with torch.no_grad():
        for batch in loader:
            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
            obs_dict = {k: v[:, :n_obs] for k, v in batch['obs'].items()}
            pred = policy.predict_action(obs_dict)
            pred_action = pred['action_pred']
            gt_action = batch['action']
            B, H, _ = pred_action.shape
            xyz_p = pred_action[..., :3]
            xyz_g = gt_action[..., :3]
            q_p = pred_action[..., 3:7]
            q_g = gt_action[..., 3:7]
            xyz_err = (xyz_p - xyz_g).norm(dim=-1)
            rot_err = quat_geodesic_deg(q_p, q_g)
            inside = (xyz_err < EPS_XYZ_M) & (rot_err < EPS_ROT_DEG)
            tsr_steps_inside += int(inside.sum())
            total_steps += int(inside.numel())
            rot_err_sum_deg += float(rot_err.sum())
            rot_err_count += int(rot_err.numel())
            xyz_err_vec = xyz_p - xyz_g
            ax_lat = probe_axis_from_quat_wxyz(q_g, PROBE_LATERAL_AXIS)
            ax_elev = probe_axis_from_quat_wxyz(q_g, PROBE_ELEVATIONAL_AXIS)
            ax_dep = probe_axis_from_quat_wxyz(q_g, PROBE_DEPTH_AXIS)
            err_lat = (xyz_err_vec * ax_lat).sum(dim=-1).abs()
            err_elev = (xyz_err_vec * ax_elev).sum(dim=-1).abs()
            err_dep = (xyz_err_vec * ax_dep).sum(dim=-1).abs()
            inside_aniso = (err_lat < EPS_LAT_M) & (err_elev < EPS_ELEV_M) & (err_dep < EPS_DEPTH_M) & (rot_err < EPS_ROT_DEG)
            tsr_aniso_steps_inside += int(inside_aniso.sum())
            err_lat_sum_m += float(err_lat.sum())
            err_elev_sum_m += float(err_elev.sum())
            err_depth_sum_m += float(err_dep.sum())
            err_count += int(err_lat.numel())
            pc = batch['obs']['point_cloud'][:, -1, :, :3]
            dist = torch.cdist(xyz_p, pc).min(dim=-1).values
            sd_steps_contact += int((dist < EPS_SKIN_M).sum())
            jerk_pred_per_win = compute_jerk(xyz_p, DT_S)
            jerk_sum += float(jerk_pred_per_win.sum())
            vel_f, acc_f = compute_smoothness_sim_style(xyz_p)
            vel_fluct_sum_m += float(vel_f.sum())
            acc_fluct_sum_m += float(acc_f.sum())
            sparc_per_win = compute_sparc(xyz_p, DT_S)
            mean_speed_per_win = compute_mean_speed(xyz_p, DT_S)
            sparc_sum += float(sparc_per_win.sum())
            mean_speed_sum += float(mean_speed_per_win.sum())
            sparc_speed_aware_sum += float((sparc_per_win * mean_speed_per_win).sum())
            jerk_gt_per_win = compute_jerk(xyz_g, DT_S)
            ms_gt_per_win = compute_mean_speed(xyz_g, DT_S)
            jerk_gt_sum += float(jerk_gt_per_win.sum())
            mean_speed_gt_sum += float(ms_gt_per_win.sum())
            speed_ratio_sum += float((mean_speed_per_win / ms_gt_per_win.clamp(min=1e-06)).sum())
            jerk_ratio_sum += float((jerk_pred_per_win / jerk_gt_per_win.clamp(min=1.0)).sum())
            n_windows += B
            n_surface = surface_pca_normal(pc)
            n_surface_exp = n_surface.unsqueeze(1).expand(-1, H, -1)
            pz = probe_z_from_quat_wxyz(q_p)
            cos = (pz * n_surface_exp).sum(dim=-1).abs().clamp(max=1.0)
            theta = torch.rad2deg(torch.acos(cos))
            theta_sum_deg += float(theta.sum())
            theta_count += int(theta.numel())
    return {'TSR': tsr_steps_inside / max(total_steps, 1), 'TSR_aniso': tsr_aniso_steps_inside / max(total_steps, 1), 'err_lat_mean_mm': 1000 * err_lat_sum_m / max(err_count, 1), 'err_elev_mean_mm': 1000 * err_elev_sum_m / max(err_count, 1), 'err_depth_mean_mm': 1000 * err_depth_sum_m / max(err_count, 1), 'SD_CDR': sd_steps_contact / max(total_steps, 1), 'Jerk_mean_per_window': jerk_sum / max(n_windows, 1), 'vel_fluct_mean_mm': 1000 * vel_fluct_sum_m / max(n_windows, 1), 'acc_fluct_mean_mm': 1000 * acc_fluct_sum_m / max(n_windows, 1), 'SPARC_mean': sparc_sum / max(n_windows, 1), 'mean_speed_mm_per_s': 1000 * mean_speed_sum / max(n_windows, 1), 'SPARC_speed_aware_mean': sparc_speed_aware_sum / max(n_windows, 1), 'mean_speed_gt_mm_per_s': 1000 * mean_speed_gt_sum / max(n_windows, 1), 'Jerk_gt_mean': jerk_gt_sum / max(n_windows, 1), 'speed_ratio_vs_gt': speed_ratio_sum / max(n_windows, 1), 'jerk_ratio_vs_gt': jerk_ratio_sum / max(n_windows, 1), 'rot_err_mean_deg': rot_err_sum_deg / max(rot_err_count, 1), 'theta_perp_mean_deg': theta_sum_deg / max(theta_count, 1), 'n_windows': n_windows, 'n_steps': total_steps}

def main():
    global VAL_ZARR
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--run_suffix', default='_20260520', help='Only evaluate run dirs ending in this suffix.')
    p.add_argument('--val_zarr', default=VAL_ZARR, help='Override held-out val zarr (default: %(default)s).')
    args = p.parse_args()
    VAL_ZARR = args.val_zarr
    print(f'[val] eval set = {VAL_ZARR}')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = find_runs(args.run_suffix)
    print(f'Found {len(runs)} runs (suffix={args.run_suffix})\n')
    rows = []
    for tag, run_dir in runs:
        print(f'=== {tag} ===')
        try:
            cfg, dataset, policy, ckpt = load_policy(run_dir, args.device)
            print(f'  loaded {ckpt.name}, ds size {len(dataset)}')
            t0 = time.time()
            metrics = evaluate(cfg, dataset, policy, args.device)
            dt = time.time() - t0
            print(f'  → {metrics}  dt={dt:.1f}s')
            rows.append({'run': tag, 'run_dir': run_dir.name, 'eval_seconds': round(dt, 1), **metrics})
            del policy
            torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            traceback.print_exc()
            rows.append({'run': tag, 'run_dir': run_dir.name, 'error': str(e)})
    csv_path = OUT_DIR / '15_task_aligned_metrics.csv'
    keys = ['run', 'run_dir', 'n_windows', 'n_steps', 'TSR', 'TSR_aniso', 'err_lat_mean_mm', 'err_elev_mean_mm', 'err_depth_mean_mm', 'SD_CDR', 'Jerk_mean_per_window', 'vel_fluct_mean_mm', 'acc_fluct_mean_mm', 'SPARC_mean', 'mean_speed_mm_per_s', 'SPARC_speed_aware_mean', 'mean_speed_gt_mm_per_s', 'Jerk_gt_mean', 'speed_ratio_vs_gt', 'jerk_ratio_vs_gt', 'rot_err_mean_deg', 'theta_perp_mean_deg', 'eval_seconds', 'error']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in keys})
    print(f'\nWrote {csv_path}')
    md_path = OUT_DIR / '15_task_aligned_metrics.md'
    with open(md_path, 'w') as f:
        f.write('# v0 task-aligned metrics (matches writing §sec:v0_task_metrics)\n\n')
        f.write(f'Eval set: `{VAL_ZARR}`\n')
        f.write(f'Tolerances: ε_xyz={EPS_XYZ_M * 1000:.0f} mm, ε_rot={EPS_ROT_DEG:.0f}°, ε_skin={EPS_SKIN_M * 1000:.0f} mm; dt={DT_S * 1000:.0f} ms\n\n')
        f.write('| run | TSR↑ | SD-CDR↑ | Jerk↓ (m/s³) | vel_fluct↓ (mm) | acc_fluct↓ (mm) | θ⊥↓ (°) | seconds |\n')
        f.write('|---|---|---|---|---|---|---|---|\n')
        for r in rows:
            tsr = r.get('TSR', '—')
            sd = r.get('SD_CDR', '—')
            jk = r.get('Jerk_mean_per_window', '—')
            vf = r.get('vel_fluct_mean_mm', '—')
            af = r.get('acc_fluct_mean_mm', '—')
            th = r.get('theta_perp_mean_deg', '—')

            def fmt(v, k):
                if isinstance(v, (float, int)):
                    if k == 'TSR' or k == 'SD_CDR':
                        return f'{v * 100:.2f}\\%' if isinstance(v, float) else str(v)
                    return f'{v:.3g}'
                return v
            f.write(f"| {r['run']} | {fmt(tsr, 'TSR')} | {fmt(sd, 'SD_CDR')} | {fmt(jk, 'Jerk')} | {fmt(vf, 'velf')} | {fmt(af, 'accf')} | {fmt(th, 'theta')} | {r.get('eval_seconds', '-')} |\n")
        f.write(f'\nLatex table to fill in 5-Experiments.tex (`tab:v0_task_aligned`):\n```\n')
        for r in rows:
            tag = r['run'].replace('_', '\\_')
            tsr = r.get('TSR', None)
            sd = r.get('SD_CDR', None)
            jk = r.get('Jerk_mean_per_window', None)
            th = r.get('theta_perp_mean_deg', None)
            tsr_s = f'{tsr * 100:.1f}' if isinstance(tsr, float) else '---'
            sd_s = f'{sd * 100:.1f}' if isinstance(sd, float) else '---'
            jk_s = f'{jk:.2f}' if isinstance(jk, (float, int)) else '---'
            th_s = f'{th:.1f}' if isinstance(th, (float, int)) else '---'
            f.write(f'\\texttt{{{tag}}} & {tsr_s} & {sd_s} & {jk_s} & {th_s} \\\\\n')
        f.write('```\n')
    print(f'Wrote {md_path}')
if __name__ == '__main__':
    main()
