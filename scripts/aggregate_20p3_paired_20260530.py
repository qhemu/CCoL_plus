from __future__ import annotations
import argparse
import copy
import csv
import json
import time
from pathlib import Path
import dill
import hydra
import numpy as np
import torch
import zarr
import eval_task_aligned_metrics_23demo_20260521 as ev
from diffusion_policy_3d.common.sampler import SequenceSampler
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_data')
METRIC_DIR = {'TSR': +1, 'TSR_aniso': +1, 'SD_CDR': +1, 'err_lat_mean_mm': -1, 'err_elev_mean_mm': -1, 'err_depth_mean_mm': -1, 'Jerk_mean_per_window': -1, 'vel_fluct_mean_mm': -1, 'acc_fluct_mean_mm': -1, 'SPARC_mean': +1, 'mean_speed_mm_per_s': 0, 'SPARC_speed_aware_mean': +1, 'mean_speed_gt_mm_per_s': 0, 'Jerk_gt_mean': 0, 'speed_ratio_vs_gt': 0, 'jerk_ratio_vs_gt': -1, 'rot_err_mean_deg': -1, 'theta_perp_mean_deg': -1}
METRIC_KEYS = list(METRIC_DIR.keys())
PAIRED_METRICS = ['TSR_aniso', 'SD_CDR', 'err_lat_mean_mm', 'Jerk_mean_per_window', 'rot_err_mean_deg']
CANON_ORDER = ['baseline', 'dp3_us', 'B_resnet18', 'A_vim']
PAIRS = [('baseline', 'dp3_us'), ('dp3_us', 'B_resnet18'), ('B_resnet18', 'A_vim'), ('baseline', 'A_vim')]

def canon(tag: str) -> str:
    if 'dp3_baseline' in tag:
        return 'baseline'
    if 'dp3_us' in tag:
        return 'dp3_us'
    if 'B_resnet18' in tag or '_B_' in tag:
        return 'B_resnet18'
    if 'A_vim' in tag:
        return 'A_vim'
    return tag

def load_policy_on(run_dir: Path, device: str, val_zarr: str):
    from train import TrainDP3Workspace
    ckpts = list((run_dir / 'checkpoints').glob('epoch=*.ckpt'))
    ckpt = max(ckpts, key=lambda p: p.stat().st_mtime) if ckpts else run_dir / 'checkpoints' / 'latest.ckpt'
    payload = torch.load(ckpt, map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    cfg.training.device = device
    cfg.dataloader.num_workers = 0
    cfg.task.dataset.zarr_path = val_zarr
    cfg.task.dataset.val_ratio = 0.0
    ws = TrainDP3Workspace(cfg, output_dir=str(run_dir))
    ws.load_payload(payload, exclude_keys=None, include_keys=None)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    policy = ws.ema_model if cfg.training.use_ema else ws.model
    policy.set_normalizer(dataset.get_normalizer())
    policy.eval()
    policy.to(device)
    return (cfg, dataset, policy, ckpt)

def episode_subsets(ds):
    n_ep = ds.replay_buffer.n_episodes
    subs = []
    for k in range(n_ep):
        d = copy.copy(ds)
        mask = np.zeros(n_ep, dtype=bool)
        mask[k] = True
        d.sampler = SequenceSampler(replay_buffer=ds.replay_buffer, sequence_length=ds.horizon, pad_before=ds.pad_before, pad_after=ds.pad_after, episode_mask=mask)
        d.train_mask = mask
        d.is_training = False
        subs.append(d)
    return subs

def episode_names(val_zarr: str, n_ep: int):
    try:
        prov = zarr.open(val_zarr, 'r').attrs.get('calib_provenance', None)
        if prov and len(prov) == n_ep:
            return [str(p[0]) for p in prov]
    except Exception:
        pass
    return [f'ep{k}' for k in range(n_ep)]

def block_bootstrap_ci(deltas, n_boot=10000, seed=0):
    d = np.asarray(deltas, dtype=float)
    if d.size == 0:
        return (float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--run_suffix', default='_20p3_20260530')
    p.add_argument('--val_zarr', default='/path/to/carotid_data/v1/split_20p3/carotid_val.zarr')
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = ev.find_runs(args.run_suffix)
    print(f'Found {len(runs)} runs (suffix={args.run_suffix}); val={args.val_zarr}\n')
    if not runs:
        print('No runs to evaluate. Exiting.')
        return
    per_ep_rows = []
    arch_ep_metrics = {}
    for tag, run_dir in runs:
        arch = canon(tag)
        print(f'=== {tag}  (arch={arch}) ===')
        try:
            cfg, ds, policy, ckpt = load_policy_on(run_dir, args.device, args.val_zarr)
            n_ep = ds.replay_buffer.n_episodes
            names = episode_names(args.val_zarr, n_ep)
            print(f'  loaded {ckpt.name}; {n_ep} val episodes')
            ep_metrics = []
            for k, sub in enumerate(episode_subsets(ds)):
                t0 = time.time()
                m = ev.evaluate(cfg, sub, policy, args.device)
                dt = time.time() - t0
                print(f"    ep[{k}] {names[k]:30s} TSR_aniso={m.get('TSR_aniso'):.3f} Jerk={m.get('Jerk_mean_per_window'):.3g} dt={dt:.1f}s")
                ep_metrics.append(m)
                per_ep_rows.append({'arch': arch, 'run': tag, 'episode': names[k], 'ep_idx': k, **{kk: m.get(kk) for kk in METRIC_KEYS}, 'n_windows': m.get('n_windows'), 'n_steps': m.get('n_steps')})
            arch_ep_metrics[arch] = ep_metrics
            del policy
            torch.cuda.empty_cache()
        except Exception as e:
            import traceback
            traceback.print_exc()
            per_ep_rows.append({'arch': arch, 'run': tag, 'episode': '<error>', 'error': str(e)})
    pe_keys = ['arch', 'run', 'episode', 'ep_idx', 'n_windows', 'n_steps'] + METRIC_KEYS + ['error']
    pe_path = OUT_DIR / '20p3_per_episode.csv'
    with open(pe_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=pe_keys)
        w.writeheader()
        for r in per_ep_rows:
            w.writerow({k: r.get(k, '') for k in pe_keys})
    print(f'\nWrote {pe_path}')

    def mean_std(arch, key):
        vals = [m[key] for m in arch_ep_metrics.get(arch, []) if key in m and m[key] is not None]
        if not vals:
            return (float('nan'), float('nan'), 0)
        return (float(np.mean(vals)), float(np.std(vals)), len(vals))
    sum_path = OUT_DIR / '20p3_summary.csv'
    with open(sum_path, 'w', newline='') as f:
        w = csv.writer(f)
        header = ['arch', 'n_episodes']
        for k in METRIC_KEYS:
            header += [f'{k}_mean', f'{k}_std']
        w.writerow(header)
        for arch in CANON_ORDER:
            if arch not in arch_ep_metrics:
                continue
            row = [arch, len(arch_ep_metrics[arch])]
            for k in METRIC_KEYS:
                mu, sd, _ = mean_std(arch, k)
                row += [mu, sd]
            w.writerow(row)
    print(f'Wrote {sum_path}')
    md_path = OUT_DIR / '20p3_summary.md'
    with open(md_path, 'w') as f:
        f.write('# 20/3 split - per-episode mean +/- std + paired deltas\n\n')
        f.write(f'Val: `{args.val_zarr}` (3 held-out episodes). Suffix: `{args.run_suffix}`.\n\n')
        f.write('> Honesty note: with n=3 held-out episodes, per-comparison significance is NOT attainable; the block-bootstrap CI is wide by construction. This table is **directional**; significance is deferred to the real-robot trials.\n\n')
        head = ['arch'] + PAIRED_METRICS
        f.write('## Per-arch mean +/- std (over 3 val episodes)\n\n')
        f.write('| ' + ' | '.join(head) + ' |\n')
        f.write('|' + '---|' * len(head) + '\n')
        for arch in CANON_ORDER:
            if arch not in arch_ep_metrics:
                continue
            cells = [arch]
            for k in PAIRED_METRICS:
                mu, sd, _ = mean_std(arch, k)
                scale = 100.0 if k in ('TSR', 'TSR_aniso', 'SD_CDR') else 1.0
                unit = '%' if scale == 100 else ''
                cells.append(f'{mu * scale:.2f}{unit} +/- {sd * scale:.2f}')
            f.write('| ' + ' | '.join(cells) + ' |\n')
        f.write('\n## Episode-level paired deltas (arch2 - arch1, per episode, n=3)\n\n')
        f.write('Arrow shows the improving direction. `sign` = how many of the 3 episodes agree with the mean-delta sign. `CI95` = episode-block bootstrap.\n\n')
        f.write('| comparison | metric | mean delta | sign | CI95 (bootstrap) | improves? |\n')
        f.write('|---|---|---|---|---|---|\n')
        for a1, a2 in PAIRS:
            if a1 not in arch_ep_metrics or a2 not in arch_ep_metrics:
                continue
            m1, m2 = (arch_ep_metrics[a1], arch_ep_metrics[a2])
            n = min(len(m1), len(m2))
            for k in PAIRED_METRICS:
                deltas = np.array([m2[e][k] - m1[e][k] for e in range(n) if k in m1[e] and k in m2[e]], dtype=float)
                if deltas.size == 0:
                    continue
                md = float(deltas.mean())
                signs = np.sign(deltas)
                agree = int(max((signs > 0).sum(), (signs < 0).sum()))
                lo, hi = block_bootstrap_ci(deltas)
                direction = METRIC_DIR.get(k, 0)
                improves = '—' if direction == 0 else 'yes' if md * direction > 0 else 'no'
                f.write(f'| {a1}->{a2} | {k} | {md:+.4g} | {agree}/{deltas.size} | [{lo:+.4g}, {hi:+.4g}] | {improves} |\n')
        f.write('\n_Generated by aggregate_20p3_paired_20260530.py_\n')
    print(f'Wrote {md_path}')
if __name__ == '__main__':
    main()
