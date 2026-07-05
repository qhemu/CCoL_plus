from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import dill, hydra, numpy as np, torch, yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
RUNS_DIR = Path('/path/to/CCoL_plus/scripts/training_runs')
VAL_ZARR = '/path/to/carotid_data/v1/split_20p3/carotid_val.zarr'
OUT_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_main')
CALIB_YAML = '/path/to/calibration_results/calibration_results0428.yaml'
BASE_LABELS = ['pc', 'state']
GUIDE_LABELS_ALL = ['lang', 'us']
X_LIM, Y_LIM = ((-0.02, 0.13), (-0.1, 0.04))
PC = {'locate': '#dba752', 'slide': '#5fa1d4', 'rotate': '#5db968'}
sys.path.insert(0, str(PROJECT_DIR))
os.chdir(str(PROJECT_DIR))

def load_policy(run_dir, device):
    from train import TrainDP3Workspace
    ckpts = list((run_dir / 'checkpoints').glob('epoch=*.ckpt'))
    ckpt = max(ckpts, key=lambda p: p.stat().st_mtime) if ckpts else run_dir / 'checkpoints' / 'latest.ckpt'
    payload = torch.load(ckpt, map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    cfg.training.device = device
    cfg.dataloader.num_workers = 0
    cfg.task.dataset.zarr_path = VAL_ZARR
    cfg.task.dataset.val_ratio = 0.0
    ws = TrainDP3Workspace(cfg, output_dir=str(run_dir))
    ws.load_payload(payload)
    ds = hydra.utils.instantiate(cfg.task.dataset)
    pol = ws.ema_model if cfg.training.use_ema else ws.model
    pol.set_normalizer(ds.get_normalizer())
    pol.eval()
    pol.to(device)
    return (cfg, ds, pol, ckpt)

def to_cam(pts):
    T = np.linalg.inv(np.array(yaml.safe_load(open(CALIB_YAML))['T_base_cam']['matrix'], float))
    return (T @ np.concatenate([pts, np.ones((len(pts), 1))], 1).T).T[:, :3]

def ep1_window_count(n_windows):
    import zarr
    ee = np.asarray(zarr.open(VAL_ZARR, 'r')['meta/episode_ends'][:])
    lengths = np.diff(np.concatenate([[0], ee]))
    off = int(round((int(lengths.sum()) - n_windows) / len(lengths)))
    return int(lengths[0] - off)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='M3_A_vim_p1_20p3_20260530')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--tag', default=None)
    args = ap.parse_args()
    tag = args.tag or args.run.replace('M3_', '').replace('_20p3_20260530', '')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg, ds, pol, ckpt = load_policy(RUNS_DIR / args.run, args.device)
    print(f'loaded {ckpt.name} on {args.device}')
    ca = pol.obs_encoder.cross_attn
    cap = {'b2g': [], 'g2b': []}
    h1 = ca.cross_attn_b2g.register_forward_hook(lambda m, i, o: cap['b2g'].append(o[1].detach().cpu()))
    h2 = ca.cross_attn_g2b.register_forward_hook(lambda m, i, o: cap['g2b'].append(o[1].detach().cpu()))
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    n_obs = cfg.n_obs_steps
    nW = ep1_window_count(len(ds))
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    b2g, g2b, ee_pos, ee_quat = ([], [], [], [])
    with torch.no_grad():
        for w, batch in enumerate(loader):
            if w >= nW:
                break
            batch = dict_apply(batch, lambda x: x.to(args.device))
            _ = pol.predict_action({k: v[:, :n_obs] for k, v in batch['obs'].items()})
            b2g.append(cap['b2g'][-1].numpy().mean(0))
            g2b.append(cap['g2b'][-1].numpy().mean(0))
            ee_pos.append(batch['action'][0, 0, :3].cpu().numpy())
            ee_quat.append(batch['action'][0, 0, 3:7].cpu().numpy())
    h1.remove()
    h2.remove()
    b2g = np.stack(b2g)
    g2b = np.stack(g2b)
    ee = np.stack(ee_pos)
    quat = np.stack(ee_quat)
    ee_cam = to_cam(ee)
    n_guide = b2g.shape[2]
    guide = GUIDE_LABELS_ALL[:n_guide]
    print(f'b2g {b2g.shape}, g2b {g2b.shape}; guide={guide}')
    q = quat / (np.linalg.norm(quat, axis=1, keepdims=True) + 1e-09)
    ang = np.concatenate([[0], np.degrees(2 * np.arccos(np.clip(np.abs((q[:-1] * q[1:]).sum(1)), 0, 1)))])
    sm = np.convolve(ang, np.ones(7) / 7, mode='same')
    rot_on = next((i for i in range(len(sm) // 2, len(sm)) if sm[i] > sm.mean() + sm.std()), int(len(sm) * 0.7))
    phases = [('locate', 0, rot_on // 2), ('slide', rot_on // 2, rot_on), ('rotate', rot_on, len(b2g))]
    if n_guide >= 2:
        edges = {f'base$\\leftarrow${guide[j]}': b2g[:, :, j].mean(1) for j in range(n_guide)}
        key = 'base$\\leftarrow$us'
        color_name = 'base$\\leftarrow$us attention'
    else:
        edges = {f'lang$\\leftarrow${BASE_LABELS[j]}': g2b[:, 0, j] for j in range(g2b.shape[2])}
        key = 'lang$\\leftarrow$pc'
        color_name = 'lang$\\leftarrow$pc (language$\\to$vision)'
    color_sig = edges[key]
    np.savez(OUT_DIR / f'56_attn_on_traj_{tag}.npz', b2g=b2g, g2b=g2b, ee_cam=ee_cam, color_sig=color_sig, rot_on=rot_on, guide=np.array(guide), key=key, **{f'edge_{i}': v for i, v in enumerate(edges.values())})
    fig = plt.figure(figsize=(13, 5.4))
    gs = GridSpec(1, 2, width_ratios=[1.0, 1.3], wspace=0.24)
    xc, yc = (ee_cam[:, 0], -ee_cam[:, 1])
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(xc, yc, color='#888', lw=1.0, alpha=0.5, zorder=2)
    sc = ax.scatter(xc, yc, c=color_sig, cmap='turbo', s=40, alpha=0.95, zorder=3, edgecolor='none')
    ax.scatter([xc[0]], [yc[0]], s=120, c='lime', edgecolor='black', linewidths=1.4, zorder=10, label='start')
    ax.scatter([xc[-1]], [yc[-1]], s=120, c='red', edgecolor='black', linewidths=1.4, marker='X', zorder=10, label='end')
    ax.set_xlim(*X_LIM)
    ax.set_ylim(*Y_LIM)
    ax.set_aspect('equal')
    ax.set_xlabel('$x_{\\mathrm{cam}}$  (m, right$=+$)', fontsize=10)
    ax.set_ylabel('$-y_{\\mathrm{cam}}$  (m, up$=+$)', fontsize=10)
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.25)
    ax.legend(loc='upper right', fontsize=9)
    ax.set_title(f'EE scan path (camera frame, matches Fig.~55) colored by\n{color_name}', fontsize=10)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(color_name, fontsize=8.5)
    cb.ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[0, 1])
    t = np.arange(len(b2g))
    for nm, a, b in phases:
        ax.axvspan(a, b, color=PC[nm], alpha=0.18, zorder=0)
        ax.text((a + b) / 2, 1.02, nm, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=11, color='#444', fontweight='bold')
    for name, sig in edges.items():
        hl = name == key
        ax.plot(t, sig, lw=3.0 if hl else 1.6, color='#d62728' if hl else '#1f77b4' if 'state' in name or 'lang' in name else '#2ca02c', alpha=1.0 if hl else 0.8, label=name + ('  (highlighted)' if hl else ''), zorder=4 if hl else 3)
    lo = color_sig[phases[0][1]:phases[0][2]].mean()
    hi = color_sig[phases[2][1]:phases[2][2]].mean()
    ax.annotate(f'{key}: {lo:.2f}$\\to${hi:.2f}  (+{100 * (hi - lo) / max(lo, 1e-06):.0f}%)', xy=(phases[2][1] + 5, hi), xytext=(phases[1][1] - 30, hi + 0.12), arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.4), fontsize=10, color='#a82020', bbox=dict(facecolor='white', edgecolor='#d62728', alpha=0.92, pad=3))
    ax.set_xlabel('episode-1 window  ($\\approx$ control step, locate$\\to$slide$\\to$rotate)', fontsize=10)
    ax.set_ylabel('CSA attention weight\n(softmax over base tokens, sums to 1)', fontsize=10)
    ax.legend(loc='center right', fontsize=10, framealpha=0.95)
    ax.grid(alpha=0.25)
    ax.set_title(f'How the language token attends to vision (pc) vs proprioception (state)\nacross the protocol  [{tag}]', fontsize=10)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT_DIR / f'56_attn_on_traj_{tag}.{ext}', dpi=150, bbox_inches='tight')
    print(f'saved 56_attn_on_traj_{tag}.{{png,pdf,npz}}')
    md = OUT_DIR / f'56_attn_on_traj_{tag}.md'
    with open(md, 'w') as f:
        f.write(f'# attention-on-trajectory: {tag} (20/3 val ep.1, {len(b2g)} windows, CAMERA frame)\n')
        f.write(f'guide={list(guide)}; rotate onset window={rot_on}; colored signal={key}\n\n')
        f.write('| phase | windows | ' + ' | '.join(edges.keys()) + ' |\n|---|---|' + '|'.join(['---'] * len(edges)) + '|\n')
        for nm, a, b in phases:
            f.write(f'| {nm} | {a}..{b} | ' + ' | '.join((f'{edges[k][a:b].mean():.3f}' for k in edges)) + ' |\n')
    print(open(md).read())
if __name__ == '__main__':
    main()
