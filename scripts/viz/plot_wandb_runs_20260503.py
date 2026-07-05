import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import wandb
PROJECT = 'xiuxiuq/carotid_tmm'
TAG = 'v0'
OUT_DIR = '/path/to/CCoL_plus/scripts/viz/figs_v0_data'
os.makedirs(OUT_DIR, exist_ok=True)
COLORS = {'ccol_full': 'tab:red', 'dp3_baseline': 'tab:gray', 'dp3_us': 'tab:blue', 'ablation_concat': 'tab:orange', 'ablation_no_ode': 'tab:green'}
LABELS = {'ccol_full': 'CCoL full (us+lang+CA+ODE)', 'dp3_baseline': 'DP3 baseline (no us/lang)', 'dp3_us': 'DP3 + us (no lang/CA/ODE)', 'ablation_concat': 'Ablation: concat (no CA)', 'ablation_no_ode': 'Ablation: no MCC/ODE'}

def short_tag(name: str) -> str:
    parts = name.split('_20260503')
    return parts[0]

def main():
    api = wandb.Api()
    runs = api.runs(PROJECT, filters={'tags': {'$in': [TAG]}})
    runs = sorted(runs, key=lambda r: r.created_at)
    print(f'Found {len(runs)} runs with tag={TAG}')
    series = {}
    for r in runs:
        s = short_tag(r.name)
        print(f"  {r.name:<55s}  state={r.state:<10s}  step={r.summary.get('_step', '?')}")
        keys = ['epoch', 'train_loss', 'train_action_mse_error', 'lr', 'bc_loss']
        hist = list(r.scan_history(keys=keys))
        if not hist:
            continue
        ep = np.array([h['epoch'] for h in hist if h.get('epoch') is not None])
        tl = np.array([h['train_loss'] for h in hist if h.get('train_loss') is not None])
        mse = np.array([h['train_action_mse_error'] for h in hist if h.get('train_action_mse_error') is not None])
        lr = np.array([h['lr'] for h in hist if h.get('lr') is not None])
        n = min(len(ep), len(tl), len(mse), len(lr))
        series[s] = {'name': r.name, 'state': r.state, 'epoch': ep[:n], 'train_loss': tl[:n], 'mse': mse[:n], 'lr': lr[:n]}
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    for s, d in series.items():
        c = COLORS.get(s, 'black')
        lbl = LABELS.get(s, s)
        if d['state'] != 'finished':
            lbl += f" ({d['state']}, ep {(d['epoch'][-1] if len(d['epoch']) else '-')})"
        axes[0].plot(d['epoch'], d['train_loss'], label=lbl, color=c, lw=1.4)
        axes[1].plot(d['epoch'], d['mse'], color=c, lw=1.4)
        axes[2].plot(d['epoch'], d['lr'], color=c, lw=1.4)
    axes[0].set_ylabel('train_loss (log)')
    axes[0].set_yscale('log')
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc='upper right', fontsize=9)
    axes[0].set_title(f'v0 carotid_tmm runs — train metrics over 500 epoch (5+1 demo)')
    axes[1].set_ylabel('train action MSE (log)')
    axes[1].set_yscale('log')
    axes[1].grid(alpha=0.3)
    axes[2].set_ylabel('lr')
    axes[2].set_xlabel('epoch')
    axes[2].grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, '12_wandb_runs_comparison.png')
    plt.savefig(out, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'\nSaved {out}')
    summary_path = os.path.join(OUT_DIR, '12_wandb_runs_summary.md')
    with open(summary_path, 'w') as f:
        f.write(f'# v0 carotid_tmm runs — pulled at training time\n\n')
        f.write(f'Tag filter: `{TAG}`\n\n')
        f.write('| run | state | last epoch | last step | final train_loss | final action MSE |\n')
        f.write('|---|---|---|---|---|---|\n')
        for s, d in series.items():
            ep_last = d['epoch'][-1] if len(d['epoch']) else '-'
            step_last = len(d['epoch']) - 1
            tl = d['train_loss'][-1] if len(d['train_loss']) else '-'
            ms = d['mse'][-1] if len(d['mse']) else '-'
            tl_s = f'{tl:.5g}' if isinstance(tl, (float, np.floating)) else str(tl)
            ms_s = f'{ms:.5g}' if isinstance(ms, (float, np.floating)) else str(ms)
            f.write(f"| {s} | {d['state']} | {ep_last} | {step_last} | {tl_s} | {ms_s} |\n")
        f.write(f'\nTrue val numbers come from `eval_all_runs.py` (computes sample MSE on val zarr).\n')
    print(f'Saved {summary_path}')
if __name__ == '__main__':
    main()
