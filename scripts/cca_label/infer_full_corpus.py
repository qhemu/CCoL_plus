from __future__ import annotations
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import zarr
from PIL import Image
HERE = Path(__file__).resolve().parent
DEFAULT_CKPT = HERE / 'checkpoints' / 'sam2.1-hiera-tiny'
DEFAULT_FT = HERE / 'finetuned_sam2' / 'best_decoder.pt'
DEFAULT_OUT = HERE / 'inference_output'
SOURCE_ZARRS = [('demo', '/path/to/carotid_data/carotid_demo.zarr'), ('val', '/path/to/carotid_data/carotid_val.zarr')]
PROMPT_XY = (112.0, 112.0)
IMG_HW = (224, 224)

def load_finetuned(ckpt_dir: Path, ft_decoder: Path, device: str):
    from transformers import Sam2Model, Sam2Processor
    print(f'[load] base SAM2 from {ckpt_dir}')
    proc = Sam2Processor.from_pretrained(ckpt_dir)
    model = Sam2Model.from_pretrained(ckpt_dir).to(device).eval()
    if ft_decoder.exists():
        print(f'[load] overlay fine-tuned decoder from {ft_decoder}')
        sd = torch.load(ft_decoder, map_location=device, weights_only=True)
        model.mask_decoder.load_state_dict(sd)
    else:
        print(f'[warn] no fine-tuned decoder at {ft_decoder} — using zero-shot')
    return (model, proc)

@torch.no_grad()
def infer_one(model, processor, img_np: np.ndarray, device: str) -> tuple[np.ndarray, float]:
    inputs = processor(images=Image.fromarray(img_np), input_points=[[[[PROMPT_XY[0], PROMPT_XY[1]]]]], input_labels=[[[1]]], return_tensors='pt').to(device)
    out = model(**inputs, multimask_output=True)
    masks = processor.post_process_masks(out.pred_masks.cpu(), original_sizes=inputs['original_sizes'].cpu())[0]
    iou = out.iou_scores[0, 0].cpu().numpy()
    best = int(np.argmax(iou))
    return (masks[0, best].numpy().astype(bool), float(iou[best]))

def make_sidecar(out_path: Path, n_frames: int, episode_ends: np.ndarray) -> zarr.Group:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        import shutil
        shutil.rmtree(out_path)
    root = zarr.open(str(out_path), mode='w')
    root.create_dataset('data/mask', shape=(n_frames, *IMG_HW), chunks=(50, *IMG_HW), dtype='bool')
    root.create_dataset('data/iou_pred', shape=(n_frames,), chunks=(500,), dtype='float32')
    root.create_dataset('data/mask_px', shape=(n_frames,), chunks=(500,), dtype='int32')
    root.create_dataset('meta/episode_ends', shape=episode_ends.shape, dtype='int64', chunks=episode_ends.shape)
    root['meta/episode_ends'][:] = episode_ends
    return root

def per_episode_stats(iou_pred: np.ndarray, mask_px: np.ndarray, episode_ends: np.ndarray, source: str) -> list[dict]:
    starts = np.concatenate([[0], episode_ends[:-1]])
    rows = []
    for ep_id, (s, e) in enumerate(zip(starts, episode_ends)):
        ip = iou_pred[s:e]
        mp = mask_px[s:e]
        rows.append({'source': source, 'episode': int(ep_id), 'n_frames': int(e - s), 'iou_pred_mean': round(float(ip.mean()), 4), 'iou_pred_median': round(float(np.median(ip)), 4), 'iou_pred_p10': round(float(np.quantile(ip, 0.1)), 4), 'iou_pred_p90': round(float(np.quantile(ip, 0.9)), 4), 'n_high_conf_70': int((ip >= 0.7).sum()), 'n_low_conf_50': int((ip < 0.5).sum()), 'mask_px_median': int(np.median(mp)), 'mask_px_p90': int(np.quantile(mp, 0.9))})
    return rows

def render_samples(source_zarr_path: str, sidecar_root: zarr.Group, out_png: Path, n_per_band: int=3) -> None:
    src = zarr.open(source_zarr_path, 'r')
    us = src['data/us_img']
    iou = sidecar_root['data/iou_pred'][:]
    masks = sidecar_root['data/mask']
    q = np.quantile(iou, [0.05, 0.45, 0.55, 0.95])
    bands = {'low (≤ p05)': np.where(iou <= q[0])[0], 'mid (p45-p55)': np.where((iou >= q[1]) & (iou <= q[2]))[0], 'high (≥ p95)': np.where(iou >= q[3])[0]}
    rng = np.random.default_rng(0)
    picks = {b: rng.choice(idx, size=min(n_per_band, len(idx)), replace=False) if len(idx) else np.array([], dtype=int) for b, idx in bands.items()}
    rows = list(picks.keys())
    fig, axes = plt.subplots(len(rows), n_per_band, figsize=(3 * n_per_band, 3 * len(rows)))
    if len(rows) == 1:
        axes = axes[None, :]
    for r, b in enumerate(rows):
        for c in range(n_per_band):
            ax = axes[r, c]
            if c >= len(picks[b]):
                ax.axis('off')
                continue
            i = int(picks[b][c])
            img = us[i]
            m = masks[i]
            ax.imshow(img)
            if m.any():
                rgba = np.zeros((*m.shape, 4), dtype=np.float32)
                rgba[m] = [0.3, 0.85, 0.3, 0.45]
                ax.imshow(rgba)
                ax.contour(m.astype(np.uint8), levels=[0.5], colors='lime', linewidths=1.0)
            ax.set_title(f'frame {i}  iou={iou[i]:.2f}  px={int(m.sum())}', fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[r, 0].set_ylabel(b, fontsize=10)
    fig.suptitle(f'{out_png.stem}: SAM2 inference samples by iou_pred band', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110, bbox_inches='tight')
    plt.close(fig)
    print(f'  saved viz: {out_png}')

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, default=DEFAULT_CKPT)
    ap.add_argument('--ft_decoder', type=Path, default=DEFAULT_FT)
    ap.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--skip_viz', action='store_true')
    ap.add_argument('--source', action='append', default=None, help='Override source(s) as label:zarr_path (repeatable). Default: built-in v0 demo+val zarrs. E.g. --source val_20p3:/path/to/carotid_data/v1/split_20p3/carotid_val.zarr')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = SOURCE_ZARRS
    if args.source:
        sources = []
        for s in args.source:
            label, _, path = s.partition(':')
            if not path:
                raise SystemExit(f'--source must be label:zarr_path, got {s!r}')
            sources.append((label, path))
        print(f'[source] overridden -> {sources}')
    model, processor = load_finetuned(args.ckpt, args.ft_decoder, args.device)
    summary_rows = []
    overall_iou = []
    for source, src_path in sources:
        print(f'\n=== {source}: {src_path}')
        src = zarr.open(src_path, 'r')
        us = src['data/us_img']
        ends = np.array(src['meta/episode_ends'][:], dtype=np.int64)
        n = int(ends[-1])
        print(f'  {n} frames, {len(ends)} episodes')
        out_path = args.out_dir / f'cca_masks_{source}.zarr'
        side = make_sidecar(out_path, n, ends)
        iou_buf = np.zeros(n, dtype=np.float32)
        px_buf = np.zeros(n, dtype=np.int32)
        t0 = time.time()
        report_every = max(1, n // 10)
        for i in range(n):
            mask, iou = infer_one(model, processor, us[i], args.device)
            side['data/mask'][i] = mask
            iou_buf[i] = iou
            px_buf[i] = int(mask.sum())
            if (i + 1) % report_every == 0:
                elapsed = time.time() - t0
                eta = elapsed * (n - i - 1) / (i + 1)
                print(f'  [{i + 1:4d}/{n}] {elapsed:5.0f}s  eta {eta:.0f}s  iou_mean={iou_buf[:i + 1].mean():.3f}')
        side['data/iou_pred'][:] = iou_buf
        side['data/mask_px'][:] = px_buf
        elapsed = time.time() - t0
        print(f'  done in {elapsed / 60:.1f} min  ({n / elapsed:.1f} fps)')
        print(f'  → {out_path}')
        rows = per_episode_stats(iou_buf, px_buf, ends, source)
        summary_rows.extend(rows)
        overall_iou.extend(iou_buf.tolist())
        if not args.skip_viz:
            render_samples(src_path, side, args.out_dir / f'qc_samples_{source}.png')
    iou_all = np.array(overall_iou, dtype=np.float32)
    print('\n========== summary ==========')
    print(f'  total frames inferred:     {len(iou_all)}')
    print(f'  iou_pred mean / median:    {iou_all.mean():.3f} / {np.median(iou_all):.3f}')
    print(f'  iou_pred p10 / p90:        {np.quantile(iou_all, 0.1):.3f} / {np.quantile(iou_all, 0.9):.3f}')
    print(f'  n high-conf (≥0.70):       {int((iou_all >= 0.7).sum()):4d}  ({100 * (iou_all >= 0.7).mean():.1f} %)')
    print(f'  n low-conf  (<0.50):       {int((iou_all < 0.5).sum()):4d}  ({100 * (iou_all < 0.5).mean():.1f} %)')
    print('\n  per-episode breakdown:')
    print(f"  {'src':6s} {'ep':>3s} {'n':>4s} {'mean':>6s} {'med':>6s} {'p10':>6s} {'p90':>6s} {'high70':>7s} {'low50':>6s} {'pxmed':>7s}")
    for r in summary_rows:
        print(f"  {r['source']:6s} {r['episode']:>3d} {r['n_frames']:>4d} {r['iou_pred_mean']:>6.3f} {r['iou_pred_median']:>6.3f} {r['iou_pred_p10']:>6.3f} {r['iou_pred_p90']:>6.3f} {r['n_high_conf_70']:>7d} {r['n_low_conf_50']:>6d} {r['mask_px_median']:>7d}")
    with (args.out_dir / 'inference_summary.json').open('w') as f:
        json.dump({'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'overall': {'n': int(len(iou_all)), 'iou_pred_mean': float(iou_all.mean()), 'iou_pred_median': float(np.median(iou_all)), 'iou_pred_p10': float(np.quantile(iou_all, 0.1)), 'iou_pred_p90': float(np.quantile(iou_all, 0.9)), 'n_high_conf_70': int((iou_all >= 0.7).sum()), 'n_low_conf_50': int((iou_all < 0.5).sum())}, 'per_episode': summary_rows}, f, indent=2)
    print(f"\n  → {args.out_dir / 'inference_summary.json'}")
if __name__ == '__main__':
    main()
