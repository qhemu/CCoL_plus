from __future__ import annotations
import argparse
import csv
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
HERE = Path(__file__).resolve().parent
_LOCAL_CKPT = HERE / 'checkpoints' / 'sam2.1-hiera-tiny'
DEFAULT_MODEL = str(_LOCAL_CKPT) if _LOCAL_CKPT.exists() else 'facebook/sam2.1-hiera-tiny'

class Sam2Predictor:

    def __init__(self, model_id: str=DEFAULT_MODEL, device: str='cuda' if torch.cuda.is_available() else 'cpu'):
        from transformers import Sam2Model, Sam2Processor
        print(f'[sam2] loading {model_id} on {device} ...', flush=True)
        t0 = time.time()
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(device).eval()
        self.device = device
        print(f'[sam2] loaded in {time.time() - t0:.1f}s', flush=True)

    @torch.no_grad()
    def predict(self, image_rgb: np.ndarray, points_xy: list[tuple[float, float]], labels: list[int]) -> tuple[np.ndarray, float]:
        if not points_xy:
            return (np.zeros(image_rgb.shape[:2], dtype=bool), 0.0)
        pil = Image.fromarray(image_rgb)
        inputs = self.processor(images=pil, input_points=[[[[float(x), float(y)] for x, y in points_xy]]], input_labels=[[[int(l) for l in labels]]], return_tensors='pt').to(self.device)
        out = self.model(**inputs, multimask_output=True)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), original_sizes=inputs['original_sizes'].cpu())[0]
        scores = out.iou_scores[0, 0].cpu().numpy()
        best = int(np.argmax(scores))
        return (masks[0, best].numpy().astype(bool), float(scores[best]))

def collect_clicks(image_rgb: np.ndarray, title: str) -> tuple[list[tuple[float, float]], list[int]]:
    points_xy: list[tuple[float, float]] = []
    labels: list[int] = []
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(image_rgb)
    ax.set_title(f'{title}\nLEFT=positive  RIGHT=negative  close window when done', fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    pos_artist = ax.scatter([], [], c='lime', marker='*', s=240, edgecolors='black', linewidths=1.2, zorder=5)
    neg_artist = ax.scatter([], [], c='red', marker='X', s=180, edgecolors='black', linewidths=1.2, zorder=5)

    def redraw() -> None:
        pos = np.array([p for p, l in zip(points_xy, labels) if l == 1])
        neg = np.array([p for p, l in zip(points_xy, labels) if l == 0])
        pos_artist.set_offsets(pos if len(pos) else np.empty((0, 2)))
        neg_artist.set_offsets(neg if len(neg) else np.empty((0, 2)))
        fig.canvas.draw_idle()

    def on_click(ev) -> None:
        if ev.inaxes is not ax or ev.xdata is None:
            return
        if ev.button == 1:
            points_xy.append((ev.xdata, ev.ydata))
            labels.append(1)
        elif ev.button == 3:
            points_xy.append((ev.xdata, ev.ydata))
            labels.append(0)
        elif ev.button == 2 and points_xy:
            points_xy.pop()
            labels.pop()
        redraw()
    fig.canvas.mpl_connect('button_press_event', on_click)
    plt.show(block=True)
    return (points_xy, labels)

def show_mask(image_rgb: np.ndarray, mask: np.ndarray, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(image_rgb)
    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay[mask] = [0.2, 0.9, 0.2, 0.45]
    ax.imshow(overlay)
    if mask.any():
        try:
            ax.contour(mask.astype(np.uint8), levels=[0.5], colors='lime', linewidths=1.5)
        except Exception:
            pass
    ax.set_title(f'{title}\n[close window, then choose y/r/s/q in terminal]', fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.show(block=True)

def parse_filter(f: str) -> callable:
    if not f:
        return lambda row: True
    if '==' in f:
        k, v = f.split('==', 1)
        k, v = (k.strip(), v.strip())
        return lambda row: str(row[k]) == v
    raise ValueError(f'unsupported filter syntax: {f}  (use key==value)')

def append_label_row(labels_csv: Path, row: dict) -> None:
    is_new = not labels_csv.exists()
    with labels_csv.open('a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            w.writeheader()
        w.writerow(row)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, default=HERE / 'manifest.csv')
    ap.add_argument('--frames_dir', type=Path, default=HERE / 'frames')
    ap.add_argument('--masks_dir', type=Path, default=HERE / 'masks')
    ap.add_argument('--labels_csv', type=Path, default=HERE / 'labels.csv')
    ap.add_argument('--model_id', type=str, default=DEFAULT_MODEL)
    ap.add_argument('--filter', type=str, default='', help="row filter, e.g. 'phase==longitudinal'")
    ap.add_argument('--shuffle', action='store_true', help='shuffle frame order (default: manifest order)')
    args = ap.parse_args()
    if not args.manifest.exists():
        sys.exit(f'manifest not found: {args.manifest}\n  → run scripts/cca_label/sample_reference_frames.py first')
    args.masks_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.manifest)
    keep = parse_filter(args.filter)
    rows = [r for _, r in df.iterrows() if keep(r)]
    if args.shuffle:
        np.random.default_rng(0).shuffle(rows)
    pending = []
    done = 0
    for r in rows:
        stem = Path(r['filename']).stem
        if (args.masks_dir / f'{stem}.npy').exists():
            done += 1
        else:
            pending.append(r)
    total = done + len(pending)
    print(f'[manifest] {total} frames match filter; {done} already labeled, {len(pending)} pending')
    if not pending:
        print('[done] nothing to do.')
        return
    predictor = Sam2Predictor(model_id=args.model_id)
    for i, row in enumerate(pending):
        stem = Path(row['filename']).stem
        mask_path = args.masks_dir / f'{stem}.npy'
        img_path = args.frames_dir / row['filename']
        if not img_path.exists():
            print(f'  [skip] missing image: {img_path}')
            continue
        img = np.array(Image.open(img_path).convert('RGB'))
        title = f"[{i + 1}/{len(pending)}]  {stem}  phase={row['phase']}  bright={row['brightness']:.0f}  contr={row['contrast']:.0f}"
        print(f'\n{title}')
        while True:
            pts, lbls = collect_clicks(img, title)
            if not pts:
                print('  no clicks → treating as SKIP')
                action = 's'
                mask = None
                score = 0.0
                break
            print(f'  clicks: pos={lbls.count(1)} neg={lbls.count(0)}, predicting...')
            mask, score = predictor.predict(img, pts, lbls)
            print(f'  predicted mask: {int(mask.sum())} px, iou_score={score:.3f}')
            show_mask(img, mask, f'{title}  mask_px={int(mask.sum())}  iou={score:.3f}')
            action = ''
            while action not in {'y', 'r', 's', 'q'}:
                action = input('  [y]accept [r]redo [s]skip [q]quit: ').strip().lower()
            if action != 'r':
                break
        if action == 'y' and mask is not None:
            np.save(mask_path, mask)
            append_label_row(args.labels_csv, {'filename': row['filename'], 'source': row['source'], 'episode': row['episode'], 'global_idx': row['global_idx'], 'phase': row['phase'], 'n_pos': lbls.count(1), 'n_neg': lbls.count(0), 'iou_score': round(score, 4), 'mask_px': int(mask.sum()), 'status': 'labeled'})
            print(f'  saved → {mask_path.name}')
        elif action == 's':
            append_label_row(args.labels_csv, {'filename': row['filename'], 'source': row['source'], 'episode': row['episode'], 'global_idx': row['global_idx'], 'phase': row['phase'], 'n_pos': 0, 'n_neg': 0, 'iou_score': 0.0, 'mask_px': 0, 'status': 'skipped'})
            print('  skipped (no mask saved)')
        elif action == 'q':
            print('[quit] stopping early')
            break
    print('\n[done]')
    if args.labels_csv.exists():
        ld = pd.read_csv(args.labels_csv)
        print(f"  total labeled: {(ld['status'] == 'labeled').sum()}")
        print(f"  total skipped: {(ld['status'] == 'skipped').sum()}")
if __name__ == '__main__':
    main()
