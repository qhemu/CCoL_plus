from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from finetune_sam2_decoder import DEFAULT_CKPT, DEFAULT_OUT, HERE, stratified_split, centroid_prompt, run_model, best_iou_pred_mask, iou_metric, set_seed

def overlay(ax, img, mask, color, title):
    ax.imshow(img)
    if mask is not None and mask.any():
        rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
        rgba[mask] = [*color, 0.45]
        ax.imshow(rgba)
        ax.contour(mask.astype(np.uint8), levels=[0.5], colors=[color], linewidths=1.2)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])

def main():
    set_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    from transformers import Sam2Model, Sam2Processor
    labels_df = pd.read_csv(HERE / 'labels.csv')
    labeled = labels_df[labels_df.status == 'labeled'].to_dict('records')
    _, val_rows = stratified_split(labeled, val_per_phase=2, seed=42)
    print('[load] zero-shot SAM2 ...')
    proc = Sam2Processor.from_pretrained(DEFAULT_CKPT)
    zs = Sam2Model.from_pretrained(DEFAULT_CKPT).to(device).eval()
    print('[load] fine-tuned SAM2 (overlay decoder) ...')
    ft = Sam2Model.from_pretrained(DEFAULT_CKPT).to(device).eval()
    ft_state = torch.load(DEFAULT_OUT / 'best_decoder.pt', map_location=device, weights_only=True)
    ft.mask_decoder.load_state_dict(ft_state)
    fig, axes = plt.subplots(len(val_rows), 3, figsize=(9, 3 * len(val_rows)))
    if len(val_rows) == 1:
        axes = axes[None, :]
    for row_i, r in enumerate(val_rows):
        stem = Path(r['filename']).stem
        img = np.array(Image.open(HERE / 'frames' / r['filename']).convert('RGB'))
        gt = np.load(HERE / 'masks' / f'{stem}.npy')
        pts, lbls = centroid_prompt(gt)
        with torch.no_grad():
            out_zs, in_zs = run_model(zs, proc, Image.fromarray(img), pts, lbls, device)
            out_ft, in_ft = run_model(ft, proc, Image.fromarray(img), pts, lbls, device)
        m_zs, _ = best_iou_pred_mask(out_zs, in_zs, proc)
        m_ft, _ = best_iou_pred_mask(out_ft, in_ft, proc)
        iou_zs = iou_metric(m_zs, gt)
        iou_ft = iou_metric(m_ft, gt)
        delta = iou_ft - iou_zs
        overlay(axes[row_i, 0], img, m_zs, (0.95, 0.3, 0.3), f"zero-shot  IoU={iou_zs:.3f}\n{stem}  ({r['phase']})")
        overlay(axes[row_i, 1], img, m_ft, (0.3, 0.85, 0.3), f'fine-tuned  IoU={iou_ft:.3f}  Δ={delta:+.3f}')
        overlay(axes[row_i, 2], img, gt, (0.3, 0.55, 0.95), f'hand label  ({int(gt.sum())} px)')
    fig.suptitle('CCA mask: zero-shot SAM2 vs fine-tuned vs hand label (centroid-prompt eval)', fontsize=11)
    fig.tight_layout()
    out = HERE / 'qc_zs_vs_ft.png'
    fig.savefig(out, dpi=110, bbox_inches='tight')
    print(f'saved: {out}')
if __name__ == '__main__':
    main()
