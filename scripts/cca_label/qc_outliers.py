from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / 'labels.csv')
labeled = df[df.status == 'labeled'].sort_values('iou_score').head(6)
fig, axes = plt.subplots(2, 6, figsize=(16, 6))
for col, (_, r) in enumerate(labeled.iterrows()):
    img = np.array(Image.open(HERE / 'frames' / r.filename).convert('RGB'))
    mask = np.load(HERE / 'masks' / f'{Path(r.filename).stem}.npy')
    axes[0, col].imshow(img)
    axes[0, col].set_title(f'{r.filename}\nphase={r.phase}', fontsize=8)
    axes[0, col].set_xticks([])
    axes[0, col].set_yticks([])
    axes[1, col].imshow(img)
    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay[mask] = [0.2, 0.9, 0.2, 0.5]
    axes[1, col].imshow(overlay)
    if mask.any():
        axes[1, col].contour(mask.astype(np.uint8), levels=[0.5], colors='lime', linewidths=1.0)
    axes[1, col].set_title(f'clicks={r.n_pos}+{r.n_neg}neg  iou={r.iou_score:.2f}\nmask_px={r.mask_px}', fontsize=8)
    axes[1, col].set_xticks([])
    axes[1, col].set_yticks([])
axes[0, 0].set_ylabel('original', fontsize=10)
axes[1, 0].set_ylabel('with mask', fontsize=10)
fig.suptitle('CCA hand-labeling QC: 6 lowest-IoU labeled frames', fontsize=12)
fig.tight_layout()
out = HERE / 'qc_outliers.png'
fig.savefig(out, dpi=110)
print(f'saved: {out}')
