from __future__ import annotations
import argparse
import csv
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torchvision
import zarr
OUT_DIR = Path('/path/to/CCoL_plus/scripts/training_runs/us_guidance_head_20260511')
DEMO_ZARR = '/path/to/carotid_data/carotid_demo_5plus1.zarr'
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
DEMO_SIDECAR = '/path/to/CCoL_plus/scripts/cca_label/inference_output/cca_masks_demo.zarr'
VAL_SIDECAR = '/path/to/CCoL_plus/scripts/cca_label/inference_output/cca_masks_val.zarr'
IMG_SIZE = 224
QUALITY_KEEP = {0, 1}

class UsGuidanceDataset(torch.utils.data.Dataset):

    def __init__(self, policy_zarr_path: str, sidecar_zarr_path: str):
        self.us = zarr.open(policy_zarr_path, mode='r')['data']['us_img']
        side = zarr.open(sidecar_zarr_path, mode='r')['data']
        masks = side['mask_clean']
        quality = side['quality_flag']
        T = self.us.shape[0]
        assert masks.shape[0] == T, f'sidecar T mismatch: {masks.shape[0]} vs {T}'
        masks_np = masks[:]
        quality_np = quality[:]
        cols = np.arange(IMG_SIZE)[None, None, :]
        mask_sum = masks_np.sum(axis=(1, 2))
        col_sum = (masks_np * cols).sum(axis=(1, 2))
        with np.errstate(invalid='ignore'):
            centerline_px = np.where(mask_sum > 0, col_sum / mask_sum, np.nan)
        centerline_norm = 2.0 * centerline_px / (IMG_SIZE - 1) - 1.0
        keep_mask = np.isin(quality_np, list(QUALITY_KEEP)) & ~np.isnan(centerline_norm)
        self.indices = np.where(keep_mask)[0].astype(np.int64)
        self.centerlines = centerline_norm.astype(np.float32)
        print(f'  [{Path(policy_zarr_path).name}] {len(self.indices)}/{T} usable frames (quality_keep + non-NaN centerline)')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = int(self.indices[idx])
        img = self.us[i]
        img_t = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        img_t = (img_t - mean) / std
        target = torch.tensor(self.centerlines[i], dtype=torch.float32)
        return (img_t, target)

class UsCenterlineHead(nn.Module):

    def __init__(self, freeze_backbone: bool=True):
        super().__init__()
        resnet = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.1), nn.Linear(256, 1), nn.Tanh())

    def forward(self, x):
        with torch.set_grad_enabled(self.training and any((p.requires_grad for p in self.backbone.parameters()))):
            feat = self.backbone(x)
        return self.head(feat).squeeze(-1)

def train_loop(train_ds, val_ds, model, device, epochs=50, lr=0.001, batch_size=32, out_dir: Path=OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    model = model.to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.0001)
    loss_fn = nn.MSELoss()
    log_path = out_dir / 'train_log.csv'
    with open(log_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_mae_norm', 'val_mae_pixels'])
    best_val = float('inf')
    for ep in range(epochs):
        model.train()
        train_loss_sum, n_train = (0.0, 0)
        for img, target in train_loader:
            img, target = (img.to(device), target.to(device))
            pred = model(img)
            loss = loss_fn(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * img.shape[0]
            n_train += img.shape[0]
        train_loss = train_loss_sum / n_train
        model.eval()
        val_loss_sum, n_val, mae_norm_sum = (0.0, 0, 0.0)
        with torch.no_grad():
            for img, target in val_loader:
                img, target = (img.to(device), target.to(device))
                pred = model(img)
                val_loss_sum += loss_fn(pred, target).item() * img.shape[0]
                mae_norm_sum += (pred - target).abs().sum().item()
                n_val += img.shape[0]
        val_loss = val_loss_sum / n_val
        mae_norm = mae_norm_sum / n_val
        mae_pixels = mae_norm * (IMG_SIZE - 1) / 2.0
        with open(log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([ep, f'{train_loss:.6f}', f'{val_loss:.6f}', f'{mae_norm:.4f}', f'{mae_pixels:.2f}'])
        print(f'  ep {ep:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  val_mae={mae_pixels:5.2f} px')
        if val_loss < best_val:
            best_val = val_loss
            torch.save({'epoch': ep, 'head_state_dict': model.head.state_dict(), 'val_loss': val_loss, 'val_mae_pixels': mae_pixels, 'img_size': IMG_SIZE}, out_dir / 'best_head.pt')
    print(f"  best val_loss={best_val:.4f}, saved to {out_dir / 'best_head.pt'}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=0.001)
    args = p.parse_args()
    print('=== Loading datasets ===')
    train_ds = UsGuidanceDataset(DEMO_ZARR, DEMO_SIDECAR)
    val_ds = UsGuidanceDataset(VAL_ZARR, VAL_SIDECAR)
    print(f'  train: {len(train_ds)}, val: {len(val_ds)}')
    print('\n=== Building model ===')
    model = UsCenterlineHead(freeze_backbone=True)
    n_train_params = sum((p.numel() for p in model.parameters() if p.requires_grad))
    print(f'  trainable params: {n_train_params:,} (backbone frozen)')
    print(f'\n=== Training {args.epochs} epochs on {args.device} ===')
    train_loop(train_ds, val_ds, model, args.device, epochs=args.epochs, lr=args.lr, batch_size=args.batch)
    print(f'\n=== Done. Output: {OUT_DIR} ===')
if __name__ == '__main__':
    main()
