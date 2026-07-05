from __future__ import annotations
import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
HERE = Path(__file__).resolve().parent
DEFAULT_CKPT = HERE / 'checkpoints' / 'sam2.1-hiera-tiny'
DEFAULT_OUT = HERE / 'finetuned_sam2'

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def stratified_split(rows: list[dict], val_per_phase: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    by_phase: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_phase[r['phase']].append(r)
    train, val = ([], [])
    for phase, items in by_phase.items():
        rng.shuffle(items)
        if len(items) > val_per_phase:
            val.extend(items[:val_per_phase])
            train.extend(items[val_per_phase:])
        else:
            train.extend(items)
    return (train, val)

def sample_train_prompts(mask: np.ndarray, n_pos_max: int, neg_prob: float, rng: np.random.Generator) -> tuple[list[tuple[float, float]], list[int]]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return ([], [])
    n_pos = int(rng.integers(1, n_pos_max + 1))
    idx = rng.choice(len(ys), size=min(n_pos, len(ys)), replace=False)
    xy = [(float(xs[i]), float(ys[i])) for i in idx]
    labels = [1] * len(xy)
    if rng.random() < neg_prob:
        H, W = mask.shape
        for _ in range(30):
            x = float(rng.integers(0, W))
            y = float(rng.integers(0, H))
            if not mask[int(y), int(x)]:
                xy.append((x, y))
                labels.append(0)
                break
    return (xy, labels)

def centroid_prompt(mask: np.ndarray) -> tuple[list[tuple[float, float]], list[int]]:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return ([], [])
    return ([(float(xs.mean()), float(ys.mean()))], [1])

def dice_loss(logit: torch.Tensor, gt: torch.Tensor, eps: float=1.0) -> torch.Tensor:
    p = torch.sigmoid(logit)
    num = 2 * (p * gt).sum() + eps
    den = p.sum() + gt.sum() + eps
    return 1 - num / den

def focal_loss(logit: torch.Tensor, gt: torch.Tensor, alpha: float=0.25, gamma: float=2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logit, gt, reduction='none')
    p = torch.sigmoid(logit)
    pt = p * gt + (1 - p) * (1 - gt)
    a_t = alpha * gt + (1 - alpha) * (1 - gt)
    return (a_t * (1 - pt).pow(gamma) * bce).mean()

def iou_metric(pred_bool: np.ndarray, gt_bool: np.ndarray) -> float:
    inter = np.logical_and(pred_bool, gt_bool).sum()
    union = np.logical_or(pred_bool, gt_bool).sum()
    return float(inter / union) if union > 0 else 0.0

def run_model(model, processor, image_pil: Image.Image, points_xy: list[tuple[float, float]], labels: list[int], device: str):
    inputs = processor(images=image_pil, input_points=[[[[float(x), float(y)] for x, y in points_xy]]], input_labels=[[[int(l) for l in labels]]], return_tensors='pt').to(device)
    out = model(**inputs, multimask_output=True)
    return (out, inputs)

def best_iou_pred_mask(out, inputs, processor) -> tuple[np.ndarray, int]:
    masks = processor.post_process_masks(out.pred_masks.detach().cpu(), original_sizes=inputs['original_sizes'].cpu())[0]
    iou_pred = out.iou_scores[0, 0].detach().cpu().numpy()
    best = int(np.argmax(iou_pred))
    return (masks[0, best].numpy().astype(bool), best)

def compute_loss(out, gt_mask_np: np.ndarray, device: str, focal_w: float, dice_w: float, iou_w: float) -> tuple[torch.Tensor, float]:
    H, W = gt_mask_np.shape
    logits = F.interpolate(out.pred_masks[0], size=(H, W), mode='bilinear', align_corners=False)
    gt = torch.from_numpy(gt_mask_np.astype(np.float32)).to(device)
    cand_losses = []
    cand_ious = []
    for i in range(3):
        lf = focal_loss(logits[0, i], gt)
        ld = dice_loss(logits[0, i], gt)
        cand_losses.append(focal_w * lf + dice_w * ld)
        with torch.no_grad():
            pred_bool = (logits[0, i] > 0).cpu().numpy()
            cand_ious.append(iou_metric(pred_bool, gt_mask_np))
    cand_losses_t = torch.stack(cand_losses)
    best_idx = int(cand_losses_t.detach().argmin().item())
    seg_loss = cand_losses_t[best_idx]
    iou_pred = out.iou_scores[0, 0]
    iou_target = torch.tensor(cand_ious, device=device, dtype=torch.float32)
    iou_pred_loss = F.mse_loss(iou_pred, iou_target)
    return (seg_loss + iou_w * iou_pred_loss, cand_ious[best_idx])

def train_one_epoch(model, processor, train_rows, frames_dir, masks_dir, optimizer, device, focal_w, dice_w, iou_w, n_pos_max, neg_prob, rng) -> tuple[float, float]:
    model.train()
    losses, ious = ([], [])
    order = list(range(len(train_rows)))
    rng.shuffle(order)
    for k in order:
        r = train_rows[k]
        stem = Path(r['filename']).stem
        img = Image.open(frames_dir / r['filename']).convert('RGB')
        mask = np.load(masks_dir / f'{stem}.npy')
        if mask.sum() == 0:
            continue
        pts, lbls = sample_train_prompts(mask, n_pos_max, neg_prob, rng)
        if not pts:
            continue
        optimizer.zero_grad(set_to_none=True)
        out, inputs = run_model(model, processor, img, pts, lbls, device)
        loss, picked_iou = compute_loss(out, mask, device, focal_w=focal_w, dice_w=dice_w, iou_w=iou_w)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        ious.append(picked_iou)
    return (float(np.mean(losses)), float(np.mean(ious)))

@torch.no_grad()
def eval_loop(model, processor, val_rows, frames_dir, masks_dir, device) -> dict:
    model.eval()
    per_phase = defaultdict(list)
    rows_out = []
    for r in val_rows:
        stem = Path(r['filename']).stem
        img = Image.open(frames_dir / r['filename']).convert('RGB')
        mask = np.load(masks_dir / f'{stem}.npy')
        if mask.sum() == 0:
            continue
        pts, lbls = centroid_prompt(mask)
        out, inputs = run_model(model, processor, img, pts, lbls, device)
        pred_bool, chosen = best_iou_pred_mask(out, inputs, processor)
        iou = iou_metric(pred_bool, mask)
        per_phase[r['phase']].append(iou)
        rows_out.append({'filename': r['filename'], 'phase': r['phase'], 'iou': round(iou, 4)})
    summary = {'n': sum((len(v) for v in per_phase.values())), 'mean': float(np.mean([i for v in per_phase.values() for i in v])), 'per_phase_mean': {p: float(np.mean(v)) for p, v in per_phase.items()}, 'per_phase_n': {p: len(v) for p, v in per_phase.items()}, 'rows': rows_out}
    return summary

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, default=DEFAULT_CKPT)
    ap.add_argument('--out_dir', type=Path, default=DEFAULT_OUT)
    ap.add_argument('--manifest', type=Path, default=HERE / 'manifest.csv')
    ap.add_argument('--labels', type=Path, default=HERE / 'labels.csv')
    ap.add_argument('--frames', type=Path, default=HERE / 'frames')
    ap.add_argument('--masks', type=Path, default=HERE / 'masks')
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--lr', type=float, default=0.0001)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--val_per_phase', type=int, default=2)
    ap.add_argument('--n_pos_max', type=int, default=3)
    ap.add_argument('--neg_prob', type=float, default=0.5)
    ap.add_argument('--focal_w', type=float, default=20.0)
    ap.add_argument('--dice_w', type=float, default=1.0)
    ap.add_argument('--iou_w', type=float, default=1.0)
    ap.add_argument('--eval_every', type=int, default=5)
    ap.add_argument('--patience', type=int, default=8, help='early-stop after this many evals without improvement')
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    labels_df = pd.read_csv(args.labels)
    labeled = labels_df[labels_df.status == 'labeled'].to_dict('records')
    print(f'[data] {len(labeled)} labeled frames')
    train_rows, val_rows = stratified_split(labeled, val_per_phase=args.val_per_phase, seed=args.seed)
    print(f'[data] split: {len(train_rows)} train / {len(val_rows)} val')
    train_phases = defaultdict(int)
    val_phases = defaultdict(int)
    for r in train_rows:
        train_phases[r['phase']] += 1
    for r in val_rows:
        val_phases[r['phase']] += 1
    print(f'[data] train phases: {dict(train_phases)}')
    print(f'[data] val   phases: {dict(val_phases)}')
    from transformers import Sam2Model, Sam2Processor
    print(f'[model] loading {args.ckpt}')
    processor = Sam2Processor.from_pretrained(args.ckpt)
    model = Sam2Model.from_pretrained(args.ckpt).to(args.device)
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith('mask_decoder.')
    n_train = sum((p.numel() for p in model.parameters() if p.requires_grad))
    n_total = sum((p.numel() for p in model.parameters()))
    print(f'[model] trainable: {n_train / 1000000.0:.2f} M / total {n_total / 1000000.0:.2f} M')
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
    print('\n[eval] zero-shot SAM2 baseline (before fine-tune):')
    base = eval_loop(model, processor, val_rows, args.frames, args.masks, args.device)
    print(f"       val IoU mean = {base['mean']:.4f}  (n={base['n']})")
    for p, v in base['per_phase_mean'].items():
        print(f"         {p:18s} {v:.4f}  (n={base['per_phase_n'][p]})")
    rng = np.random.default_rng(args.seed)
    history = {'train_loss': [], 'train_picked_iou': [], 'val_iou_mean': [], 'val_iou_per_phase': [], 'epoch': [], 'lr': []}
    best = {'epoch': 0, 'val_iou_mean': -1.0, 'report': None}
    no_improve = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        loss_mean, train_iou = train_one_epoch(model, processor, train_rows, args.frames, args.masks, optimizer, args.device, args.focal_w, args.dice_w, args.iou_w, args.n_pos_max, args.neg_prob, rng)
        scheduler.step()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            rep = eval_loop(model, processor, val_rows, args.frames, args.masks, args.device)
            history['train_loss'].append(loss_mean)
            history['train_picked_iou'].append(train_iou)
            history['val_iou_mean'].append(rep['mean'])
            history['val_iou_per_phase'].append(rep['per_phase_mean'])
            history['epoch'].append(epoch)
            history['lr'].append(optimizer.param_groups[0]['lr'])
            improved = rep['mean'] > best['val_iou_mean']
            tag = '  *' if improved else ''
            elapsed = time.time() - t0
            phase_str = ' '.join((f'{p[:3]}={v:.2f}' for p, v in rep['per_phase_mean'].items()))
            print(f"[ep{epoch:3d}/{args.epochs}] loss={loss_mean:.3f} train_iou={train_iou:.3f}  val_iou={rep['mean']:.4f} ({phase_str})  t={elapsed:.0f}s{tag}")
            if improved:
                best = {'epoch': epoch, 'val_iou_mean': rep['mean'], 'report': rep}
                torch.save(model.mask_decoder.state_dict(), args.out_dir / 'best_decoder.pt')
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f'[early-stop] no improvement for {args.patience} evals, stopping at ep{epoch}')
                    break
    elapsed_min = (time.time() - t0) / 60.0
    final_report = {'wall_clock_min': round(elapsed_min, 2), 'best_epoch': best['epoch'], 'best_val_iou_mean': best['val_iou_mean'], 'best_val_per_phase': best['report']['per_phase_mean'] if best['report'] else None, 'best_val_rows': best['report']['rows'] if best['report'] else None, 'zero_shot_baseline': {'mean': base['mean'], 'per_phase_mean': base['per_phase_mean']}, 'improvement_over_zero_shot': best['val_iou_mean'] - base['mean'] if best['report'] else None, 'n_train': len(train_rows), 'n_val': len(val_rows), 'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    with (args.out_dir / 'eval_report.json').open('w') as f:
        json.dump(final_report, f, indent=2, default=str)
    with (args.out_dir / 'train_curve.json').open('w') as f:
        json.dump(history, f, indent=2, default=str)
    print('\n========== final ==========')
    print(f'  wall-clock:           {elapsed_min:.1f} min')
    print(f"  best epoch:           {best['epoch']}")
    print(f"  best val IoU mean:    {best['val_iou_mean']:.4f}")
    print(f"  zero-shot baseline:   {base['mean']:.4f}")
    print(f"  improvement:          +{best['val_iou_mean'] - base['mean']:.4f}")
    if best['report']:
        for p, v in best['report']['per_phase_mean'].items():
            print(f'    {p:18s} val IoU = {v:.4f}')
    print(f'\n  saved to {args.out_dir}/')
    print(f'    best_decoder.pt   ({4.22:.1f} M params, mask_decoder only)')
    print(f'    eval_report.json')
    print(f'    train_curve.json')
    threshold = 0.75
    if best['val_iou_mean'] >= threshold:
        print(f'\n  ✓ ≥ {threshold} → cleared to run on full v0 corpus')
    else:
        print(f'\n  ✗ < {threshold} → diagnose before full-corpus inference')
if __name__ == '__main__':
    main()
