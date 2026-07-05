from __future__ import annotations
import argparse
import csv
from pathlib import Path
import numpy as np
import zarr
from PIL import Image
ZARRS = {'demo': '/path/to/carotid_data/carotid_demo.zarr', 'val': '/path/to/carotid_data/carotid_val.zarr'}
PHASES = [(0, 83, 'transverse_a'), (83, 166, 'transverse_b'), (166, 250, 'longitudinal')]
N_PER_PHASE = 2
CONTACT_LOSS_BRIGHTNESS = 35.0

def gray_stats(img_uint8: np.ndarray) -> tuple[float, float]:
    if img_uint8.ndim == 3:
        gray = img_uint8.mean(axis=-1)
    else:
        gray = img_uint8
    return (float(gray.mean()), float(gray.std()))

def pick_phase_frames(stats: list[tuple[int, float, float]], n: int) -> list[int]:
    if not stats or n <= 0:
        return []
    stats_sorted = sorted(stats, key=lambda x: x[1])
    if n >= len(stats_sorted):
        return [s[0] for s in stats_sorted]
    qs = [(i + 0.5) / n for i in range(n)]
    return [stats_sorted[int(q * len(stats_sorted))][0] for q in qs]

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', type=Path, default=Path(__file__).resolve().parent / 'frames')
    ap.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parent / 'manifest.csv')
    ap.add_argument('--n_per_phase', type=int, default=N_PER_PHASE)
    ap.add_argument('--contact_loss_brightness', type=float, default=CONTACT_LOSS_BRIGHTNESS, help='frames with mean(gray) below this are eligible for the per-episode contact-loss slot')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for source, zpath in ZARRS.items():
        z = zarr.open(zpath, 'r')
        us = z['data/us_img']
        ends = list(z['meta/episode_ends'][:])
        starts = [0] + ends[:-1]
        for ep_id, (s, e) in enumerate(zip(starts, ends)):
            print(f'[{source}] ep{ep_id}: frames {s}..{e - 1}')
            ep_stats: list[tuple[int, float, float]] = []
            for gi in range(s, e):
                m, sd = gray_stats(us[gi])
                ep_stats.append((gi, m, sd))
            picks: list[tuple[int, str]] = []
            for ph_lo, ph_hi, ph_name in PHASES:
                ph_global_lo = s + ph_lo
                ph_global_hi = s + min(ph_hi, e - s)
                phase_stats = [t for t in ep_stats if ph_global_lo <= t[0] < ph_global_hi]
                for gi in pick_phase_frames(phase_stats, args.n_per_phase):
                    picks.append((gi, ph_name))
            picked_set = {gi for gi, _ in picks}
            cl_candidates = [t for t in ep_stats if t[1] < args.contact_loss_brightness and t[0] not in picked_set]
            if cl_candidates:
                cl_candidates.sort(key=lambda x: x[1])
                gi_dark = cl_candidates[0][0]
                picks.append((gi_dark, 'contact_loss'))
            for gi, ph_name in picks:
                m, sd = next((t[1:] for t in ep_stats if t[0] == gi))
                fname = f'{source}_ep{ep_id:02d}_idx{gi:04d}.png'
                Image.fromarray(us[gi]).save(args.out_dir / fname)
                rows.append({'filename': fname, 'source': source, 'episode': ep_id, 'global_idx': gi, 'frame_in_ep': gi - s, 'phase': ph_name, 'brightness': round(m, 2), 'contrast': round(sd, 2)})
    fields = ['filename', 'source', 'episode', 'global_idx', 'frame_in_ep', 'phase', 'brightness', 'contrast']
    with args.manifest.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'\n[done] {len(rows)} reference frames written to {args.out_dir}')
    print(f'[done] manifest: {args.manifest}')
    by_phase: dict[str, int] = {}
    for r in rows:
        by_phase[r['phase']] = by_phase.get(r['phase'], 0) + 1
    for ph, n in sorted(by_phase.items()):
        print(f'  {ph:18s} {n}')
if __name__ == '__main__':
    main()
