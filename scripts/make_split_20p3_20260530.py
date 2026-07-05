from __future__ import annotations
import argparse
import shutil
import sys
from pathlib import Path
import numpy as np
import zarr
from termcolor import cprint
DATA_ROOT = Path('/path/to/carotid_data')
SRC_TRAIN = DATA_ROOT / 'carotid_demo.zarr'
SRC_VAL = DATA_ROOT / 'carotid_val.zarr'
OUT_DIR = DATA_ROOT / 'v1' / 'split_20p3'
VAL_DEMOS = ['20260509_154121_ok_qxx', '20260515_212100_ok_qxx', '20260520_105206_ok_qxx']
KEYS = ['state', 'action', 'wrench', 'point_cloud', 'img', 'depth', 'us_img']
DTYPES = {'state': 'float32', 'action': 'float32', 'wrench': 'float32', 'point_cloud': 'float32', 'img': 'uint8', 'depth': 'float64', 'us_img': 'uint8'}
OUTLIER_MULT = 3.0
HARD_CEIL_MM = 30.0
EXPECT_TRAIN, EXPECT_VAL = (20, 3)

def load_episodes_with_names(zpath: Path):
    if not zpath.exists():
        raise SystemExit(f'source zarr missing: {zpath}')
    r = zarr.open(str(zpath), 'r')
    arrays = {k: r[f'data/{k}'][:] for k in KEYS}
    ep_ends = r['meta/episode_ends'][:]
    starts = np.concatenate([[0], ep_ends[:-1]])
    prov = r.attrs.get('calib_provenance', None)
    n_ep = len(ep_ends)
    if prov is None or len(prov) != n_ep:
        raise SystemExit(f'{zpath} has no usable calib_provenance (got {(None if prov is None else len(prov))} for {n_ep} episodes); cannot map episode->demo name for a safe regroup. Rebuild from raw with --calib_manifest (see header fallback) instead.')
    out = []
    for i, (s, e) in enumerate(zip(starts, ep_ends)):
        name = str(prov[i][0])
        calib = str(prov[i][1]) if len(prov[i]) > 1 else '<unknown>'
        out.append((name, calib, {k: arrays[k][s:e] for k in KEYS}))
    return out

def write_zarr(eps, out_path: Path, label: str, force: bool):
    if out_path.exists():
        if not force:
            raise SystemExit(f'{out_path} exists; pass --force to overwrite')
        cprint(f'[{label}] removing existing {out_path}', 'yellow')
        shutil.rmtree(out_path)
    arrays = {k: np.concatenate([ep[k] for _, _, ep in eps], axis=0) for k in KEYS}
    ep_ends = np.cumsum([ep['state'].shape[0] for _, _, ep in eps]).astype(np.int64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.group(str(out_path))
    data = root.create_group('data')
    meta = root.create_group('meta')
    comp = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
    for k in KEYS:
        chunks = (100,) + arrays[k].shape[1:]
        data.create_dataset(k, data=arrays[k], chunks=chunks, dtype=DTYPES[k], overwrite=True, compressor=comp)
    meta.create_dataset('episode_ends', data=ep_ends, chunks=(100,), dtype='int64', overwrite=True, compressor=comp)
    root.attrs['calib_provenance'] = [[name, calib] for name, calib, _ in eps]
    root.attrs['split_provenance'] = {'made_by': 'make_split_20p3_20260530.py', 'label': label, 'regrouped_from': [str(SRC_TRAIN), str(SRC_VAL)], 'val_demos': VAL_DEMOS}
    cprint(f'[{label}] wrote {out_path}: {len(eps)} ep, {int(ep_ends[-1])} frames', 'green')

def sanity_check(eps, label: str) -> bool:
    ok = True
    cprint(f'\n[{label}] stitch/teleport sanity ({len(eps)} episodes; flag step > {OUTLIER_MULT}x episode-p95 or > {HARD_CEIL_MM} mm):', 'cyan')
    for name, _, ep in eps:
        xyz = ep['action'][:, :3].astype(np.float64)
        if len(xyz) < 2:
            cprint(f'  {name}: <2 frames?!', 'red')
            ok = False
            continue
        step_mm = 1000.0 * np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        p95 = float(np.percentile(step_mm, 95))
        thr = OUTLIER_MULT * max(p95, 1.0)
        n_bad = int(((step_mm > thr) | (step_mm > HARD_CEIL_MM)).sum())
        tag = 'OK' if n_bad == 0 else f'!! {n_bad} outlier steps (> {thr:.1f} mm)'
        cprint(f'  {name:32s} {len(xyz):4d}f  med={np.median(step_mm):5.2f} p95={p95:5.2f} max={step_mm.max():6.2f} mm   {tag}', 'green' if n_bad == 0 else 'red')
        ok = ok and n_bad == 0
    return ok

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true', help='print plan + sanity, write nothing')
    ap.add_argument('--force', action='store_true', help='overwrite existing output zarrs')
    args = ap.parse_args()
    dry_run = getattr(args, 'dry_run')
    all_eps = load_episodes_with_names(SRC_TRAIN) + load_episodes_with_names(SRC_VAL)
    names = [n for n, _, _ in all_eps]
    cprint(f'loaded {len(all_eps)} episodes from clean source zarrs', 'cyan')
    if len(all_eps) != EXPECT_TRAIN + EXPECT_VAL:
        cprint(f'WARNING: expected {EXPECT_TRAIN + EXPECT_VAL} episodes, got {len(all_eps)}', 'yellow')
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise SystemExit(f'duplicate demo names across source zarrs: {dup}')
    missing = [v for v in VAL_DEMOS if v not in names]
    if missing:
        raise SystemExit(f'chosen val demos not found in sources: {missing}\navailable demo names:\n  ' + '\n  '.join(sorted(names)))
    val_eps = [t for t in all_eps if t[0] in VAL_DEMOS]
    train_eps = [t for t in all_eps if t[0] not in VAL_DEMOS]
    cprint('\n=== Plan (20/3 split) ===', 'magenta')
    cprint(f'VAL ({len(val_eps)}):', 'magenta')
    for n, c, ep in val_eps:
        cprint(f"   {n:32s} {ep['state'].shape[0]:4d} frames  calib={Path(c).name}", 'magenta')
    cprint(f'TRAIN ({len(train_eps)}):', 'magenta')
    for n, c, ep in train_eps:
        cprint(f"   {n:32s} {ep['state'].shape[0]:4d} frames  calib={Path(c).name}", 'magenta')
    if len(train_eps) != EXPECT_TRAIN or len(val_eps) != EXPECT_VAL:
        raise SystemExit(f'split is {len(train_eps)}/{len(val_eps)}, expected {EXPECT_TRAIN}/{EXPECT_VAL} - check VAL_DEMOS')
    ok = sanity_check(train_eps, 'train')
    ok = sanity_check(val_eps, 'val') and ok
    if not ok:
        cprint('\n!! teleport/stitch sanity FAILED - NOT writing. Investigate above.', 'red')
        sys.exit(2)
    if dry_run:
        cprint('\n--dry-run: plan + sanity OK, nothing written.', 'cyan')
        return
    write_zarr(train_eps, OUT_DIR / 'carotid_demo.zarr', 'train', args.force)
    write_zarr(val_eps, OUT_DIR / 'carotid_val.zarr', 'val', args.force)
    cprint(f'\n=== DONE - 20/3 split at {OUT_DIR} ===', 'green')
    cprint(f"train: {OUT_DIR / 'carotid_demo.zarr'}", 'green')
    cprint(f"val:   {OUT_DIR / 'carotid_val.zarr'}", 'green')
if __name__ == '__main__':
    main()
