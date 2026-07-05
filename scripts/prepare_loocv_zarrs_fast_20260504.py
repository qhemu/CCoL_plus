from __future__ import annotations
import shutil
from pathlib import Path
import numpy as np
import zarr
from termcolor import cprint
DATA_ROOT = Path('/path/to/carotid_data')
SRC_TRAIN = DATA_ROOT / 'carotid_demo.zarr'
SRC_VAL = DATA_ROOT / 'carotid_val.zarr'
LOOCV_ROOT = DATA_ROOT / 'loocv'
DEMO_ORDER = ['20260428_110244_ok_qxx', '20260428_164606_ok_qxx', '20260428_171945_ok_qxx', '20260428_195348_ok_qxx', '20260428_205502_ok_qxx', '20260428_102409_ok_qxx']

def load_episodes(zpath: Path):
    r = zarr.open(str(zpath), 'r')
    keys = ['state', 'action', 'wrench', 'point_cloud', 'img', 'depth', 'us_img']
    arrays = {k: r[f'data/{k}'][:] for k in keys}
    ep_ends = r['meta/episode_ends'][:]
    starts = np.concatenate([[0], ep_ends[:-1]])
    eps = []
    for s, e in zip(starts, ep_ends):
        eps.append({k: arrays[k][s:e] for k in keys})
    return eps

def write_zarr(eps_list, out_path: Path, label: str):
    if out_path.exists():
        cprint(f'[{label}] removing {out_path}', 'yellow')
        shutil.rmtree(out_path)
    keys = list(eps_list[0].keys())
    arrays = {k: np.concatenate([e[k] for e in eps_list], axis=0) for k in keys}
    ep_ends = np.cumsum([e['state'].shape[0] for e in eps_list]).astype(np.int64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.group(str(out_path))
    data = root.create_group('data')
    meta = root.create_group('meta')
    comp = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
    chunks_for = {'state': (100, arrays['state'].shape[1]), 'action': (100, arrays['action'].shape[1]), 'wrench': (100, arrays['wrench'].shape[1]), 'point_cloud': (100,) + arrays['point_cloud'].shape[1:], 'img': (100,) + arrays['img'].shape[1:], 'depth': (100,) + arrays['depth'].shape[1:], 'us_img': (100,) + arrays['us_img'].shape[1:]}
    dtypes = {'state': 'float32', 'action': 'float32', 'wrench': 'float32', 'point_cloud': 'float32', 'img': 'uint8', 'depth': 'float64', 'us_img': 'uint8'}
    for k in keys:
        data.create_dataset(k, data=arrays[k], chunks=chunks_for[k], dtype=dtypes[k], overwrite=True, compressor=comp)
    meta.create_dataset('episode_ends', data=ep_ends, chunks=(100,), dtype='int64', overwrite=True, compressor=comp)
    cprint(f'[{label}] wrote {out_path}: {len(eps_list)} ep, {int(ep_ends[-1])} frames, ep_ends={ep_ends.tolist()}', 'green')

def main():
    cprint(f'Loading source zarrs...', 'cyan')
    train_eps = load_episodes(SRC_TRAIN)
    val_eps = load_episodes(SRC_VAL)
    all_eps = train_eps + val_eps
    assert len(all_eps) == 6, f'expected 6 demos total, got {len(all_eps)}'
    cprint(f'  loaded {len(all_eps)} episodes:', 'cyan')
    for i, (name, ep) in enumerate(zip(DEMO_ORDER, all_eps)):
        cprint(f"   ep{i}  {name}  {ep['state'].shape[0]} frames", 'cyan')
    LOOCV_ROOT.mkdir(parents=True, exist_ok=True)
    for k in range(6):
        cprint(f'\n=== fold {k}: val = ep{k} ({DEMO_ORDER[k]}) ===', 'magenta')
        train_for_fold = [ep for i, ep in enumerate(all_eps) if i != k]
        val_for_fold = [all_eps[k]]
        fold_dir = LOOCV_ROOT / f'fold{k}'
        write_zarr(train_for_fold, fold_dir / 'carotid_demo.zarr', label=f'fold{k}/train')
        write_zarr(val_for_fold, fold_dir / 'carotid_val.zarr', label=f'fold{k}/val')
    cprint(f"\n{'=' * 60}\nALL 6 LOOCV FOLDS DONE\n{'=' * 60}", 'green')
if __name__ == '__main__':
    main()
