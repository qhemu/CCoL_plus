from __future__ import annotations
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import zarr
import yaml
from termcolor import cprint
DATA_ROOT = Path('/path/to/carotid_data')
RAW_ROOT_DEFAULT = DATA_ROOT / 'carotid' / 'data'
V1_ROOT = DATA_ROOT / 'v1'
ALL_ZARR_DEFAULT = V1_ROOT / 'all_demos.zarr'
LOOCV_ROOT = V1_ROOT / 'loocv'

def load_metadata(path: Path) -> dict[str, str]:
    text = path.read_text()
    try:
        if path.suffix.lower() in {'.yaml', '.yml'}:
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
    except Exception as e:
        raise SystemExit(f'failed to parse {path}: {e}')
    if not isinstance(data, dict):
        raise SystemExit(f'{path}: expected top-level mapping, got {type(data).__name__}')
    return {str(k): str(v) for k, v in data.items()}

def resolve_subject(demo_name: str, metadata: dict[str, str] | None, pattern: re.Pattern) -> str | None:
    if metadata is not None:
        if demo_name in metadata:
            return metadata[demo_name]
        for k, v in metadata.items():
            if demo_name.startswith(k):
                return v
        return None
    m = pattern.search(demo_name)
    if not m:
        return None
    return f'subj{int(m.group(1)):02d}'

def load_episodes(zpath: Path):
    r = zarr.open(str(zpath), 'r')
    keys = ['state', 'action', 'wrench', 'point_cloud', 'img', 'depth', 'us_img']
    arrays = {}
    for k in keys:
        arr = r[f'data/{k}']
        arrays[k] = arr[:]
    ep_ends = r['meta/episode_ends'][:]
    starts = np.concatenate([[0], ep_ends[:-1]])
    return [{k: arrays[k][s:e] for k in keys} for s, e in zip(starts, ep_ends)]

def write_zarr(eps_list, out_path: Path, label: str):
    if out_path.exists():
        cprint(f'[{label}] removing {out_path}', 'yellow')
        shutil.rmtree(out_path)
    if not eps_list:
        cprint(f'[{label}] empty, skip', 'yellow')
        return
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
    cprint(f'[{label}] wrote {out_path}: {len(eps_list)} ep, {int(ep_ends[-1])} frames', 'green')

def resolve_demo_order(args, n_episodes: int) -> list[str]:
    if args.demo_order_file:
        lines = [l.strip() for l in Path(args.demo_order_file).read_text().splitlines() if l.strip()]
        cprint(f'loaded demo order from --demo_order_file: {len(lines)} entries', 'cyan')
        return lines
    if args.raw_root:
        raw_root = Path(args.raw_root)
        if not raw_root.exists():
            raise SystemExit(f'--raw_root {raw_root} does not exist')
        names = sorted((p.name for p in raw_root.iterdir() if p.is_dir()))
        cprint(f'auto-derived demo order from {raw_root}: {len(names)} entries (alphabetical)', 'cyan')
        return names
    if args.metadata:
        meta = load_metadata(Path(args.metadata))
        names = sorted(meta.keys())
        cprint(f'auto-derived demo order from --metadata keys: {len(names)} entries (alphabetical)', 'cyan')
        return names
    raise SystemExit('cannot resolve zarr-episode → demo-name mapping; provide one of: --demo_order_file, --raw_root, or --metadata')

def reshuffle_mode(args):
    all_zarr = Path(args.all_zarr) if args.all_zarr else ALL_ZARR_DEFAULT
    if not all_zarr.exists():
        raise SystemExit(f'combined zarr {all_zarr} does not exist; build it first or use --mode reconvert')
    metadata = load_metadata(Path(args.metadata)) if args.metadata else None
    pattern = re.compile(args.subject_pattern)
    demo_order = resolve_demo_order(args, n_episodes=-1)
    cprint(f'opening {all_zarr} (this loads all arrays into RAM, may take 10-30s)...', 'cyan')
    eps = load_episodes(all_zarr)
    if len(eps) != len(demo_order):
        raise SystemExit(f'zarr has {len(eps)} eps but demo_order has {len(demo_order)} entries — they must match')
    by_subject: dict[str, list[tuple[int, dict]]] = {}
    unresolved: list[str] = []
    for i, demo_name in enumerate(demo_order):
        sid = resolve_subject(demo_name, metadata, pattern)
        if sid is None:
            unresolved.append(demo_name)
            continue
        by_subject.setdefault(sid, []).append((i, eps[i]))
    if unresolved:
        cprint(f'WARNING: {len(unresolved)} demos could not be assigned a subject:', 'yellow')
        for d in unresolved[:10]:
            cprint(f'   {d}', 'yellow')
        if len(unresolved) > 10:
            cprint(f'   ... and {len(unresolved) - 10} more', 'yellow')
        if not args.allow_unresolved:
            raise SystemExit('aborting; pass --allow_unresolved to skip these')
    cprint('\n=== Plan ===', 'magenta')
    cprint(f'subjects found: {len(by_subject)}', 'magenta')
    for s in sorted(by_subject.keys()):
        eps_for_s = by_subject[s]
        n_frames = sum((rec['state'].shape[0] for _, rec in eps_for_s))
        cprint(f'  {s}: {len(eps_for_s):3d} demos, {n_frames:6d} frames', 'magenta')
    if len(by_subject) < 2:
        raise SystemExit(f'need at least 2 subjects for LOOCV; found {len(by_subject)}')
    if len(by_subject) < 3:
        cprint(f'WARNING: fewer than 3 subjects found — LOOCV will produce only {len(by_subject)} folds', 'yellow')
    if args.dry_run:
        cprint('\n--dry-run set; not writing zarr files. Plan above is final.', 'cyan')
        return
    LOOCV_ROOT.mkdir(parents=True, exist_ok=True)
    fold_letters = 'ABCDEFGHIJ'
    for k, val_subject in enumerate(sorted(by_subject.keys())):
        if k >= len(fold_letters):
            cprint(f'too many subjects ({len(by_subject)}) for letter scheme; stopping at {fold_letters}', 'yellow')
            break
        fold_dir = LOOCV_ROOT / f'fold{fold_letters[k]}_held_{val_subject}'
        cprint(f'\n=== fold {fold_letters[k]}: held-out subject = {val_subject} ===', 'magenta')
        train_eps = [ep[1] for sid, lst in by_subject.items() if sid != val_subject for ep in lst]
        val_eps = [ep[1] for ep in by_subject[val_subject]]
        write_zarr(train_eps, fold_dir / 'carotid_demo.zarr', f'fold{fold_letters[k]}/train')
        write_zarr(val_eps, fold_dir / 'carotid_val.zarr', f'fold{fold_letters[k]}/val')

def reconvert_mode(args):
    raw_root = Path(args.raw_root) if args.raw_root else RAW_ROOT_DEFAULT
    if not raw_root.exists():
        raise SystemExit(f'raw root {raw_root} does not exist')
    if not args.calib_yaml:
        raise SystemExit('--calib_yaml required in reconvert mode')
    metadata = load_metadata(Path(args.metadata)) if args.metadata else None
    pattern = re.compile(args.subject_pattern)
    demo_dirs = sorted((p.name for p in raw_root.iterdir() if p.is_dir()))
    cprint(f'found {len(demo_dirs)} demo dirs in {raw_root}', 'cyan')
    by_subject: dict[str, list[str]] = {}
    unresolved: list[str] = []
    for d in demo_dirs:
        sid = resolve_subject(d, metadata, pattern)
        if sid is None:
            unresolved.append(d)
            continue
        by_subject.setdefault(sid, []).append(d)
    if unresolved:
        cprint(f'WARNING: {len(unresolved)} demos could not be assigned a subject', 'yellow')
        if not args.allow_unresolved:
            raise SystemExit('aborting; pass --allow_unresolved to skip these')
    cprint('\n=== Plan ===', 'magenta')
    cprint(f'subjects found: {len(by_subject)}', 'magenta')
    for s in sorted(by_subject.keys()):
        cprint(f'  {s}: {len(by_subject[s])} demos', 'magenta')
    if args.dry_run:
        cprint('\n--dry-run set; not running converter.', 'cyan')
        return
    LOOCV_ROOT.mkdir(parents=True, exist_ok=True)
    converter = Path(__file__).parent.parent / 'convert_carotid_data.py'
    fold_letters = 'ABCDEFGHIJ'
    for k, val_subject in enumerate(sorted(by_subject.keys())):
        fold_dir = LOOCV_ROOT / f'fold{fold_letters[k]}_held_{val_subject}'
        fold_dir.mkdir(parents=True, exist_ok=True)
        val_demos = by_subject[val_subject]
        cprint(f'\n=== fold {fold_letters[k]}: held-out subject = {val_subject} ({len(val_demos)} demos held out) ===', 'magenta')
        cmd = ['python', str(converter), '--data_dir', str(raw_root), '--save_path', str(fold_dir / 'carotid_demo.zarr'), '--calib_yaml', args.calib_yaml, '--val_demos', ','.join(val_demos)]
        if args.use_cuda:
            cmd.append('--use_cuda')
        cprint(' '.join(cmd), 'cyan')
        subprocess.run(cmd, check=True)

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['reshuffle', 'reconvert'], default='reshuffle')
    p.add_argument('--metadata', help='yaml/json file mapping demo_basename → subject_id (recommended)')
    p.add_argument('--subject_pattern', default='_subj(\\d+)_', help='regex to extract subject id from demo basename (used only if --metadata not given). default: %(default)s')
    p.add_argument('--allow_unresolved', action='store_true', help='continue even if some demos cannot be assigned a subject')
    p.add_argument('--all_zarr', help='path to combined v1 zarr (default: %s)' % ALL_ZARR_DEFAULT)
    p.add_argument('--demo_order_file', help='text file with demo basenames in zarr-episode order')
    p.add_argument('--raw_root', help='raw demo directory (also used to auto-derive demo order)')
    p.add_argument('--calib_yaml', help='hand-eye calib yaml (reconvert mode)')
    p.add_argument('--use_cuda', action='store_true', help='GPU FPS in reconvert mode')
    p.add_argument('--dry-run', action='store_true', help='print the parsed plan without writing zarr files')
    args = p.parse_args()
    args.dry_run = getattr(args, 'dry_run') or getattr(args, 'dry-run', False)
    if args.mode == 'reshuffle':
        reshuffle_mode(args)
    else:
        reconvert_mode(args)
    if not args.dry_run:
        cprint('\n=== ALL FOLDS DONE ===', 'green')
if __name__ == '__main__':
    main()
