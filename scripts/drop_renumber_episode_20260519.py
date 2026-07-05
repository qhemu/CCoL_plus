import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

def parse_drop_arg(specs):
    indices = set()
    for s in specs:
        if '-' in s:
            a, b = s.split('-')
            indices.update(range(int(a), int(b) + 1))
        else:
            indices.add(int(s))
    return sorted(indices)

def process(episode_dir, drop_indices, renumber=True):
    ep = Path(episode_dir)
    assert ep.is_dir(), f'not a dir: {ep}'
    assert (ep / 'data.json').exists(), f'missing data.json: {ep}'
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    drop_range_tag = f'{min(drop_indices)}_{max(drop_indices)}'
    bak = ep / f'_dropped_{drop_range_tag}_{ts}'
    (bak / 'us').mkdir(parents=True, exist_ok=True)
    (bak / 'rgb').mkdir(parents=True, exist_ok=True)
    (bak / 'depth').mkdir(parents=True, exist_ok=True)
    shutil.copy2(ep / 'data.json', bak / f'data.json.bak_{ts}')
    with open(ep / 'data.json') as f:
        data = json.load(f)
    n_before = len(data)
    moved = 0
    for i in drop_indices:
        for sub in ['us', 'rgb']:
            src = ep / sub / f'{i}.png'
            if src.exists():
                shutil.move(str(src), str(bak / sub / f'{i}.png'))
                moved += 1
        for ext in ['png', 'txt']:
            src = ep / 'depth' / f'{i}.{ext}'
            if src.exists():
                shutil.move(str(src), str(bak / 'depth' / f'{i}.{ext}'))
                moved += 1
        if str(i) in data:
            del data[str(i)]
    print(f'  data.json: {n_before} -> {len(data)} keys ({n_before - len(data)} dropped)')
    print(f'  moved {moved} files to {bak.name}/')
    if not renumber:
        with open(ep / 'data.json', 'w') as f:
            json.dump(data, f, indent=2)
        print('  [no renumber] gap-indices remain in filenames + keys')
        return
    remaining = sorted([int(k) for k in data.keys()])
    rename_map = {new: old for new, old in enumerate(remaining)}
    with open(bak / 'rename_map.json', 'w') as f:
        json.dump({'description': 'new_idx -> old_idx', 'n': len(rename_map), 'map': rename_map}, f, indent=2)
    for sub in ['us', 'rgb']:
        for old in remaining:
            src = ep / sub / f'{old}.png'
            tmp = ep / sub / f'_tmp_{old}.png'
            if src.exists():
                src.rename(tmp)
        for new, old in rename_map.items():
            tmp = ep / sub / f'_tmp_{old}.png'
            dst = ep / sub / f'{new}.png'
            if tmp.exists():
                tmp.rename(dst)
    for ext in ['png', 'txt']:
        for old in remaining:
            src = ep / 'depth' / f'{old}.{ext}'
            tmp = ep / 'depth' / f'_tmp_{old}.{ext}'
            if src.exists():
                src.rename(tmp)
        for new, old in rename_map.items():
            tmp = ep / 'depth' / f'_tmp_{old}.{ext}'
            dst = ep / 'depth' / f'{new}.{ext}'
            if tmp.exists():
                tmp.rename(dst)
    new_data = {}
    for new, old in rename_map.items():
        entry = data[str(old)].copy()
        if 'img_path' in entry:
            entry['img_path'] = f'img/cam_{new}.png'
        new_data[str(new)] = entry
    with open(ep / 'data.json', 'w') as f:
        json.dump(new_data, f, indent=2)
    print(f'  renumbered: keys & files now 0..{len(new_data) - 1}')
    us_n = len(list((ep / 'us').glob('[0-9]*.png')))
    rgb_n = len(list((ep / 'rgb').glob('[0-9]*.png')))
    depth_n = len(list((ep / 'depth').glob('[0-9]*.*')))
    json_n = len(json.load(open(ep / 'data.json')))
    print(f'  verify: us={us_n}, rgb={rgb_n}, depth={depth_n} (= 2 x {us_n}), json={json_n}')
    assert us_n == rgb_n == json_n == len(new_data), 'count mismatch!'
    assert depth_n == 2 * us_n, 'depth count != 2 x us'
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('episode_dir')
    p.add_argument('--drop', nargs='+', required=True, help='indices to drop, e.g. 0 216-223')
    p.add_argument('--no-renumber', action='store_true', help='Skip renumbering; leave gap-indices')
    args = p.parse_args()
    indices = parse_drop_arg(args.drop)
    print(f'Episode: {args.episode_dir}')
    print(f'  drop indices: {indices} ({len(indices)} frames)')
    print(f'  renumber: {not args.no_renumber}')
    process(args.episode_dir, indices, renumber=not args.no_renumber)
