import os
import sys
import json
import argparse
import numpy as np
import torch
import yaml
import zarr
import tqdm
from PIL import Image
from termcolor import cprint
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
try:
    import pytorch3d.ops as torch3d_ops
    HAS_PYTORCH3D = True
except ImportError:
    HAS_PYTORCH3D = False
    cprint('Warning: pytorch3d not found, will use random sampling instead of FPS', 'yellow')
CAMERA_INTRINSICS = {'fx': 608.646179, 'fy': 609.158203, 'cx': 325.76593, 'cy': 240.067123, 'depth_scale': 0.001}
EXTRINSICS_MATRIX = np.eye(4)

def load_T_base_cam(yaml_path):
    with open(yaml_path, 'r') as f:
        calib = yaml.safe_load(f)
    if 'T_base_cam' not in calib:
        raise KeyError(f"calib yaml {yaml_path} missing 'T_base_cam'; top-level keys = {list(calib.keys())}")
    Tbc = calib['T_base_cam']
    if 'matrix' in Tbc:
        M = np.array(Tbc['matrix'], dtype=np.float64)
        if M.shape != (4, 4):
            raise ValueError(f'T_base_cam.matrix must be 4x4, got {M.shape}')
        return M
    raise KeyError(f"T_base_cam in {yaml_path} has no 'matrix' field; available subkeys = {list(Tbc.keys())}")

def load_calib_manifest(manifest_path):
    with open(manifest_path, 'r') as f:
        m = yaml.safe_load(f)
    if 'prefix_calib' not in m or not isinstance(m['prefix_calib'], dict):
        raise KeyError(f"calib manifest {manifest_path} missing dict 'prefix_calib'")
    prefix_map = sorted(m['prefix_calib'].items(), key=lambda kv: -len(kv[0]))
    default = m.get('default', None)
    start_from = m.get('start_from', {}) or {}
    truncate_to = m.get('truncate_to', {}) or {}
    return (prefix_map, default, start_from, truncate_to)

def pick_calib_for_demo(demo_basename, prefix_map, default):
    for prefix, calib_yaml in prefix_map:
        if demo_basename.startswith(prefix):
            return calib_yaml
    if default is None:
        raise KeyError(f"demo {demo_basename} matched no prefix in calib_manifest, and no 'default' is set. Known prefixes: {[p for p, _ in prefix_map]}")
    return default
WORK_SPACE = [[-0.17, 0.21], [-0.03, 0.268], [0.48, 0.95]]

def depth_to_pointcloud(depth_map, rgb_image=None):
    H, W = depth_map.shape
    fx = CAMERA_INTRINSICS['fx']
    fy = CAMERA_INTRINSICS['fy']
    cx = CAMERA_INTRINSICS['cx']
    cy = CAMERA_INTRINSICS['cy']
    depth_scale = CAMERA_INTRINSICS['depth_scale']
    u = np.arange(W)
    v = np.arange(H)
    u, v = np.meshgrid(u, v)
    z = depth_map.astype(np.float64) * depth_scale
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    valid_mask = z > 0
    points_xyz = np.stack([x[valid_mask], y[valid_mask], z[valid_mask]], axis=-1)
    rgb_valid = rgb_image[valid_mask] if rgb_image is not None else None
    if WORK_SPACE is not None:
        mask = (points_xyz[:, 0] > WORK_SPACE[0][0]) & (points_xyz[:, 0] < WORK_SPACE[0][1]) & (points_xyz[:, 1] > WORK_SPACE[1][0]) & (points_xyz[:, 1] < WORK_SPACE[1][1]) & (points_xyz[:, 2] > WORK_SPACE[2][0]) & (points_xyz[:, 2] < WORK_SPACE[2][1])
        points_xyz = points_xyz[mask]
        if rgb_valid is not None:
            rgb_valid = rgb_valid[mask]
    if not np.allclose(EXTRINSICS_MATRIX, np.eye(4)):
        ones = np.ones((points_xyz.shape[0], 1))
        points_homo = np.hstack([points_xyz, ones]) @ EXTRINSICS_MATRIX.T
        points_xyz = points_homo[:, :3]
    if rgb_valid is not None:
        rgb_normalized = rgb_valid.astype(np.float64) / 255.0
        points = np.hstack([points_xyz, rgb_normalized])
    else:
        points = points_xyz
    return points

def farthest_point_sampling(points, num_points=1024, use_cuda=True):
    if points.shape[0] <= num_points:
        padded = np.zeros((num_points, points.shape[1]), dtype=points.dtype)
        padded[:points.shape[0]] = points
        return padded
    if HAS_PYTORCH3D:
        points_xyz = points[:, :3]
        pts_tensor = torch.from_numpy(points_xyz).float()
        if use_cuda and torch.cuda.is_available():
            try:
                pts_gpu = pts_tensor.cuda()
                _, indices = torch3d_ops.sample_farthest_points(points=pts_gpu.unsqueeze(0), K=[num_points])
                indices = indices.squeeze(0).cpu().numpy()
                return points[indices]
            except RuntimeError:
                cprint('  pytorch3d GPU not available, falling back to CPU FPS', 'yellow')
        _, indices = torch3d_ops.sample_farthest_points(points=pts_tensor.unsqueeze(0), K=[num_points])
        indices = indices.squeeze(0).cpu().numpy()
        return points[indices]
    else:
        indices = np.random.choice(points.shape[0], num_points, replace=False)
        return points[indices]

def resize_image(image, size=84):
    img_pil = Image.fromarray(image)
    img_pil = img_pil.resize((size, size), Image.BILINEAR)
    return np.array(img_pil)

def process_single_demo(demo_dir, num_points=1024, img_size=84, us_img_size=(224, 320), use_cuda=True, start_idx=0, max_idx=None):
    json_path = os.path.join(demo_dir, 'data.json')
    with open(json_path, 'r') as f:
        data = json.load(f)
    frame_keys = sorted([int(k) for k in data.keys()])
    original_total = len(frame_keys)
    s = max(0, int(start_idx))
    e = original_total if max_idx is None else min(original_total, int(max_idx))
    if s > 0 or e < original_total:
        cprint(f'  [frame-range] {os.path.basename(demo_dir)}: keep [{s}, {e}) of {original_total} ({e - s} frames)', 'magenta')
        frame_keys = frame_keys[s:e]
    num_frames = len(frame_keys)
    if num_frames <= 0:
        raise ValueError(f'demo {demo_dir}: start_idx={s} max_idx={e} leaves no frames. Please check the frame-range configuration.')
    cprint(f'  Processing {num_frames} frames from {os.path.basename(demo_dir)}', 'cyan')
    point_clouds = []
    states = []
    actions = []
    wrenches = []
    imgs = []
    depths = []
    us_imgs = []
    for frame_key in tqdm.tqdm(frame_keys, desc=f'  Frames', leave=False):
        entry = data[str(frame_key)]
        state = np.array(entry['agent_pose'], dtype=np.float32)
        action = np.array(entry['action'], dtype=np.float32)
        wrench = np.array(entry['wrench'], dtype=np.float32)
        depth_txt_path = os.path.join(demo_dir, 'depth', f'{frame_key}.txt')
        depth_png_path = os.path.join(demo_dir, 'depth', f'{frame_key}.png')
        if os.path.exists(depth_txt_path):
            depth_map = np.loadtxt(depth_txt_path)
        else:
            depth_map = np.array(Image.open(depth_png_path)).astype(np.float64)
        rgb_path = os.path.join(demo_dir, 'rgb', f'{frame_key}.png')
        rgb_image = np.array(Image.open(rgb_path))
        points = depth_to_pointcloud(depth_map, rgb_image=rgb_image)
        if points.shape[0] < 10:
            cprint(f'  Warning: frame {frame_key} has only {points.shape[0]} valid points, skipping', 'red')
            continue
        points_sampled = farthest_point_sampling(points, num_points, use_cuda)
        rgb_out = resize_image(rgb_image, img_size) if img_size else rgb_image
        if img_size:
            depth_pil = Image.fromarray(depth_map)
            depth_out = np.array(depth_pil.resize((img_size, img_size), Image.BILINEAR))
        else:
            depth_out = depth_map
        us_path = os.path.join(demo_dir, 'us', f'{frame_key}.png')
        us_image = np.array(Image.open(us_path))
        if len(us_image.shape) == 2:
            us_image = np.stack([us_image] * 3, axis=-1)
        elif us_image.shape[2] == 4:
            us_image = us_image[:, :, :3]
        us_pil = Image.fromarray(us_image)
        us_gray = np.array(us_pil.convert('L')).astype(float)
        col_mean = us_gray.mean(axis=0)
        row_mean = us_gray.mean(axis=1)
        thresh = 5
        col_valid = np.where(col_mean > thresh)[0]
        row_valid = np.where(row_mean > thresh)[0]
        c0, c1 = (int(col_valid[0]), int(col_valid[-1]) + 1)
        r0, r1 = (int(row_valid[0]), int(row_valid[-1]) + 1)
        cw, ch = (c1 - c0, r1 - r0)
        crop_size = min(cw, ch)
        cx = c0 + (cw - crop_size) // 2
        cy = r0 + (ch - crop_size) // 2
        us_pil = us_pil.crop((cx, cy, cx + crop_size, cy + crop_size))
        us_out = np.array(us_pil.resize((us_img_size[1], us_img_size[0]), Image.BILINEAR))
        point_clouds.append(points_sampled)
        states.append(state)
        actions.append(action)
        wrenches.append(wrench)
        imgs.append(rgb_out)
        depths.append(depth_out)
        us_imgs.append(us_out)
    result = {'point_cloud': np.stack(point_clouds, axis=0), 'state': np.stack(states, axis=0).astype(np.float32), 'action': np.stack(actions, axis=0).astype(np.float32), 'wrench': np.stack(wrenches, axis=0).astype(np.float32), 'img': np.stack(imgs, axis=0).astype(np.uint8), 'depth': np.stack(depths, axis=0), 'us_img': np.stack(us_imgs, axis=0).astype(np.uint8)}
    return result

def main():
    parser = argparse.ArgumentParser(description='Convert carotid ultrasound data to DP3 zarr format')
    parser.add_argument('--data_dir', type=str, default='data/carotid', help='Raw demonstration directory containing timestamped demo folders.')
    parser.add_argument('--save_path', type=str, default='data/carotid_demo.zarr', help='Output zarr path.')
    parser.add_argument('--num_points', type=int, default=1024, help='Number of points after farthest-point sampling.')
    parser.add_argument('--img_size', type=int, default=84, help='RGB/depth resize size.')
    parser.add_argument('--us_img_h', type=int, default=224, help='Ultrasound image resize height.')
    parser.add_argument('--us_img_w', type=int, default=224, help='Ultrasound image resize width after square crop.')
    parser.add_argument('--use_cuda', action='store_true', default=True, help='Use GPU-accelerated FPS when available.')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='Disable GPU acceleration.')
    parser.add_argument('--calib_yaml', type=str, default=None, help='Hand-eye calibration yaml. Required for force-aware variants so point clouds and wrench are in a consistent frame.')
    parser.add_argument('--calib_manifest', type=str, default=None, help='Per-demo calibration manifest with prefix_calib/default entries. See scripts/calib_manifest.example.yaml.')
    parser.add_argument('--val_demos', type=str, default='', help='Comma-separated demo folder names to export into a separate carotid_val.zarr.')
    args = parser.parse_args()
    use_cuda = args.use_cuda and (not args.no_cuda)
    global EXTRINSICS_MATRIX
    calib_prefix_map, calib_default = (None, None)
    manifest_start_from, manifest_truncate_to = ({}, {})
    if args.calib_manifest is not None:
        manifest_path = os.path.abspath(os.path.expanduser(args.calib_manifest))
        calib_prefix_map, calib_default, manifest_start_from, manifest_truncate_to = load_calib_manifest(manifest_path)
        cprint(f'[Extrinsics] per-demo manifest loaded from {manifest_path}', 'cyan')
        for prefix, calib in calib_prefix_map:
            cprint(f"           '{prefix}*' → {calib}", 'cyan')
        cprint(f'           default → {calib_default}', 'cyan')
        if manifest_start_from:
            cprint(f'[FrameRange] start_from override: {len(manifest_start_from)} demos', 'cyan')
        if manifest_truncate_to:
            cprint(f'[FrameRange] truncate_to override: {len(manifest_truncate_to)} demos', 'cyan')
    elif args.calib_yaml is not None:
        calib_yaml = os.path.abspath(os.path.expanduser(args.calib_yaml))
        EXTRINSICS_MATRIX = load_T_base_cam(calib_yaml)
        cprint(f'[Extrinsics] loaded T_base_cam from {calib_yaml}', 'cyan')
        cprint(f'[Extrinsics] translation = {EXTRINSICS_MATRIX[:3, 3].round(4).tolist()} m', 'cyan')
        cprint(f'[Extrinsics] rotation det = {np.linalg.det(EXTRINSICS_MATRIX[:3, :3]):+.4f} (should be ≈ +1)', 'cyan')
        cprint(f'[Extrinsics] point clouds will be saved in the robot base frame', 'green')
    else:
        cprint(f'[Extrinsics] no --calib_yaml provided; EXTRINSICS_MATRIX = I', 'yellow')
        cprint(f'[Extrinsics] point clouds remain in the camera frame; force-aware variants require a consistent frame with wrench signals', 'yellow')

    def _apply_demo_calib(demo_dir):
        if calib_prefix_map is None:
            return os.path.abspath(os.path.expanduser(args.calib_yaml)) if args.calib_yaml else None
        global EXTRINSICS_MATRIX
        chosen = pick_calib_for_demo(os.path.basename(demo_dir), calib_prefix_map, calib_default)
        EXTRINSICS_MATRIX = load_T_base_cam(os.path.abspath(os.path.expanduser(chosen)))
        cprint(f'  [calib]  {os.path.basename(demo_dir)} → {chosen}', 'magenta')
        return chosen
    data_dir = args.data_dir
    if not os.path.isabs(data_dir):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.join(script_dir, '..', 'carotid_3da')
        data_dir = os.path.join(project_dir, data_dir)
    data_dir = os.path.abspath(data_dir)
    demo_dirs = []
    for d in sorted(os.listdir(data_dir)):
        demo_path = os.path.join(data_dir, d)
        if os.path.isdir(demo_path) and os.path.exists(os.path.join(demo_path, 'data.json')):
            demo_dirs.append(demo_path)
    if not demo_dirs:
        cprint(f'Error: No demo directories found in {data_dir}', 'red')
        return
    cprint(f'Found {len(demo_dirs)} demo(s) in {data_dir}', 'green')
    for d in demo_dirs:
        cprint(f'  - {os.path.basename(d)}', 'green')
    val_demo_names = [s.strip() for s in args.val_demos.split(',') if s.strip()]
    if val_demo_names:
        all_basenames = [os.path.basename(p) for p in demo_dirs]
        unknown = [v for v in val_demo_names if v not in all_basenames]
        if unknown:
            cprint(f'Error: --val_demos has demos not in {data_dir}: {unknown}', 'red')
            return
        train_dirs = [p for p in demo_dirs if os.path.basename(p) not in val_demo_names]
        val_dirs = [p for p in demo_dirs if os.path.basename(p) in val_demo_names]
        cprint(f'\n[Split] train demos ({len(train_dirs)}): {[os.path.basename(p) for p in train_dirs]}', 'cyan')
        cprint(f'[Split] val   demos ({len(val_dirs)}): {[os.path.basename(p) for p in val_dirs]}', 'cyan')
    else:
        train_dirs, val_dirs = (demo_dirs, [])
    train_results, train_calib = ([], [])
    for d in train_dirs:
        calib_used = _apply_demo_calib(d)
        bn = os.path.basename(d)
        s_idx = int(manifest_start_from.get(bn, 0))
        m_idx = manifest_truncate_to.get(bn, None)
        train_results.append(process_single_demo(d, num_points=args.num_points, img_size=args.img_size, us_img_size=(args.us_img_h, args.us_img_w), use_cuda=use_cuda, start_idx=s_idx, max_idx=m_idx))
        train_calib.append((bn, calib_used))
    save_path = args.save_path
    if not os.path.isabs(save_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.join(script_dir, '..', 'carotid_3da')
        save_path = os.path.join(project_dir, save_path)
    save_path = os.path.abspath(save_path)
    _write_zarr(train_results, save_path, label='train', calib_provenance=train_calib)
    if val_dirs:
        val_save_path = os.path.join(os.path.dirname(save_path), 'carotid_val.zarr')
        val_results, val_calib = ([], [])
        for d in val_dirs:
            calib_used = _apply_demo_calib(d)
            bn = os.path.basename(d)
            s_idx = int(manifest_start_from.get(bn, 0))
            m_idx = manifest_truncate_to.get(bn, None)
            val_results.append(process_single_demo(d, num_points=args.num_points, img_size=args.img_size, us_img_size=(args.us_img_h, args.us_img_w), use_cuda=use_cuda, start_idx=s_idx, max_idx=m_idx))
            val_calib.append((bn, calib_used))
        _write_zarr(val_results, val_save_path, label='val', calib_provenance=val_calib)

def _write_zarr(results, save_path, label='train', calib_provenance=None):
    if not results:
        cprint(f'[{label}] no demos to write, skipping', 'yellow')
        return
    point_cloud_arrays = np.concatenate([r['point_cloud'] for r in results], axis=0)
    state_arrays = np.concatenate([r['state'] for r in results], axis=0)
    action_arrays = np.concatenate([r['action'] for r in results], axis=0)
    wrench_arrays = np.concatenate([r['wrench'] for r in results], axis=0)
    img_arrays = np.concatenate([r['img'] for r in results], axis=0)
    depth_arrays = np.concatenate([r['depth'] for r in results], axis=0)
    us_img_arrays = np.concatenate([r['us_img'] for r in results], axis=0)
    episode_ends = np.cumsum([r['point_cloud'].shape[0] for r in results]).astype(np.int64)
    total_count = int(episode_ends[-1])
    if os.path.exists(save_path):
        cprint(f'[{label}] Removing existing zarr at {save_path}', 'yellow')
        import shutil
        shutil.rmtree(save_path)
    cprint(f'\n[{label}] Saving zarr to {save_path}', 'green')
    zarr_root = zarr.group(save_path)
    zarr_data = zarr_root.create_group('data')
    zarr_meta = zarr_root.create_group('meta')
    compressor = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
    if calib_provenance is not None:
        assert len(calib_provenance) == len(results), f'calib_provenance len {len(calib_provenance)} != results len {len(results)}'
        zarr_root.attrs['calib_provenance'] = [[basename, calib if calib is not None else '<identity>'] for basename, calib in calib_provenance]
    zarr_data.create_dataset('point_cloud', data=point_cloud_arrays, chunks=(100, point_cloud_arrays.shape[1], point_cloud_arrays.shape[2]), dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('state', data=state_arrays, chunks=(100, state_arrays.shape[1]), dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('action', data=action_arrays, chunks=(100, action_arrays.shape[1]), dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('wrench', data=wrench_arrays, chunks=(100, wrench_arrays.shape[1]), dtype='float32', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('img', data=img_arrays, chunks=(100, img_arrays.shape[1], img_arrays.shape[2], img_arrays.shape[3]), dtype='uint8', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('depth', data=depth_arrays, chunks=(100, depth_arrays.shape[1], depth_arrays.shape[2]), dtype='float64', overwrite=True, compressor=compressor)
    zarr_data.create_dataset('us_img', data=us_img_arrays, chunks=(100, us_img_arrays.shape[1], us_img_arrays.shape[2], us_img_arrays.shape[3]), dtype='uint8', overwrite=True, compressor=compressor)
    zarr_meta.create_dataset('episode_ends', data=episode_ends, chunks=(100,), dtype='int64', overwrite=True, compressor=compressor)
    cprint(f"\n{'=' * 60}", 'green')
    cprint(f'[{label}] Conversion complete!', 'green')
    cprint(f"{'=' * 60}", 'green')
    cprint(f'  Episodes:     {len(episode_ends)}', 'green')
    cprint(f'  Total frames: {total_count}', 'green')
    cprint(f'  point_cloud:  {point_cloud_arrays.shape}  range: [{point_cloud_arrays.min():.3f}, {point_cloud_arrays.max():.3f}]', 'green')
    cprint(f'  state:        {state_arrays.shape}  range: [{state_arrays.min():.3f}, {state_arrays.max():.3f}]', 'green')
    cprint(f'  action:       {action_arrays.shape}  range: [{action_arrays.min():.3f}, {action_arrays.max():.3f}]', 'green')
    cprint(f'  wrench:       {wrench_arrays.shape}  range: [{wrench_arrays.min():.3f}, {wrench_arrays.max():.3f}]', 'green')
    cprint(f'  img:          {img_arrays.shape}  range: [{img_arrays.min()}, {img_arrays.max()}]', 'green')
    cprint(f'  depth:        {depth_arrays.shape}  range: [{depth_arrays.min():.3f}, {depth_arrays.max():.3f}]', 'green')
    cprint(f'  us_img:       {us_img_arrays.shape}  range: [{us_img_arrays.min()}, {us_img_arrays.max()}]', 'green')
    cprint(f'  episode_ends: {episode_ends.tolist()}', 'green')
    cprint(f'\nSaved to: {save_path}', 'green')
if __name__ == '__main__':
    main()
