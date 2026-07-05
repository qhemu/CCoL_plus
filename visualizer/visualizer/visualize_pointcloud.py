import os
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
FX, FY = (608.646179, 609.158203)
CX, CY = (325.76593, 240.067123)
DEPTH_SCALE = 0.001
WORK_SPACE = [[-0.17, 0.21], [-0.03, 0.268], [0.48, 0.95]]

def depth_to_pointcloud(depth_map, rgb_image):
    H, W = depth_map.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth_map.astype(np.float64) * DEPTH_SCALE
    valid = z > 0
    x = (u - CX) * z / FX
    y = (v - CY) * z / FY
    xyz = np.stack([x[valid], y[valid], z[valid]], axis=-1)
    rgb = rgb_image[valid].astype(np.float64) / 255.0
    mask = (xyz[:, 0] > WORK_SPACE[0][0]) & (xyz[:, 0] < WORK_SPACE[0][1]) & (xyz[:, 1] > WORK_SPACE[1][0]) & (xyz[:, 1] < WORK_SPACE[1][1]) & (xyz[:, 2] > WORK_SPACE[2][0]) & (xyz[:, 2] < WORK_SPACE[2][1])
    return (xyz[mask], rgb[mask])

def collect_raw_frames(raw_data_dir):
    if not os.path.isdir(raw_data_dir):
        return []
    demo_dirs = sorted([os.path.join(raw_data_dir, d) for d in os.listdir(raw_data_dir) if os.path.isdir(os.path.join(raw_data_dir, d)) and os.path.exists(os.path.join(raw_data_dir, d, 'data.json'))])
    frames = []
    for dd in demo_dirs:
        with open(os.path.join(dd, 'data.json')) as f:
            data = json.load(f)
        for fk in sorted([int(k) for k in data.keys()]):
            depth_txt = os.path.join(dd, 'depth', f'{fk}.txt')
            depth_png = os.path.join(dd, 'depth', f'{fk}.png')
            depth_p = depth_txt if os.path.exists(depth_txt) else depth_png
            rgb_p = os.path.join(dd, 'rgb', f'{fk}.png')
            frames.append((depth_p, rgb_p))
    return frames

def load_raw_pointcloud(depth_path, rgb_path):
    if depth_path.endswith('.txt'):
        depth_map = np.loadtxt(depth_path)
    else:
        depth_map = np.array(Image.open(depth_path)).astype(np.float64)
    rgb_image = np.array(Image.open(rgb_path))
    return depth_to_pointcloud(depth_map, rgb_image)

def _get_font():
    try:
        return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 16)
    except IOError:
        return ImageFont.load_default()

def render_pc_video(raw_data_dir, zarr_pc=None, epoch=0, loss=0.0, output_dir='.'):
    import open3d as o3d
    import imageio
    raw_frames = collect_raw_frames(raw_data_dir)
    use_raw = len(raw_frames) > 0
    if not use_raw and zarr_pc is None:
        return ([], None)
    n_total = len(raw_frames) if use_raw else zarr_pc.shape[0]
    o3d_vis = o3d.visualization.Visualizer()
    o3d_vis.create_window(width=640, height=480, visible=False)
    render_opt = o3d_vis.get_render_option()
    render_opt.point_size = 3.0 if use_raw else 5.0
    render_opt.background_color = np.array([1.0, 1.0, 1.0])
    font = _get_font()
    frames_img = []
    for idx in range(n_total):
        if use_raw:
            xyz, rgb_v = load_raw_pointcloud(*raw_frames[idx])
        else:
            pc_frame = zarr_pc[idx]
            xyz = pc_frame[:, :3].astype(np.float64)
            rgb_v = np.clip(pc_frame[:, 3:6], 0, 1).astype(np.float64) if pc_frame.shape[1] >= 6 else None
        n_pts = xyz.shape[0]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        if rgb_v is not None:
            pcd.colors = o3d.utility.Vector3dVector(rgb_v)
        o3d_vis.clear_geometries()
        o3d_vis.add_geometry(pcd)
        ctr = o3d_vis.get_view_control()
        ctr.set_front([0, 0, -1])
        ctr.set_up([0, -1, 0])
        ctr.set_lookat([0.0, 0.15, 0.7])
        ctr.set_zoom(0.7)
        o3d_vis.poll_events()
        o3d_vis.update_renderer()
        img = o3d_vis.capture_screen_float_buffer(do_render=True)
        img_arr = (np.asarray(img) * 255).astype(np.uint8)
        pil_img = Image.fromarray(img_arr)
        draw = ImageDraw.Draw(pil_img)
        text = f'F{idx}/{n_total - 1} | {n_pts}pts | Ep{epoch} | Loss{loss:.4f}'
        bbox = draw.textbbox((5, 5), text, font=font)
        draw.rectangle(bbox, fill=(0, 0, 0))
        draw.text((5, 5), text, fill=(255, 255, 0), font=font)
        frames_img.append(np.array(pil_img))
    o3d_vis.destroy_window()
    os.makedirs(output_dir, exist_ok=True)
    vid_path = os.path.join(output_dir, 'best_pc_video.mp4')
    imageio.mimwrite(vid_path, frames_img, fps=10, quality=8)
    return (frames_img, vid_path)

def render_pc_3dscatter(raw_data_dir, zarr_pc=None, epoch=0, loss=0.0, output_dir='.'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import imageio
    raw_frames = collect_raw_frames(raw_data_dir)
    use_raw = len(raw_frames) > 0
    if not use_raw and zarr_pc is None:
        return None
    n_total = len(raw_frames) if use_raw else zarr_pc.shape[0]
    max_scatter_pts = 8000
    mpl_frames = []
    fig = plt.figure(figsize=(8, 6), dpi=100)
    for idx in range(n_total):
        if use_raw:
            xyz, rgb_v = load_raw_pointcloud(*raw_frames[idx])
            if xyz.shape[0] > max_scatter_pts:
                sel = np.random.choice(xyz.shape[0], max_scatter_pts, replace=False)
                xyz, rgb_v = (xyz[sel], rgb_v[sel])
            colors = rgb_v
        else:
            pc_frame = zarr_pc[idx]
            xyz = pc_frame[:, :3]
            colors = np.clip(pc_frame[:, 3:6], 0, 1) if pc_frame.shape[1] >= 6 else 'steelblue'
        fig.clf()
        ax = fig.add_subplot(111, projection='3d')
        xs, ys, zs = (xyz[:, 0], xyz[:, 1], xyz[:, 2])
        scatter_size = 2 if use_raw else 40
        ax.scatter(xs, zs, -ys, c=colors, s=scatter_size, depthshade=False)
        ax.set_xlabel('X')
        ax.set_ylabel('Z(depth)')
        ax.set_zlabel('Y')
        ax.set_title(f'pc_evolution  F{idx}/{n_total - 1} | Ep{epoch} | Loss{loss:.4f}')
        ax.view_init(elev=30, azim=-90)
        pane_color = '#E5EEF8'
        ax.xaxis.set_pane_color(pane_color)
        ax.yaxis.set_pane_color(pane_color)
        ax.zaxis.set_pane_color(pane_color)
        ax.xaxis.line.set_color('white')
        ax.yaxis.line.set_color('white')
        ax.zaxis.line.set_color('white')
        ax.xaxis._axinfo['grid']['color'] = (1.0, 1.0, 1.0, 1.0)
        ax.yaxis._axinfo['grid']['color'] = (1.0, 1.0, 1.0, 1.0)
        ax.zaxis._axinfo['grid']['color'] = (1.0, 1.0, 1.0, 1.0)
        ax.xaxis.label.set_color('white')
        ax.yaxis.label.set_color('white')
        ax.zaxis.label.set_color('white')
        ax.tick_params(axis='x', colors='white')
        ax.tick_params(axis='y', colors='white')
        ax.tick_params(axis='z', colors='white')
        ax.set_box_aspect(None, zoom=1.3)
        fig.tight_layout()
        fig.canvas.draw()
        mpl_arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        mpl_frames.append(mpl_arr)
    plt.close(fig)
    os.makedirs(output_dir, exist_ok=True)
    vid_path = os.path.join(output_dir, 'best_pc_3dscatter.mp4')
    imageio.mimwrite(vid_path, mpl_frames, fps=10, quality=8)
    return vid_path

def plot_action_trajectory(pred_np, gt_np, epoch=0, loss=0.0, mse=0.0, output_dir='.'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if pred_np.ndim == 3:
        pred_flat = pred_np.reshape(-1, pred_np.shape[-1])
        gt_flat = gt_np.reshape(-1, gt_np.shape[-1])
    else:
        pred_flat = pred_np
        gt_flat = gt_np
    T_act = pred_flat.shape[0]
    action_dim = pred_flat.shape[1]
    n_plot = min(action_dim, 7)
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(n_plot, 1, figsize=(12, 2.5 * n_plot), sharex=True)
    if n_plot == 1:
        axes = [axes]
    dim_names = ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz'] + [f'd{i}' for i in range(7, action_dim)]
    for i, ax in enumerate(axes):
        ax.plot(range(T_act), gt_flat[:, i], 'b-', markersize=2, label='GT', linewidth=1.5, alpha=0.8)
        ax.plot(range(T_act), pred_flat[:, i], 'r--', markersize=2, label='Pred', linewidth=1.5, alpha=0.8)
        ax.set_ylabel(dim_names[i])
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel('Timestep')
    fig.suptitle(f'Action Trajectory | Ep{epoch} | Loss{loss:.4f} | MSE{mse:.6f} | {T_act} steps', fontsize=12)
    fig.tight_layout()
    traj_path = os.path.join(output_dir, 'best_action_trajectory.png')
    fig.savefig(traj_path, dpi=120)
    plt.close(fig)
    fig3d = plt.figure(figsize=(8, 6))
    ax3d = fig3d.add_subplot(111, projection='3d')
    ax3d.plot(gt_flat[:, 0], gt_flat[:, 1], gt_flat[:, 2], 'b-', label='GT', linewidth=2, alpha=0.8)
    ax3d.plot(pred_flat[:, 0], pred_flat[:, 1], pred_flat[:, 2], 'r--', label='Pred', linewidth=2, alpha=0.8)
    ax3d.scatter(*gt_flat[0, :3], c='green', s=100, marker='^', label='Start', zorder=5)
    ax3d.scatter(*gt_flat[-1, :3], c='black', s=100, marker='s', label='End', zorder=5)
    ax3d.set_xlabel('X')
    ax3d.set_ylabel('Y')
    ax3d.set_zlabel('Z')
    ax3d.set_title(f'3D Trajectory | Ep{epoch} | MSE{mse:.6f}')
    ax3d.legend()
    fig3d.tight_layout()
    traj3d_path = os.path.join(output_dir, 'best_action_3d.png')
    fig3d.savefig(traj3d_path, dpi=120)
    plt.close(fig3d)
    return (traj_path, traj3d_path)

def _crop_workspace_wide(xyz, rgb):
    mask = (xyz[:, 0] > WORK_SPACE[0][0]) & (xyz[:, 0] < WORK_SPACE[0][1]) & (xyz[:, 1] > WORK_SPACE[1][0]) & (xyz[:, 1] < WORK_SPACE[1][1]) & (xyz[:, 2] > WORK_SPACE[2][0]) & (xyz[:, 2] < WORK_SPACE[2][1])
    return (xyz[mask], rgb[mask])

def _random_sample(xyz, rgb, n=1024):
    if xyz.shape[0] <= n:
        pad_xyz = np.zeros((n, 3))
        pad_rgb = np.zeros((n, 3))
        pad_xyz[:xyz.shape[0]] = xyz
        pad_rgb[:rgb.shape[0]] = rgb
        return (pad_xyz, pad_rgb)
    idx = np.random.choice(xyz.shape[0], n, replace=False)
    return (xyz[idx], rgb[idx])

def main():
    import open3d as o3d
    import imageio
    import tqdm
    _PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'carotid_3da')
    DEMO_DIR = os.path.join(_PROJECT_ROOT, 'data', 'carotid', '20260403_180619')
    OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'vis_output')
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(DEMO_DIR, 'data.json')) as f:
        data = json.load(f)
    frame_keys = sorted([int(k) for k in data.keys()])
    stride = 2
    frame_keys = frame_keys[::stride]
    n = len(frame_keys)
    print(f'Demo: {DEMO_DIR}')
    print(f'Frames: {n} (stride={stride})')
    W, H = (640, 480)
    visualizers = []
    for name in ['raw', 'cropped_dense', 'nocrop_1024', 'cropped_1024']:
        v = o3d.visualization.Visualizer()
        v.create_window(width=W, height=H, visible=False, window_name=name)
        visualizers.append(v)

    def _render_pcd(xyz_arr, rgb_arr, vis):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz_arr)
        pcd.colors = o3d.utility.Vector3dVector(rgb_arr)
        vis.clear_geometries()
        vis.add_geometry(pcd)
        ctr = vis.get_view_control()
        ctr.set_front([0, 0, -1])
        ctr.set_up([0, -1, 0])
        ctr.set_lookat([0.0, -0.05, 0.65])
        ctr.set_zoom(0.7)
        vis.poll_events()
        vis.update_renderer()
        img = vis.capture_screen_float_buffer(do_render=True)
        return (np.asarray(img) * 255).astype(np.uint8)

    def _add_text(img_array, text, position=(10, 10)):
        img = Image.fromarray(img_array)
        draw = ImageDraw.Draw(img)
        font = _get_font()
        bbox = draw.textbbox(position, text, font=font)
        draw.rectangle(bbox, fill=(0, 0, 0))
        draw.text(position, text, fill=(255, 255, 0), font=font)
        return np.array(img)
    all_frames = {k: [] for k in ['raw', 'cropped_dense', 'nocrop_1024', 'cropped_1024']}
    for i, fk in enumerate(tqdm.tqdm(frame_keys, desc='Rendering')):
        depth_txt = os.path.join(DEMO_DIR, 'depth', f'{fk}.txt')
        depth_png = os.path.join(DEMO_DIR, 'depth', f'{fk}.png')
        depth_path = depth_txt if os.path.exists(depth_txt) else depth_png
        rgb_path = os.path.join(DEMO_DIR, 'rgb', f'{fk}.png')
        if depth_path.endswith('.txt'):
            depth_map = np.loadtxt(depth_path)
        else:
            depth_map = np.array(Image.open(depth_path)).astype(np.float64)
        rgb_image = np.array(Image.open(rgb_path))
        H_d, W_d = depth_map.shape
        u, v = np.meshgrid(np.arange(W_d), np.arange(H_d))
        z = depth_map.astype(np.float64) * DEPTH_SCALE
        valid = z > 0
        x_arr = (u - CX) * z / FX
        y_arr = (v - CY) * z / FY
        xyz_full = np.stack([x_arr[valid], y_arr[valid], z[valid]], axis=-1)
        rgb_full = rgb_image[valid].astype(np.float64) / 255.0
        xyz_crop_dense, rgb_crop_dense = _crop_workspace_wide(xyz_full, rgb_full)
        xyz_nc, rgb_nc = _random_sample(xyz_full, rgb_full, 1024)
        xyz_cr, rgb_cr = _random_sample(xyz_crop_dense, rgb_crop_dense, 1024)
        imgs = [_render_pcd(xyz_full, rgb_full, visualizers[0]), _render_pcd(xyz_crop_dense, rgb_crop_dense, visualizers[1]), _render_pcd(xyz_nc, rgb_nc, visualizers[2]), _render_pcd(xyz_cr, rgb_cr, visualizers[3])]
        labels = [f'Raw {xyz_full.shape[0]}pts | F{i}/{n - 1}', f'Crop Dense {xyz_crop_dense.shape[0]}pts | F{i}/{n - 1}', f'No Crop 1024pts | F{i}/{n - 1}', f'Crop+Sample 1024pts | F{i}/{n - 1}']
        keys = ['raw', 'cropped_dense', 'nocrop_1024', 'cropped_1024']
        for img, label, key in zip(imgs, labels, keys):
            all_frames[key].append(_add_text(img, label))
    for v in visualizers:
        v.destroy_window()
    fps = 10
    for key in all_frames:
        imageio.mimwrite(os.path.join(OUT_DIR, f'pointcloud_{key}.mp4'), all_frames[key], fps=fps, quality=8)
    frames_2x2 = []
    for r, cd, nc, cr in zip(all_frames['raw'], all_frames['cropped_dense'], all_frames['nocrop_1024'], all_frames['cropped_1024']):
        top = np.concatenate([r, cd], axis=1)
        bot = np.concatenate([nc, cr], axis=1)
        combined = np.concatenate([top, bot], axis=0)
        frames_2x2.append(combined)
    imageio.mimwrite(os.path.join(OUT_DIR, 'pointcloud_2x2_compare.mp4'), frames_2x2, fps=fps, quality=8)
    print(f'\nSaved videos to: {OUT_DIR}')
    for f in [f'pointcloud_{k}.mp4' for k in all_frames] + ['pointcloud_2x2_compare.mp4']:
        sz = os.path.getsize(os.path.join(OUT_DIR, f)) / 1024 / 1024
        print(f'  {f}: {sz:.1f}MB')
if __name__ == '__main__':
    main()
