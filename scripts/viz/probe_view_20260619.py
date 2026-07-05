import os
import json
import numpy as np
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
FX, FY, CX, CY = (608.646179, 609.158203, 325.76593, 240.067123)
DEPTH_SCALE = 0.001
WORK_SPACE = [[-0.17, 0.21], [-0.03, 0.268], [0.48, 0.95]]
DEMO_DIR = '/path/to/carotid_data/carotid/data/20260509_154121_ok_qxx'
FRONT, UP, LOOKAT, ZOOM = ([0, 0, -1], [0, -1, 0], [0.0, 0.15, 0.7], 0.62)
OUT = '/path/to/CCoL_plus/scripts/viz/figs_20p3_data/probe_view.png'
AZ = [-40, 0, 40]
PITCH = [-90, 90]

def depth_to_pc(depth, rgb):
    H, W_ = depth.shape
    u, v = np.meshgrid(np.arange(W_), np.arange(H))
    z = depth.astype(np.float64) * DEPTH_SCALE
    valid = z > 0
    x = (u - CX) * z / FX
    y = (v - CY) * z / FY
    xyz = np.stack([x[valid], y[valid], z[valid]], -1)
    c = rgb[valid].astype(np.float64) / 255.0
    m = (xyz[:, 0] > WORK_SPACE[0][0]) & (xyz[:, 0] < WORK_SPACE[0][1]) & (xyz[:, 1] > WORK_SPACE[1][0]) & (xyz[:, 1] < WORK_SPACE[1][1]) & (xyz[:, 2] > WORK_SPACE[2][0]) & (xyz[:, 2] < WORK_SPACE[2][1])
    return (xyz[m], c[m])

def render(xyz, rgb, az, pitch):
    from PIL import Image
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=620, height=540, visible=False)
    o = vis.get_render_option()
    o.point_size = 3.0
    o.background_color = np.array([1.0, 1.0, 1.0])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    vis.add_geometry(pcd)
    c = vis.get_view_control()
    c.set_front(FRONT)
    c.set_up(UP)
    c.set_lookat(LOOKAT)
    c.set_zoom(ZOOM)
    c.rotate(az, pitch)
    vis.poll_events()
    vis.update_renderer()
    im = (np.asarray(vis.capture_screen_float_buffer(do_render=True)) * 255).astype(np.uint8)
    vis.destroy_window()
    return im

def main():
    keys = sorted((int(k) for k in json.load(open(os.path.join(DEMO_DIR, 'data.json'))).keys()))
    fk = keys[len(keys) // 2]
    from PIL import Image
    dtxt = os.path.join(DEMO_DIR, 'depth', f'{fk}.txt')
    depth = np.loadtxt(dtxt) if os.path.exists(dtxt) else np.array(Image.open(os.path.join(DEMO_DIR, 'depth', f'{fk}.png'))).astype(np.float64)
    rgb = np.array(Image.open(os.path.join(DEMO_DIR, 'rgb', f'{fk}.png')))
    xyz, col = depth_to_pc(depth, rgb)
    fig, axes = plt.subplots(len(PITCH), len(AZ), figsize=(4.6 * len(AZ), 4.0 * len(PITCH)))
    for i, p in enumerate(PITCH):
        for j, a in enumerate(AZ):
            ax = axes[i, j]
            ax.imshow(render(xyz, col, a, p))
            ax.set_title(f'azimuth={a}, pitch={p}', fontsize=12, fontweight='bold')
            ax.axis('off')
    fig.suptitle('Viewpoint probe — pick the head-up / 3D one (tell me az,pitch)', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT, dpi=130, bbox_inches='tight')
    print('saved', OUT)
if __name__ == '__main__':
    main()
