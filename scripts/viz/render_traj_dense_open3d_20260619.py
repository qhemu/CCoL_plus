import os
import sys
import json
from pathlib import Path
import numpy as np
import yaml
from PIL import Image
import open3d as o3d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
TRAJ_CMAP = matplotlib.colormaps['plasma']
FX, FY, CX, CY = (608.646179, 609.158203, 325.76593, 240.067123)
DEPTH_SCALE = 0.001
WORK_SPACE = [[-0.17, 0.21], [-0.03, 0.268], [0.48, 0.95]]
DEMO_DIR = '/path/to/carotid_data/carotid/data/20260509_154121_ok_qxx'
CALIB = '/path/to/calibration_results/calibration_results0428.yaml'
OUT = Path('/path/to/CCoL_plus/scripts/viz/figs_20p3_data')
NPZ = OUT / '65_traj_arrays.npz'
METHODS = [('M3_dp3_us_20p3_20260530', 'DP3+US', (0.84, 0.15, 0.16)), ('M3_flowpolicy_20p3_20260530', 'FlowPolicy+US', (0.58, 0.4, 0.74)), ('M3_A_vim_p1_20p3_20260530', 'CCoL (ours)', (0.1, 0.62, 0.23))]
FRONT, UP, LOOKAT, ZOOM = ([0, 0, -1], [0, -1, 0], [0.0, 0.15, 0.7], 0.62)
ROT = (40.0, 90.0)
VIEW_ROLL_DEG = 5.0
ZOOM_DETAIL = 0.22
ZOOM_POINT_SIZE = 7.0
WHITEN_BG = 0.3
BASE_OFFSET_CM = (-3.0, 0.0, 0.0)
BIG_CM, SMALL_CM = (3.0, 1.0)
PANO_NUDGE_CM = (-1.5, 3.0)
ZOOM_NUDGE_CM = (4.0, 2.0)
C_NUDGE_CM = (1.0, 3.0)
PANO_ROLL_DEG = 0.0
ZOOM_ROLL_DEG = 0.0
B_ROLL_DEG = -1.0
A_TRAJ_CW_DEG = -24.0
B_TRAJ_CW_DEG = -45.0
TRAJ_SMOOTH_W = 15
W, Hh = (1000, 820)

def depth_to_pc(depth_map, rgb_image):
    H, W_ = depth_map.shape
    u, v = np.meshgrid(np.arange(W_), np.arange(H))
    z = depth_map.astype(np.float64) * DEPTH_SCALE
    valid = z > 0
    x = (u - CX) * z / FX
    y = (v - CY) * z / FY
    xyz = np.stack([x[valid], y[valid], z[valid]], axis=-1)
    rgb = rgb_image[valid].astype(np.float64) / 255.0
    m = (xyz[:, 0] > WORK_SPACE[0][0]) & (xyz[:, 0] < WORK_SPACE[0][1]) & (xyz[:, 1] > WORK_SPACE[1][0]) & (xyz[:, 1] < WORK_SPACE[1][1]) & (xyz[:, 2] > WORK_SPACE[2][0]) & (xyz[:, 2] < WORK_SPACE[2][1])
    return (xyz[m], rgb[m])

def load_dense(frame_key):
    dtxt = os.path.join(DEMO_DIR, 'depth', f'{frame_key}.txt')
    dpng = os.path.join(DEMO_DIR, 'depth', f'{frame_key}.png')
    if os.path.exists(dtxt):
        depth = np.loadtxt(dtxt)
    else:
        depth = np.array(Image.open(dpng)).astype(np.float64)
    rgb = np.array(Image.open(os.path.join(DEMO_DIR, 'rgb', f'{frame_key}.png')))
    return depth_to_pc(depth, rgb)

def smoothness(traj):
    a = np.zeros(len(traj))
    a[1:-1] = np.linalg.norm(traj[2:] - 2 * traj[1:-1] + traj[:-2], axis=1)
    return a

def smooth_traj(traj, w):
    traj = np.asarray(traj, float)
    if w <= 1 or len(traj) < w:
        return traj
    pad = w // 2
    tp = np.pad(traj, ((pad, pad), (0, 0)), mode='edge')
    ker = np.ones(w) / w
    return np.stack([np.convolve(tp[:, k], ker, mode='valid') for k in range(3)], axis=1)

def traj_mesh(traj, vals, vmax):
    cmap = TRAJ_CMAP
    mesh = o3d.geometry.TriangleMesh()
    zaxis = np.array([0.0, 0.0, 1.0])
    R = 0.0024
    nv = len(vals)
    for i in range(len(traj)):
        col = list(cmap(min(vals[min(i, nv - 1)] / vmax, 1.0))[:3])
        sph = o3d.geometry.TriangleMesh.create_sphere(radius=R, resolution=6)
        sph.translate(traj[i])
        sph.paint_uniform_color(col)
        mesh += sph
        if i < len(traj) - 1:
            p0, p1 = (traj[i], traj[i + 1])
            v = p1 - p0
            h = float(np.linalg.norm(v))
            if h <= 1e-07:
                continue
            cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=R, height=h, resolution=6)
            vn = v / h
            axis = np.cross(zaxis, vn)
            s = float(np.linalg.norm(axis))
            c = float(np.dot(zaxis, vn))
            if s > 1e-06:
                cyl.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle(axis / s * np.arctan2(s, c)), center=(0, 0, 0))
            elif c < 0:
                cyl.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle([np.pi, 0, 0]), center=(0, 0, 0))
            cyl.translate((p0 + p1) / 2.0)
            cyl.paint_uniform_color(col)
            mesh += cyl
    mesh.compute_vertex_normals()
    return mesh

def render(cloud_xyz, cloud_rgb, beads, endpts, lookat, zoom, rot=None, roll=None, point_size=3.2):
    rot = ROT if rot is None else rot
    roll = VIEW_ROLL_DEG if roll is None else roll
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=W, height=Hh, visible=False)
    opt = vis.get_render_option()
    opt.point_size = point_size
    opt.background_color = np.array([1.0, 1.0, 1.0])
    if cloud_xyz is not None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(cloud_xyz)
        pcd.colors = o3d.utility.Vector3dVector(cloud_rgb)
        vis.add_geometry(pcd)
    if beads is not None:
        vis.add_geometry(beads)
    for c, pt in endpts:
        s = o3d.geometry.TriangleMesh.create_sphere(radius=0.002, resolution=10)
        s.translate(pt)
        s.paint_uniform_color(c)
        s.compute_vertex_normals()
        vis.add_geometry(s)
    ctr = vis.get_view_control()
    ctr.set_front(FRONT)
    ctr.set_up(UP)
    ctr.set_lookat(lookat)
    ctr.set_zoom(zoom)
    if rot != (0, 0):
        ctr.rotate(rot[0], rot[1])
    vis.poll_events()
    vis.update_renderer()
    img = np.asarray(vis.capture_screen_float_buffer(do_render=True))
    vis.destroy_window()
    arr = (img * 255).astype(np.uint8)
    if roll:
        arr = np.array(Image.fromarray(arr).rotate(roll, expand=False, fillcolor=(255, 255, 255)))
    return arr

def view_basis(rot=None):
    rot = ROT if rot is None else rot
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=W, height=Hh, visible=False)
    c = vis.get_view_control()
    c.set_front(FRONT)
    c.set_up(UP)
    c.set_lookat(LOOKAT)
    c.set_zoom(ZOOM)
    if rot != (0, 0):
        c.rotate(rot[0], rot[1])
    R = np.array(c.convert_to_pinhole_camera_parameters().extrinsic)[:3, :3]
    vis.destroy_window()
    return (R[0], R[1], R[2])

def rot_about(pts, axis, deg, ctr):
    axis = np.asarray(axis, float) / (np.linalg.norm(axis) + 1e-12)
    R = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * np.radians(deg))
    return (np.asarray(pts) - ctr) @ R.T + ctr

def extract_and_rot(full_img, cloud_img, cw_deg):
    diff = np.abs(full_img.astype(np.int16) - cloud_img.astype(np.int16)).sum(axis=2)
    mask = diff > 28
    traj_img = np.full_like(full_img, 255)
    traj_img[mask] = full_img[mask]
    if cw_deg and mask.any():
        ys, xs = np.where(mask)
        cx, cy = (float(xs.mean()), float(ys.mean()))
        traj_img = np.array(Image.fromarray(traj_img).rotate(-cw_deg, center=(cx, cy), resample=Image.BILINEAR, fillcolor=(255, 255, 255)))
    out = cloud_img.copy()
    m2 = traj_img.min(axis=2) < 240
    out[m2] = traj_img[m2]
    return out

def inset_into(main_img, inset_img, frac=0.42, margin=6, border=3):
    H, Wm = main_img.shape[:2]
    ih = int(H * frac)
    iw = int(inset_img.shape[1] * ih / inset_img.shape[0])
    small = np.array(Image.fromarray(inset_img).resize((iw, ih), Image.BILINEAR))
    out = main_img.copy()
    y1, x1 = (H - margin, Wm - margin)
    y0, x0 = (y1 - ih, x1 - iw)
    out[max(0, y0 - border):y1 + border, max(0, x0 - border):x1 + border] = (50, 50, 50)
    out[y0:y1, x0:x1] = small
    return out

def _grid_overlay(ax, im, ny=7, xext=(0, 10), yext=(0, 7)):
    h, w = im.shape[:2]
    nx = 10
    ax.set_xticks(np.linspace(0, w, nx + 1))
    ax.set_yticks(np.linspace(0, h, ny + 1))
    ax.set_xticklabels([f'{v:g}' for v in np.linspace(xext[0], xext[1], nx + 1)], fontsize=6)
    ax.set_yticklabels([f'{v:g}' for v in np.linspace(yext[0], yext[1], ny + 1)], fontsize=6)
    ax.set_xticks(np.linspace(0, w, nx * 3 + 1), minor=True)
    ax.set_yticks(np.linspace(0, h, ny * 3 + 1), minor=True)
    ax.grid(True, which='major', color='#0097a7', alpha=0.6, lw=0.8)
    ax.grid(True, which='minor', color='#00bcd4', alpha=0.3, lw=0.4)
    ax.tick_params(length=0)

def main():
    data = np.load(NPZ)
    preds = {tag: data[tag] for tag, _, _ in METHODS}
    mirror_rot = (-ROT[0], ROT[1])
    mirror_roll = -VIEW_ROLL_DEG
    ir_A, idn_A, fwd_A = view_basis(ROT)
    ir_B, idn_B, fwd_B = view_basis(mirror_rot)
    base = np.array(BASE_OFFSET_CM) / 100.0
    pano_off = base + PANO_NUDGE_CM[0] / 100.0 * ir_A + PANO_NUDGE_CM[1] / 100.0 * idn_A
    zoom_off = base + ZOOM_NUDGE_CM[0] / 100.0 * ir_B + ZOOM_NUDGE_CM[1] / 100.0 * idn_B
    c_off = base + C_NUDGE_CM[0] / 100.0 * ir_B + C_NUDGE_CM[1] / 100.0 * idn_B
    keys = sorted((int(k) for k in json.load(open(os.path.join(DEMO_DIR, 'data.json'))).keys()))
    frame_key = keys[len(keys) // 2]
    cloud_xyz, cloud_rgb = load_dense(frame_key)
    cloud_rgb = (1 - WHITEN_BG) * cloud_rgb + WHITEN_BG * 1.0
    print(f'dense cloud frame {frame_key}: {len(cloud_xyz)} pts')
    pano_center = np.concatenate([preds[t] + pano_off for t, _, _ in METHODS]).mean(axis=0)
    zoom_center = np.concatenate([preds[t] + zoom_off for t, _, _ in METHODS]).mean(axis=0)
    vmax = max((np.percentile(smoothness(preds[t]), 92) for t, _, _ in METHODS)) + 1e-09

    def beads_ep(tr, sm):
        return (traj_mesh(tr, sm, vmax), [([0.0, 0.9, 0.0], tr[0]), ([0.0, 0.0, 0.0], tr[-1])])
    cloud_A = render(cloud_xyz, cloud_rgb, None, [], LOOKAT, ZOOM, ROT, VIEW_ROLL_DEG)
    cloud_C = render(cloud_xyz, cloud_rgb, None, [], LOOKAT, ZOOM, mirror_rot, B_ROLL_DEG)
    row_labels = ['A crop (.3,.3)-(9,5)', 'A crop-zoom', 'B crop (.3,.3)-(9,5)', 'B crop-zoom']
    ax0a, ax1a = (int(0.4 * W), int(0.8 * W))
    ax0b, ax1b = (int(0.25 * W), int(0.8 * W))
    ay0, ay1 = (int(0.6 / 7 * Hh), int(3.2 / 7 * Hh))
    cx0, cx1 = (int(0.03 * W), int(0.9 * W))
    cy0, cy1 = (int(0.3 / 7 * Hh), int(5.0 / 7 * Hh))
    a_xe = (ax0a / W * 10, ax1a / W * 10)
    b_xe = (ax0b / W * 10, ax1b / W * 10)
    c3_xe = (cx0 / W * 10, cx1 / W * 10)
    crop_ye = (ay0 / Hh * 7, ay1 / Hh * 7)
    c3_ye = (cy0 / Hh * 7, cy1 / Hh * 7)
    rows = []
    for tag, lbl, _ in METHODS:
        sm = smoothness(preds[tag])
        pb, pep = beads_ep(smooth_traj(preds[tag] + pano_off, TRAJ_SMOOTH_W), sm)
        cb, cep = beads_ep(smooth_traj(preds[tag] + c_off, TRAJ_SMOOTH_W), sm)
        full_A = render(cloud_xyz, cloud_rgb, pb, pep, LOOKAT, ZOOM, ROT, VIEW_ROLL_DEG)
        full_C = render(cloud_xyz, cloud_rgb, cb, cep, LOOKAT, ZOOM, mirror_rot, B_ROLL_DEG)
        a_pano = extract_and_rot(full_A, cloud_A, A_TRAJ_CW_DEG)
        c_pano = extract_and_rot(full_C, cloud_C, B_TRAJ_CW_DEG)
        a_crop = a_pano[ay0:ay1, ax0a:ax1a]
        c_crop = c_pano[ay0:ay1, ax0b:ax1b]
        a_pano_c = a_pano[cy0:cy1, cx0:cx1]
        c_pano_c = c_pano[cy0:cy1, cx0:cx1]
        rows.append((lbl, a_pano_c, a_crop, c_pano_c, c_crop))
    fig, axes = plt.subplots(4, len(rows), figsize=(5.4 * len(rows), 18.0))
    for col, (lbl, a_main, a_crop, c_pano, c_crop) in enumerate(rows):
        for r, im in enumerate([a_main, a_crop, c_pano, c_crop]):
            ax = axes[r, col]
            ax.imshow(im)
            if r == 1:
                _grid_overlay(ax, im, ny=7, xext=a_xe, yext=crop_ye)
            elif r == 3:
                _grid_overlay(ax, im, ny=7, xext=b_xe, yext=crop_ye)
            else:
                _grid_overlay(ax, im, ny=7, xext=c3_xe, yext=c3_ye)
            if r == 0:
                ax.set_title(lbl, fontsize=13, fontweight='bold')
            if col == 0:
                ax.set_ylabel(row_labels[r], fontsize=11, fontweight='bold')
    sm = cm.ScalarMappable(cmap=TRAJ_CMAP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes, fraction=0.014, pad=0.01)
    cb.set_label('trajectory smoothness  (purple = smooth/OURS → green = jerky)', fontsize=9)
    fig.subplots_adjust(wspace=0.06, hspace=0.08)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / '65_traj_dense_open3d.png'
    fig.savefig(p, dpi=150, bbox_inches='tight', pad_inches=0.04)
    print('saved', p)
if __name__ == '__main__':
    main()
