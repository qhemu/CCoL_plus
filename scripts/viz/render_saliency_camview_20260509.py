from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml
import zarr
from PIL import Image
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / 'figs_v0_data'
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
CALIB_YAML = '/path/to/calibration_results/calibration_results0428.yaml'
RAW_RGB_DIR = '/path/to/carotid_data/carotid/data/20260428_102409_ok_qxx/rgb'
PHASES = [(0, 80, 'locate'), (80, 170, 'slide'), (170, 250, 'rotate')]
PHASE_COLOR = {'locate': '#dba752', 'slide': '#5fa1d4', 'rotate': '#5db968'}
REP = [(40, 'locate'), (125, 'slide'), (210, 'rotate')]
PLOT_Y_MIN = -0.18
FX, FY, CX, CY = (608.65, 609.16, 325.77, 240.07)

def load_T_cam_base() -> np.ndarray:
    with open(CALIB_YAML, 'r') as f:
        cfg = yaml.safe_load(f)
    T_bc = np.array(cfg['T_base_cam']['matrix'], dtype=np.float64)
    return np.linalg.inv(T_bc)

def to_cam(pts_base: np.ndarray, T_cb: np.ndarray) -> np.ndarray:
    homo = np.concatenate([pts_base, np.ones((len(pts_base), 1))], axis=1)
    return (T_cb @ homo.T).T[:, :3]

def percentile_clip(x: np.ndarray, p_lo: float=0, p_hi: float=99) -> np.ndarray:
    lo = np.percentile(x, p_lo)
    hi = np.percentile(x, p_hi)
    if hi <= lo:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0, 1).astype(np.float32)

def render(ax, pc_cam: np.ndarray, sal: np.ndarray, ee_cam: np.ndarray, current_frame: int, phase: str, xlim, ylim) -> object:
    sal_n = percentile_clip(sal, 0, 99)
    sizes = 6 + 35 * sal_n
    sc = ax.scatter(pc_cam[:, 0], -pc_cam[:, 1], c=sal_n, s=sizes, cmap='hot', vmin=0, vmax=1, alpha=0.85, linewidths=0)
    ax.plot(ee_cam[:, 0], -ee_cam[:, 1], color='#444', lw=0.8, alpha=0.4, zorder=2)
    s, e, _ = next((p for p in PHASES if p[2] == phase))
    seg = ee_cam[s:current_frame + 1]
    if len(seg) > 1:
        ax.plot(seg[:, 0], -seg[:, 1], color=PHASE_COLOR[phase], lw=3.0, alpha=0.95, zorder=4)
    cur = ee_cam[current_frame]
    ax.scatter([cur[0]], [-cur[1]], s=240, marker='o', c=PHASE_COLOR[phase], edgecolor='black', linewidths=1.8, zorder=10)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.set_xlabel('$x_\\text{cam}$  (m, right=+)', fontsize=9)
    ax.set_ylabel('$-y_\\text{cam}$  (m, up=+)', fontsize=9)
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.2)
    return sc

def load_raw_rgb(frame_idx: int) -> np.ndarray:
    p = Path(RAW_RGB_DIR) / f'{frame_idx}.png'
    if p.exists():
        return np.array(Image.open(p).convert('RGB'))
    return None

def crop_rgb_to_pc_region(rgb: np.ndarray, pc_cam_frame: np.ndarray, plot_xlim, plot_ylim, margin_px: int=8) -> tuple[np.ndarray, tuple]:
    x = pc_cam_frame[:, 0]
    y = pc_cam_frame[:, 1]
    z = pc_cam_frame[:, 2]
    plot_y = -y
    valid = (z > 0) & (plot_y >= plot_ylim[0]) & (plot_y <= plot_ylim[1]) & (x >= plot_xlim[0]) & (x <= plot_xlim[1])
    if not valid.any():
        return (rgb, (0, 0, rgb.shape[1], rgb.shape[0]))
    z_rep = float(np.median(z[valid]))
    x_min, x_max = plot_xlim
    plot_y_min, plot_y_max = plot_ylim
    y_cam_lo = -plot_y_max
    y_cam_hi = -plot_y_min
    corners = np.array([[x_min, y_cam_lo, z_rep], [x_min, y_cam_hi, z_rep], [x_max, y_cam_lo, z_rep], [x_max, y_cam_hi, z_rep]])
    u = FX * corners[:, 0] / corners[:, 2] + CX
    v = FY * corners[:, 1] / corners[:, 2] + CY
    u_lo = max(0, int(u.min()) - margin_px)
    v_lo = max(0, int(v.min()) - margin_px)
    u_hi = min(rgb.shape[1], int(u.max()) + margin_px)
    v_hi = min(rgb.shape[0], int(v.max()) + margin_px)
    return (rgb[v_lo:v_hi, u_lo:u_hi], (u_lo, v_lo, u_hi, v_hi))

def main() -> None:
    pc_sal = np.load(DATA_DIR / '50_saliency_pc.npy')
    z = zarr.open(VAL_ZARR, 'r')
    pcs = z['data/point_cloud'][:]
    states = z['data/state'][:]
    rgb_imgs = z['data/img'][:]
    ee_base = states[:, :3]
    T_cb = load_T_cam_base()
    print('T_cam_base loaded:')
    print(T_cb)
    pcs_cam = []
    for i in range(len(pcs)):
        pcs_cam.append(to_cam(pcs[i, :, :3], T_cb))
    pcs_cam = np.stack(pcs_cam, axis=0)
    ee_cam = to_cam(ee_base, T_cb)
    all_pc = pcs_cam.reshape(-1, 3)
    pad = 0.02
    x_lim = (all_pc[:, 0].min() - pad, all_pc[:, 0].max() + pad)
    y_max = -all_pc[:, 1].min() + pad
    y_lim = (PLOT_Y_MIN, y_max)
    fig, axes = plt.subplots(3, len(REP), figsize=(4.0 * len(REP), 10.5))
    sc = None
    for k, (frame_idx, phase) in enumerate(REP):
        rgb = load_raw_rgb(frame_idx)
        if rgb is None:
            rgb = rgb_imgs[frame_idx]
        axes[0, k].imshow(rgb)
        axes[0, k].set_xticks([])
        axes[0, k].set_yticks([])
        rgb_crop, _ = crop_rgb_to_pc_region(rgb, pcs_cam[frame_idx], x_lim, y_lim, margin_px=8)
        axes[1, k].imshow(rgb_crop)
        axes[1, k].set_xticks([])
        axes[1, k].set_yticks([])
        sc = render(axes[2, k], pcs_cam[frame_idx], pc_sal[frame_idx], ee_cam, frame_idx, phase, x_lim, y_lim)
    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes[2, :].ravel().tolist(), fraction=0.02, pad=0.02)
        cbar.set_label('normalized saliency  $\\partial\\|F_t\\|^2 / \\partial\\mathbf{P}_t$', fontsize=9)
        cbar.ax.tick_params(labelsize=7)
    for ext in ('png', 'pdf'):
        out = DATA_DIR / f'54_saliency_camview.{ext}'
        fig.savefig(out, dpi=150, bbox_inches='tight')
        print(f'saved: {out}')
if __name__ == '__main__':
    main()
