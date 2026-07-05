from __future__ import annotations
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import yaml
import zarr
from PIL import Image
from scipy.ndimage import gaussian_filter
DATA_DIR = Path('/path/to/CCoL_plus/scripts/viz/figs_23demo_data/gradcam_csa')
VAL_ZARR = '/path/to/carotid_data/carotid_val.zarr'
CALIB_YAML = '/path/to/calibration_results/calibration_results0428.yaml'
RAW_RGB_DIR = '/path/to/carotid_data/carotid/data/20260428_102409_ok_qxx/rgb'
OUT_FIG = Path('/path/to/writing_tmm/figs/24_gradcam_csa_v1_panel.png')
FX, FY, CX, CY = (608.65, 609.16, 325.77, 240.07)
PLOT_Y_MIN_CAM = -0.18
ARCHS = ['dp3_baseline', 'dp3_us', 'A_vim_p1', 'B_resnet18_p1']
ARCH_LABELS = {'dp3_baseline': 'DP3$_{-\\mathrm{us}}$\n(baseline)', 'dp3_us': 'DP3$_{+\\mathrm{us}}$\n(\\texttt{dp3\\_us})', 'A_vim_p1': 'CCoL$^{\\mathrm{ViM}}$ (P1)', 'B_resnet18_p1': 'CCoL$^{\\mathrm{ResNet}}$ (P6)'}
ARCH_COLORS = {'dp3_baseline': '#888', 'dp3_us': '#ff7f0e', 'A_vim_p1': '#1f77b4', 'B_resnet18_p1': '#d62728'}
PHASES = ['locate', 'slide', 'rotate']
FRAME_INDICES = [40, 125, 210]
MODALITY_ORDER = ['point_cloud', 'us_img', 'lang']
MODALITY_LABELS = {'point_cloud': 'PC', 'us_img': 'US', 'lang': 'Lang'}

def load_meta():
    with (DATA_DIR / 'meta.json').open() as f:
        return json.load(f)

def load_pc_coords(frame_indices, val_zarr_path=VAL_ZARR):
    z = zarr.open(val_zarr_path, mode='r')
    pc = z['data/point_cloud'][:]
    n_obs = 2
    out = np.zeros((len(frame_indices), 1024, 3), dtype=np.float32)
    for slot, w in enumerate(frame_indices):
        f = min(w + n_obs - 1, pc.shape[0] - 1)
        out[slot] = pc[f, :, :3]
    return out

def load_us_imgs(frame_indices, val_zarr_path=VAL_ZARR):
    z = zarr.open(val_zarr_path, mode='r')
    us = z['data/us_img'][:]
    n_obs = 2
    out = np.zeros((len(frame_indices), 224, 224, 3), dtype=np.uint8)
    for slot, w in enumerate(frame_indices):
        f = min(w + n_obs - 1, us.shape[0] - 1)
        out[slot] = us[f]
    return out

def load_T_cam_base():
    with open(CALIB_YAML, 'r') as f:
        cfg = yaml.safe_load(f)
    T_bc = np.array(cfg['T_base_cam']['matrix'], dtype=np.float64)
    return np.linalg.inv(T_bc)

def to_cam(pts_base, T_cb):
    homo = np.concatenate([pts_base, np.ones((len(pts_base), 1))], axis=1)
    return (T_cb @ homo.T).T[:, :3]

def load_raw_rgb(frame_idx):
    p = Path(RAW_RGB_DIR) / f'{frame_idx}.png'
    if p.exists():
        return np.array(Image.open(p).convert('RGB'))
    return None

def crop_rgb_to_pc_region(rgb, pc_cam_frame, plot_xlim, plot_ylim, margin_px=8):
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

def project_cam_to_image_extent(plot_xlim, plot_ylim, z_rep):
    return (plot_xlim[0], plot_xlim[1], plot_ylim[0], plot_ylim[1])

def normalize_per_row(arr_2d):
    out = np.empty_like(arr_2d)
    for i in range(arr_2d.shape[0]):
        lo, hi = (arr_2d[i].min(), arr_2d[i].max())
        out[i] = (arr_2d[i] - lo) / max(hi - lo, 1e-08)
    return out

def render_traj_panel(fig, gs, traj_data, pc_coords):
    sub_gs = gs.subgridspec(1, 3, hspace=0.05, wspace=0.08)
    T_cb = load_T_cam_base()
    half_window = 0.04
    for j, phase in enumerate(PHASES):
        ax = fig.add_subplot(sub_gs[0, j])
        gt = traj_data['dp3_baseline']['gt'][j][:, :3]
        gt_cam = to_cam(gt, T_cb)
        cx, cy_cam = (gt_cam[0, 0], gt_cam[0, 1])
        plot_y_center = -cy_cam
        x_lim = (cx - half_window, cx + half_window)
        y_lim = (plot_y_center - half_window, plot_y_center + half_window)
        rgb = load_raw_rgb(FRAME_INDICES[j] + 1)
        if rgb is not None:
            pc_cam = to_cam(pc_coords[j], T_cb)
            rgb_c, _ = crop_rgb_to_pc_region(rgb, pc_cam, x_lim, y_lim, margin_px=4)
            if rgb_c.size > 0:
                ax.imshow(rgb_c, extent=[x_lim[0], x_lim[1], y_lim[0], y_lim[1]], aspect='auto', origin='upper', alpha=0.55, zorder=1)
        ax.plot(gt_cam[:, 0], -gt_cam[:, 1], color='black', lw=2.6, linestyle='-', alpha=0.95, zorder=5)
        ax.scatter(gt_cam[0, 0], -gt_cam[0, 1], color='black', s=80, marker='*', edgecolor='white', linewidth=1.0, zorder=7, label='EE current')
        ax.scatter(gt_cam[-1, 0], -gt_cam[-1, 1], color='black', s=55, marker='o', facecolors='none', edgecolor='black', linewidth=1.2, zorder=7, label='GT end')
        delta_strs = []
        for arch in ARCHS:
            color = ARCH_COLORS[arch]
            clean = to_cam(traj_data[arch]['clean'][j][:, :3], T_cb)
            deg = to_cam(traj_data[arch]['deg'][j][:, :3], T_cb)
            ax.plot(clean[:, 0], -clean[:, 1], color=color, lw=2.0, linestyle='-', alpha=0.92, zorder=4)
            ax.plot(deg[:, 0], -deg[:, 1], color=color, lw=1.4, linestyle='--', alpha=0.65, zorder=3)
            delta_mm = float(np.linalg.norm(traj_data[arch]['clean'][j][:, :3] - traj_data[arch]['deg'][j][:, :3], axis=1).mean() * 1000)
            short_arch = arch.replace('dp3_', '').replace('_p1', '').replace('p3_', '')
            delta_strs.append((short_arch, delta_mm, color))
        ax.set_title(phase, fontsize=11, fontweight='bold', pad=3)
        ax.set_xlim(*x_lim)
        ax.set_ylim(*y_lim)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
        sub_ax = ax.inset_axes([0.62, 0.66, 0.36, 0.3])
        xs = np.arange(len(delta_strs))
        sub_ax.bar(xs, [d for _, d, _ in delta_strs], color=[c for _, _, c in delta_strs], edgecolor='black', linewidth=0.4)
        sub_ax.set_xticks(xs)
        sub_ax.set_xticklabels([s for s, _, _ in delta_strs], fontsize=6.0, rotation=0)
        sub_ax.tick_params(axis='y', labelsize=6)
        sub_ax.set_title('$\\|clean-deg\\|_{\\bar{2}}$ (mm)', fontsize=6.5, pad=1)
        sub_ax.set_facecolor('#ffffffcc')
        for sp in sub_ax.spines.values():
            sp.set_linewidth(0.4)
        if j == 0:
            ax.set_ylabel('cam frame, $\\pm4$ cm window\nfrom GT EE', fontsize=8.5)
    from matplotlib.lines import Line2D
    legend_handles = [Line2D([0], [0], color='black', lw=2.4, label='GT (16-step)')]
    for arch in ARCHS:
        legend_handles.append(Line2D([0], [0], color=ARCH_COLORS[arch], lw=1.6, linestyle='-', label=f"{arch.replace('_', ' ')} (clean)"))
    legend_handles.append(Line2D([0], [0], color='#555', lw=1.2, linestyle='--', label='dashed = 128-pt PC (8× decimation)'))
    fig.legend(handles=legend_handles, loc='upper left', bbox_to_anchor=(gs.get_position(fig).x0, gs.get_position(fig).y1 + 0.005), ncol=3, fontsize=7.5, frameon=False, handlelength=2.5, columnspacing=1.0, handletextpad=0.5)

def render_pc_panel(fig, gs, pc_data, pc_coords, top_pct=0.25, global_norm=True):
    sub_gs = gs.subgridspec(4, 4, hspace=0.06, wspace=0.06, width_ratios=[1, 1, 1, 0.06])
    T_cb = load_T_cam_base()
    pcs_cam = np.stack([to_cam(pc_coords[j], T_cb) for j in range(len(PHASES))], 0)
    all_pc = pcs_cam.reshape(-1, 3)
    pad = 0.02
    x_lim = (all_pc[:, 0].min() - pad, all_pc[:, 0].max() + pad)
    y_max = -all_pc[:, 1].min() + pad
    y_lim = (PLOT_Y_MIN_CAM, y_max)
    rgb_crops = []
    for j, w in enumerate(FRAME_INDICES):
        frame_idx = w + 1
        rgb = load_raw_rgb(frame_idx)
        if rgb is None:
            rgb_crops.append(None)
            continue
        rgb_c, _ = crop_rgb_to_pc_region(rgb, pcs_cam[j], x_lim, y_lim, margin_px=8)
        rgb_crops.append(rgb_c)
    global_vmax = max((pc_data[a].max() for a in ARCHS)) if global_norm else 1.0
    vis_norm = global_vmax if global_norm else None
    print(f'  [PC] global vmax (raw) = {global_vmax:.4f}; ' + ', '.join((f'{a}={pc_data[a].max():.4f}' for a in ARCHS)))
    sc_handle = None
    for i, arch in enumerate(ARCHS):
        sal_raw = pc_data[arch]
        raw_peak = sal_raw.max(axis=1)
        for j, phase in enumerate(PHASES):
            ax = fig.add_subplot(sub_gs[i, j])
            if rgb_crops[j] is not None:
                ax.imshow(rgb_crops[j], extent=[x_lim[0], x_lim[1], y_lim[0], y_lim[1]], aspect='auto', origin='upper', alpha=0.55, zorder=1)
            pc_c = pcs_cam[j]
            in_view = (-pc_c[:, 1] >= y_lim[0]) & (-pc_c[:, 1] <= y_lim[1]) & (pc_c[:, 0] >= x_lim[0]) & (pc_c[:, 0] <= x_lim[1])
            s_in_raw = sal_raw[j][in_view]
            s_in = np.clip(s_in_raw / max(global_vmax, 1e-08), 0, 1)
            if len(s_in_raw) == 0:
                continue
            thresh = np.percentile(s_in_raw, 100 * (1 - top_pct))
            top_mask = s_in_raw >= thresh
            bot_mask = ~top_mask
            ax.scatter(pc_c[in_view, 0][bot_mask], -pc_c[in_view, 1][bot_mask], c='#444', s=1.4, alpha=0.18, linewidths=0, zorder=2)
            sizes = 8 + 50 * s_in[top_mask]
            sc = ax.scatter(pc_c[in_view, 0][top_mask], -pc_c[in_view, 1][top_mask], c=s_in[top_mask], s=sizes, cmap='plasma', vmin=0, vmax=1, alpha=0.92, linewidths=0.4, edgecolors='white', zorder=4)
            sc_handle = sc
            ax.text(0.98, 0.04, f'peak={raw_peak[j]:.3f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color='white', bbox=dict(facecolor='#222', edgecolor='none', alpha=0.7, pad=1.5, boxstyle='round,pad=0.2'), zorder=10)
            ax.set_xlim(*x_lim)
            ax.set_ylim(*y_lim)
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            if i == 0:
                ax.set_title(phase, fontsize=10, fontweight='bold', pad=2)
            if j == 0:
                ax.set_ylabel(ARCH_LABELS[arch], fontsize=8.5, labelpad=4)
    if sc_handle is not None:
        cax = fig.add_subplot(sub_gs[:, 3])
        cbar = fig.colorbar(sc_handle, cax=cax)
        cbar.set_label(f'PC saliency (global norm., max={global_vmax:.3f})\nonly top {int(top_pct * 100)}% points colored;\ngray dots = context, white tag = raw peak', fontsize=7.5)
        cbar.ax.tick_params(labelsize=7)

def render_us_attr_panel(fig, gs, us_attr_data, us_imgs):
    archs_with_us = [a for a in ARCHS if a in us_attr_data]
    sub_gs = gs.subgridspec(3, 4, hspace=0.06, wspace=0.06, width_ratios=[1, 1, 1, 0.06])
    cmap = matplotlib.colormaps.get_cmap('hot')
    im_handle = None
    from scipy.ndimage import zoom
    for i, arch in enumerate(archs_with_us):
        maps = us_attr_data[arch]
        arch_max = float(maps.max())
        for j, phase in enumerate(PHASES):
            ax = fig.add_subplot(sub_gs[i, j])
            us_bg = us_imgs[j]
            if us_bg.ndim == 3:
                us_bg = us_bg.astype(np.float32).mean(axis=-1)
            ax.imshow(us_bg, cmap='gray', aspect='equal', origin='upper', vmin=0, vmax=255, alpha=1.0, zorder=1)
            m = maps[j]
            zf = (224 / m.shape[0], 224 / m.shape[1])
            m_up = zoom(m, zf, order=1)
            m_n = np.clip(m_up / max(arch_max, 1e-08), 0, 1)
            rgba = cmap(m_n)
            alpha = np.clip(m_n * 1.4, 0, 0.85)
            alpha[m_n < 0.15] = 0.0
            rgba[..., 3] = alpha
            ax.imshow(rgba, aspect='equal', origin='upper', zorder=2)
            im_handle = ax.imshow(np.zeros_like(m_n), cmap='hot', vmin=0, vmax=1, aspect='equal', alpha=0.0, zorder=0)
            backbone_tag = 'Grad-CAM' if arch.startswith('B_') else 'ViM feat-norm'
            ax.text(0.97, 0.04, f'{backbone_tag}\nmax={arch_max:.2f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color='white', bbox=dict(facecolor='#222', edgecolor='none', alpha=0.7, pad=1.8, boxstyle='round,pad=0.2'), zorder=10)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            if i == 0:
                ax.set_title(phase, fontsize=10, fontweight='bold', pad=2)
            if j == 0:
                ax.set_ylabel(ARCH_LABELS[arch], fontsize=8.5, labelpad=4)
    if im_handle is not None:
        cax = fig.add_subplot(sub_gs[:, 3])
        cbar = fig.colorbar(im_handle, cax=cax)
        cbar.set_label('US encoder attribution\n(per-arch normalised;\nGrad-CAM for ResNet,\nMamba feat-norm for ViM)', fontsize=7.3)
        cbar.ax.tick_params(labelsize=7)

def render_us_panel(fig, gs, us_data, us_imgs):
    archs_with_us = [a for a in ARCHS if a in us_data]
    sub_gs = gs.subgridspec(3, 4, hspace=0.06, wspace=0.06, width_ratios=[1, 1, 1, 0.06])
    sigma_px = 16.0
    smoothed = {}
    for arch in archs_with_us:
        smoothed[arch] = np.stack([gaussian_filter(us_data[arch][j], sigma=sigma_px) for j in range(3)], axis=0)
    global_max = max((s.max() for s in smoothed.values()))
    print(f'  [US] global max (smoothed) = {global_max:.3f}; ' + ', '.join((f'{a}={smoothed[a].max():.3f}' for a in archs_with_us)))
    cmap = matplotlib.colormaps.get_cmap('hot')
    im_handle = None
    for i, arch in enumerate(archs_with_us):
        sm_arch = smoothed[arch]
        raw_peak = us_data[arch].max(axis=(1, 2))
        for j, phase in enumerate(PHASES):
            ax = fig.add_subplot(sub_gs[i, j])
            us_bg = us_imgs[j]
            if us_bg.ndim == 3:
                us_bg = us_bg.astype(np.float32).mean(axis=-1)
            ax.imshow(us_bg, cmap='gray', aspect='equal', origin='upper', vmin=0, vmax=255, alpha=1.0, zorder=1)
            sm = sm_arch[j]
            sm_n = np.clip(sm / max(global_max, 1e-08), 0, 1)
            rgba = cmap(sm_n)
            alpha = np.clip(sm_n * 1.4, 0.0, 0.85) ** 1.0
            alpha[sm_n < 0.1] = 0.0
            rgba[..., 3] = alpha
            im = ax.imshow(rgba, aspect='equal', origin='upper', zorder=2, extent=(0, 224, 224, 0))
            im_handle = ax.imshow(sm_n[np.newaxis, :, :].max(axis=0), cmap='hot', vmin=0, vmax=1, aspect='equal', origin='upper', alpha=0.0)
            peak_rel = sm.max() / max(global_max, 1e-08)
            if peak_rel >= 0.05:
                edge = 12
                sm_inner = sm.copy()
                sm_inner[:edge] = 0
                sm_inner[-edge:] = 0
                sm_inner[:, :edge] = 0
                sm_inner[:, -edge:] = 0
                py, px = np.unravel_index(np.argmax(sm_inner), sm_inner.shape)
                ax.plot(px, py, marker='+', markersize=11, mew=1.8, color='cyan', zorder=5)
            else:
                ax.text(0.5, 0.5, 'no peak > 5% of global max', transform=ax.transAxes, ha='center', va='center', fontsize=7, color='#eeeeee', style='italic', bbox=dict(facecolor='#222', edgecolor='none', alpha=0.65, pad=1.8), zorder=4)
            ax.text(0.97, 0.04, f'max={raw_peak[j]:.2f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=7.2, color='white', bbox=dict(facecolor='#222', edgecolor='none', alpha=0.7, pad=1.5, boxstyle='round,pad=0.2'), zorder=10)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            if i == 0:
                ax.set_title(phase, fontsize=10, fontweight='bold', pad=2)
            if j == 0:
                ax.set_ylabel(ARCH_LABELS[arch], fontsize=8.5, labelpad=4)
    if im_handle is not None:
        cax = fig.add_subplot(sub_gs[:, 3])
        cbar = fig.colorbar(im_handle, cax=cax)
        cbar.set_label(f'US saliency (global norm., max={global_max:.2f})\n+ marks peak location;\nwhite tag = raw peak (pre-smooth)', fontsize=7.5)
        cbar.ax.tick_params(labelsize=7)

def render_csa_panel(fig, gs, csa_g2b_data, csa_b2g_data):
    archs_with_csa = [a for a in ARCHS if a in csa_g2b_data]
    sub_gs = gs.subgridspec(2, 3, hspace=0.6, wspace=0.18)
    for i, arch in enumerate(archs_with_csa):
        g2b = csa_g2b_data[arch]
        for j, phase in enumerate(PHASES):
            ax = fig.add_subplot(sub_gs[i, j])
            row = g2b[j, 0, :]
            ax.barh([0, 1], row, color=['#1f77b4', '#888'], height=0.7)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(['pc', 'state'], fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1])
            ax.tick_params(axis='x', labelsize=7)
            ax.axvline(0.5, color='k', linestyle=':', linewidth=0.6, alpha=0.4)
            for k, v in enumerate(row):
                ax.text(min(v + 0.03, 0.92), k, f'{v:.2f}', va='center', fontsize=8)
            if i == 0:
                ax.set_title(phase, fontsize=10, fontweight='bold', pad=4)
            if j == 0:
                ax.set_ylabel(ARCH_LABELS[arch], fontsize=8.5, labelpad=4)
            for spine in ('top', 'right'):
                ax.spines[spine].set_visible(False)

def render_mc_panel(fig, gs, mc_data):
    ax = fig.add_subplot(gs)
    arch_xs = np.arange(len(ARCHS))
    bar_width = 0.22
    for k, mod in enumerate(MODALITY_ORDER):
        means = []
        for arch in ARCHS:
            vals = [f.get(mod, 0.0) for f in mc_data[arch]]
            means.append(float(np.mean(vals)) if any((v != 0 for v in vals)) else 0.0)
        ax.bar(arch_xs + (k - 1) * bar_width, means, bar_width, label=MODALITY_LABELS[mod], color={'point_cloud': '#1f77b4', 'us_img': '#ff7f0e', 'lang': '#2ca02c'}[mod], edgecolor='black', linewidth=0.4)
        for x, m in zip(arch_xs + (k - 1) * bar_width, means):
            if m > 0.02:
                ax.text(x, m + 0.015, f'{m:.2f}', ha='center', fontsize=7.5)
    ax.set_xticks(arch_xs)
    ax.set_xticklabels([ARCH_LABELS[a].replace('\n', ' ') for a in ARCHS], fontsize=8.5)
    ax.set_ylabel('$\\|F-F_{-\\mathrm{mod}}\\| \\,/\\, \\|F\\|$', fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.legend(loc='upper right', fontsize=9, frameon=True, framealpha=0.92, ncol=3)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.set_title('(D) Modality leave-one-out contribution (mean over 3 phases)', fontsize=10, loc='left', pad=4)

def render_pc_topdown_figure(pc_data, pc_coords, out_path, top_pct=0.25):
    T_cb = load_T_cam_base()
    pcs_cam = np.stack([to_cam(pc_coords[j], T_cb) for j in range(len(PHASES))], 0)
    all_pc = pcs_cam.reshape(-1, 3)
    pad = 0.02
    x_lim = (all_pc[:, 0].min() - pad, all_pc[:, 0].max() + pad)
    z_lim = (all_pc[:, 2].min() - pad, all_pc[:, 2].max() + pad)
    global_vmax = max((pc_data[a].max() for a in ARCHS))
    fig = plt.figure(figsize=(11.5, 13.0), constrained_layout=False)
    outer = GridSpec(4, 4, figure=fig, height_ratios=[1, 1, 1, 1], width_ratios=[1, 1, 1, 0.06], left=0.08, right=0.96, top=0.93, bottom=0.045, hspace=0.08, wspace=0.08)
    sc_handle = None
    for i, arch in enumerate(ARCHS):
        sal_raw = pc_data[arch]
        raw_peak = sal_raw.max(axis=1)
        for j, phase in enumerate(PHASES):
            ax = fig.add_subplot(outer[i, j])
            pc_c = pcs_cam[j]
            s_raw = sal_raw[j]
            s_n = np.clip(s_raw / max(global_vmax, 1e-08), 0, 1)
            thresh = np.percentile(s_raw, 100 * (1 - top_pct))
            top_mask = s_raw >= thresh
            ax.scatter(pc_c[:, 0], pc_c[:, 2], c='#666', s=2.0, alpha=0.2, linewidths=0, zorder=2)
            sizes = 10 + 60 * s_n[top_mask]
            sc = ax.scatter(pc_c[top_mask, 0], pc_c[top_mask, 2], c=s_n[top_mask], s=sizes, cmap='plasma', vmin=0, vmax=1, alpha=0.92, linewidths=0.4, edgecolors='white', zorder=4)
            sc_handle = sc
            ax.text(0.98, 0.04, f'peak={raw_peak[j]:.3f}', transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5, color='white', bbox=dict(facecolor='#222', edgecolor='none', alpha=0.7, pad=1.5, boxstyle='round,pad=0.2'), zorder=10)
            ax.set_xlim(*x_lim)
            ax.set_ylim(*z_lim)
            ax.set_aspect('equal')
            ax.invert_yaxis()
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.5)
            if i == 0:
                ax.set_title(phase, fontsize=11, fontweight='bold', pad=3)
            if j == 0:
                ax.set_ylabel(ARCH_LABELS[arch], fontsize=9, labelpad=4)
    if sc_handle is not None:
        cax = fig.add_subplot(outer[:, 3])
        cbar = fig.colorbar(sc_handle, cax=cax)
        cbar.set_label(f'PC saliency (global norm., max={global_vmax:.3f})\nonly top {int(top_pct * 100)}% colored; rest gray context', fontsize=8)
        cbar.ax.tick_params(labelsize=7)
    fig.suptitle('Companion view: PC input-grad saliency from TOP-DOWN camera frame ($x_\\text{cam}$ horizontal, $z_\\text{cam}$ vertical; camera-near at top) — 4 archs $\\times$ 3 phases (Locate / Slide / Rotate)', fontsize=11.5, fontweight='bold', y=0.97)
    plt.savefig(out_path, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'[wrote] {out_path}')

def main():
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    print(f"[meta] {len(meta['runs'])} archs, frames {meta['frames']}")
    pc_data, us_data, csa_b2g_data, csa_g2b_data, mc_data = ({}, {}, {}, {}, {})
    for arch in ARCHS:
        if (DATA_DIR / f'{arch}_pc.npy').exists():
            pc_data[arch] = np.load(DATA_DIR / f'{arch}_pc.npy')
        if (DATA_DIR / f'{arch}_us.npy').exists():
            us_data[arch] = np.load(DATA_DIR / f'{arch}_us.npy')
        if (DATA_DIR / f'{arch}_csa_g2b.npy').exists():
            csa_g2b_data[arch] = np.load(DATA_DIR / f'{arch}_csa_g2b.npy')
        if (DATA_DIR / f'{arch}_csa_b2g.npy').exists():
            csa_b2g_data[arch] = np.load(DATA_DIR / f'{arch}_csa_b2g.npy')
        with (DATA_DIR / f'{arch}_mc.json').open() as f:
            mc_data[arch] = json.load(f)
    traj_data = {}
    us_attr_data = {}
    for arch in ARCHS:
        traj_data[arch] = {'clean': np.load(DATA_DIR / f'{arch}_pred_clean.npy'), 'deg': np.load(DATA_DIR / f'{arch}_pred_deg.npy'), 'gt': np.load(DATA_DIR / f'{arch}_gt_action.npy')}
        if (DATA_DIR / f'{arch}_us_attr.npy').exists():
            us_attr_data[arch] = np.load(DATA_DIR / f'{arch}_us_attr.npy')
    pc_coords = load_pc_coords(FRAME_INDICES)
    us_imgs = load_us_imgs(FRAME_INDICES)
    fig = plt.figure(figsize=(15.5, 14.5), constrained_layout=False)
    outer = GridSpec(3, 2, figure=fig, height_ratios=[0.85, 1.15, 0.85], width_ratios=[1.05, 0.95], left=0.06, right=0.985, top=0.91, bottom=0.045, hspace=0.32, wspace=0.16)
    fig.text(0.06, 0.935, '(A) Behavioural evidence — predicted EE trajectory under clean (solid) vs $8{\\times}$-decimated PC (dashed); GT in black. CSA archs (P1, P6) keep their trajectory under decimation; non-CSA archs drift.', fontsize=10.5, fontweight='bold', ha='left')
    fig.text(0.06, 0.6, '(B) Encoder-level US attribution — Grad-CAM on ResNet-18 (P6, $7{\\times}7$ feature map); per-patch feature norm on ViM-Tiny (P1, dp3\\_us, $14{\\times}14$ pre-pool Mamba). Magnitudes are per-arch normalised; cross-arch comparison via the text tag.', fontsize=10.5, fontweight='bold', ha='left')
    fig.text(0.06, 0.27, '(C) CSA $g\\!\\to\\!b$ attention — lang attends to \\{pc, state\\}; $b\\!\\to\\!g$ degenerate at $\\equiv 1$ with 1 guide token (omitted).', fontsize=10.5, fontweight='bold', ha='left')
    row0 = outer[0, :].subgridspec(1, 1)
    render_traj_panel(fig, row0[0, 0], traj_data, pc_coords)
    row1 = outer[1, :].subgridspec(1, 1)
    render_us_attr_panel(fig, row1[0, 0], us_attr_data, us_imgs)
    render_csa_panel(fig, outer[2, 0], csa_g2b_data, csa_b2g_data)
    render_mc_panel(fig, outer[2, 1], mc_data)
    fig.suptitle('Grad-CAM / CSA evidence for \\S sec:v0\\_pc\\_diagnostic Finding 2 (B+C round) — v1-clean 23demo, 4-arch suite at val-episode frames 40 / 125 / 210 (Locate / Slide / Rotate)', fontsize=12.5, fontweight='bold', y=0.97)
    plt.savefig(OUT_FIG, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'[wrote] {OUT_FIG}')
    rotated_out = OUT_FIG.with_name(OUT_FIG.stem + '_rotated.png')
    render_pc_topdown_figure(pc_data, pc_coords, rotated_out, top_pct=0.25)
    md = OUT_FIG.with_suffix('.md')
    with md.open('w') as f:
        f.write('# Grad-CAM / CSA evidence — auto-generated\n\n')
        f.write(f'Frames (val zarr window indices): {FRAME_INDICES} → {[p for p in PHASES]}\n\n')
        f.write('## Modality leave-one-out (mean over 3 phases)\n\n')
        f.write('| arch | PC | US | Lang |\n|---|---|---|---|\n')
        for arch in ARCHS:
            row = mc_data[arch]
            keys = MODALITY_ORDER
            means = {k: float(np.mean([f.get(k, np.nan) for f in row])) for k in keys}
            f.write(f'| {arch} | ' + ' | '.join((f'{means[k]:.3f}' if not np.isnan(means[k]) else '—' for k in keys)) + ' |\n')
        f.write('\n## CSA g→b attention (lang attends to base, mean over 3 phases)\n\n')
        f.write('| arch | lang→pc | lang→state |\n|---|---|---|\n')
        for arch in [a for a in ARCHS if a in csa_g2b_data]:
            g = csa_g2b_data[arch].mean(0)[0]
            f.write(f'| {arch} | {g[0]:.3f} | {g[1]:.3f} |\n')
    print(f'[wrote] {md}')
if __name__ == '__main__':
    main()
