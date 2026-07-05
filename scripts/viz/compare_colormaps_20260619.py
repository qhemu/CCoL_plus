import os
import json
import importlib.util
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as L
HERE = '/path/to/CCoL_plus/scripts/viz'
spec = importlib.util.spec_from_file_location('rtd', HERE + '/render_traj_dense_open3d_20260619.py')
rtd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rtd)
CMAPS = {'magenta-teal': L.from_list('e', ['#d500f9', '#dddddd', '#00bfa5']), 'turbo': plt.cm.turbo, 'indigo-orange': L.from_list('d', ['#3d00b8', '#b388ff', '#ff8f00']), 'plasma': plt.cm.plasma, 'viridis': plt.cm.viridis}
METHODS = [('M3_dp3_us_20p3_20260530', 'DP3 w/ US'), ('M3_flowpolicy_20p3_20260530', 'FlowPolicy w/ US'), ('M3_abl_noCSA_20p3_20260530', 'CCoL w/o CSA'), ('M3_abl_noODE_20p3_20260530', 'CCoL w/o MCC'), ('M3_A_vim_p1_20p3_20260530', 'CCoL (ours)')]
data = np.load(rtd.NPZ)
preds = {t: data[t] for t, _ in METHODS}
ir_A, idn_A, _ = rtd.view_basis(rtd.ROT)
base = np.array(rtd.BASE_OFFSET_CM) / 100.0
pano_off = base + rtd.PANO_NUDGE_CM[0] / 100.0 * ir_A + rtd.PANO_NUDGE_CM[1] / 100.0 * idn_A
keys = sorted((int(k) for k in json.load(open(os.path.join(rtd.DEMO_DIR, 'data.json'))).keys()))
cloud_xyz, cloud_rgb = rtd.load_dense(keys[len(keys) // 2])
cloud_rgb = (1 - rtd.WHITEN_BG) * cloud_rgb + rtd.WHITEN_BG * 1.0
vmax = max((np.percentile(rtd.smoothness(preds[t]), 92) for t, _ in METHODS)) + 1e-09
cloud_A = rtd.render(cloud_xyz, cloud_rgb, None, [], rtd.LOOKAT, rtd.ZOOM, rtd.ROT, rtd.VIEW_ROLL_DEG)
cx0, cx1 = (int(0.03 * rtd.W), int(0.9 * rtd.W))
cy0, cy1 = (int(0.3 / 7 * rtd.Hh), int(5.0 / 7 * rtd.Hh))

def crop(t):
    sm = rtd.smoothness(preds[t])
    tr = rtd.smooth_traj(preds[t] + pano_off, rtd.TRAJ_SMOOTH_W)
    beads = rtd.traj_mesh(tr, sm, vmax)
    ep = [([0.0, 0.9, 0.0], tr[0]), ([0.0, 0.0, 0.0], tr[-1])]
    full = rtd.render(cloud_xyz, cloud_rgb, beads, ep, rtd.LOOKAT, rtd.ZOOM, rtd.ROT, rtd.VIEW_ROLL_DEG)
    return rtd.extract_and_rot(full, cloud_A, rtd.A_TRAJ_CW_DEG)[cy0:cy1, cx0:cx1]
nC, nM = (len(CMAPS), len(METHODS))
fig, axes = plt.subplots(nC, nM, figsize=(3.6 * nM, 2.3 * nC))
for i, (cn, cm) in enumerate(CMAPS.items()):
    rtd.TRAJ_CMAP = cm
    for j, (t, lbl) in enumerate(METHODS):
        ax = axes[i, j]
        ax.imshow(crop(t))
        ax.set_xticks([])
        ax.set_yticks([])
        if i == 0:
            ax.set_title(lbl, fontsize=12, fontweight='bold')
        if j == 0:
            ax.set_ylabel(cn, fontsize=13, fontweight='bold')
    print(f'  done {cn}', flush=True)
fig.tight_layout()
fig.subplots_adjust(wspace=0.03, hspace=0.05)
p = HERE + '/figs_20p3_data/colormap_on_traj.png'
fig.savefig(p, dpi=110, bbox_inches='tight')
print('saved', p)
