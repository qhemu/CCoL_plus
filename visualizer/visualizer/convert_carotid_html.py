import sys, numpy as np
from PIL import Image
sys.path.insert(0, 'visualizer')
from visualizer import Visualizer
frame_id = 742
demo = '/path/to/CCoL_plus/carotid_3da/data/carotid/20260403_180619'
depth = np.loadtxt(f'{demo}/depth/{frame_id}.txt')
rgb = np.array(Image.open(f'{demo}/rgb/{frame_id}.png'))
FX, FY, CX, CY = (608.646179, 609.158203, 325.76593, 240.067123)
H, W = depth.shape
u, v = np.meshgrid(np.arange(W), np.arange(H))
z = depth * 0.001
x = (u - CX) * z / FX
y = (v - CY) * z / FY
valid = z > 0
xyz = np.stack([x[valid], y[valid], z[valid]], axis=-1)
rgb_v = rgb[valid].astype(np.float64)
xyz[:, 1] = -xyz[:, 1]
pc = np.hstack([xyz, rgb_v])
vis = Visualizer()
vis.save_visualization_to_file(pc, f'frame{frame_id}.html')
vis.visualize_pointcloud_and_save(pc, f'frame{frame_id}.png')
