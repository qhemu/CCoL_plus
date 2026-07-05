import os
import numpy as np
import torch
import zarr
import wandb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from termcolor import cprint
DIM_NAMES = ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz', '_d7', '_d8', '_d9', '_d10', '_d11', '_d12']
N_VALID_ACTION_DIMS = 7

def _load_val_episode(val_zarr_path, keys=None):
    z = zarr.open(val_zarr_path, 'r')
    episode_ends = z['meta/episode_ends'][:]
    ep_start = 0
    ep_end = int(episode_ends[0])
    default_keys = ['point_cloud', 'state', 'action']
    if keys:
        default_keys = list(set(default_keys + keys))
    data = {}
    available_keys = list(z['data'].keys())
    for k in default_keys:
        if k in available_keys:
            data[k] = z[f'data/{k}'][ep_start:ep_end]
        else:
            cprint(f"[Val] Warning: key '{k}' not found in val zarr, skipping", 'yellow')
    return data

def _build_sequential_batches(val_data, dataset_obj, device):
    T_total = val_data['action'].shape[0]
    horizon = dataset_obj.horizon
    pad_before = dataset_obj.pad_before
    pad_after = horizon - 1
    padded = {}
    for k, v in val_data.items():
        pad_front = np.repeat(v[:1], pad_before, axis=0)
        pad_back = np.repeat(v[-1:], pad_after, axis=0)
        padded[k] = np.concatenate([pad_front, v, pad_back], axis=0)
    batches = []
    for t in range(T_total):
        start = t
        end = start + horizon
        sample = {k: padded[k][start:end] for k in padded}
        data = dataset_obj._sample_to_data(sample)
        batch = {}
        for key in data:
            if isinstance(data[key], dict):
                batch[key] = {sk: torch.from_numpy(sv).unsqueeze(0) for sk, sv in data[key].items()}
            else:
                batch[key] = torch.from_numpy(data[key]).unsqueeze(0)
        batches.append(batch)
    gt_actions = val_data['action']
    return (batches, gt_actions)

def _run_inference(batches, policy, n_obs_steps):
    pred_list = []
    all_preds = []
    device = policy.device
    for batch in batches:
        obs_dict = {k: v.to(device) if isinstance(v, torch.Tensor) else {sk: sv.to(device) for sk, sv in v.items()} for k, v in batch['obs'].items()}
        result = policy.predict_action(obs_dict)
        action_pred = result['action_pred']
        ap = action_pred[0].cpu().numpy()
        all_preds.append(ap)
        pred_list.append(ap[n_obs_steps - 1])
    pred_actions = np.stack(pred_list, axis=0)
    return (pred_actions, all_preds)

def _plot_trajectory(pred_actions, gt_actions, epoch):
    T = gt_actions.shape[0]
    n_plot = 7
    pose_names = ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']
    fig, axes = plt.subplots(n_plot, 1, figsize=(14, 2.2 * n_plot), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(range(T), gt_actions[:, i], 'b-', label='GT', linewidth=1.2, alpha=0.85)
        ax.plot(range(T), pred_actions[:, i], 'r--', label='Pred', linewidth=1.2, alpha=0.85)
        ax.set_ylabel(pose_names[i], fontsize=9)
        ax.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel('Timestep')
    fig.suptitle(f'Val Pose Trajectory (7D) | Epoch {epoch} | {T} steps', fontsize=11)
    fig.tight_layout()
    return fig

def _render_pointcloud_video(point_cloud, epoch, vis_dir):
    try:
        import imageio
    except ImportError:
        cprint('[Val] imageio not installed, skip point cloud video', 'yellow')
        return None
    T = point_cloud.shape[0]
    fig = plt.figure(figsize=(8, 6), dpi=100)
    frames = []
    for idx in range(T):
        pts = point_cloud[idx]
        xyz = pts[:, :3]
        rgb = pts[:, 3:6]
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        rgb = np.clip(rgb, 0, 1)
        fig.clf()
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(xyz[:, 0], xyz[:, 2], -xyz[:, 1], c=rgb, s=8, depthshade=False)
        ax.set_xlabel('X')
        ax.set_ylabel('Z (depth)')
        ax.set_zlabel('-Y')
        ax.set_title(f'Val PointCloud | Epoch {epoch} | F{idx}/{T - 1}')
        ax.view_init(elev=30, azim=-90)
        fig.tight_layout()
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(frame)
    plt.close(fig)
    vid_path = os.path.join(vis_dir, f'val_pointcloud_ep{epoch}.mp4')
    imageio.mimwrite(vid_path, frames, fps=10, quality=8)
    return vid_path

def _render_trajectory_video(pred_actions, gt_actions, epoch, vis_dir):
    try:
        import imageio
    except ImportError:
        cprint('[Val] imageio not installed, skip trajectory video', 'yellow')
        return None
    T = gt_actions.shape[0]
    frames = []
    fig = plt.figure(figsize=(14, 6), dpi=100)
    for t in range(T):
        fig.clf()
        ax3d = fig.add_subplot(121, projection='3d')
        ax3d.plot(gt_actions[:t + 1, 0], gt_actions[:t + 1, 2], -gt_actions[:t + 1, 1], 'b-', label='GT', linewidth=2, alpha=0.8)
        ax3d.plot(pred_actions[:t + 1, 0], pred_actions[:t + 1, 2], -pred_actions[:t + 1, 1], 'r--', label='Pred', linewidth=2, alpha=0.8)
        ax3d.scatter(gt_actions[t, 0], gt_actions[t, 2], -gt_actions[t, 1], c='green', s=60, marker='o', zorder=5)
        ax3d.scatter(pred_actions[t, 0], pred_actions[t, 2], -pred_actions[t, 1], c='red', s=60, marker='x', zorder=5)
        ax3d.set_xlabel('X')
        ax3d.set_ylabel('Z (depth)')
        ax3d.set_zlabel('-Y')
        ax3d.set_title(f'3D Trajectory | F{t}/{T - 1}')
        ax3d.legend(fontsize=7)
        ax_bar = fig.add_subplot(122)
        dim_names = ['x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']
        x_pos = np.arange(7)
        width = 0.35
        ax_bar.bar(x_pos - width / 2, gt_actions[t, :7], width, label='GT', color='#2196F3')
        ax_bar.bar(x_pos + width / 2, pred_actions[t, :7], width, label='Pred', color='#F44336')
        ax_bar.set_xticks(x_pos)
        ax_bar.set_xticklabels(dim_names, fontsize=8)
        ax_bar.set_title(f'Pose (7D) | F{t}/{T - 1}')
        ax_bar.legend(fontsize=7)
        ax_bar.grid(axis='y', alpha=0.3)
        fig.suptitle(f'Val Trajectory | Epoch {epoch}', fontsize=11)
        fig.tight_layout()
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(frame)
    plt.close(fig)
    vid_path = os.path.join(vis_dir, f'val_trajectory_ep{epoch}.mp4')
    imageio.mimwrite(vid_path, frames, fps=10, quality=8)
    return vid_path

def _plot_per_dim_mse(pred_actions, gt_actions, epoch):
    D = N_VALID_ACTION_DIMS
    per_dim_mse_all = np.mean((pred_actions - gt_actions) ** 2, axis=0)
    per_dim_mse = per_dim_mse_all[:D]
    names = DIM_NAMES[:D]
    colors = ['#2196F3'] * 3
    colors += ['#FF9800'] * 4
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(range(D), per_dim_mse, color=colors[:D], edgecolor='white', linewidth=0.5)
    ax.set_xticks(range(D))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel('MSE')
    ax.set_title(f'Val Per-Dim MSE (7D Pose) | Epoch {epoch} | Total={np.sum(per_dim_mse):.6f}')
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, per_dim_mse):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f'{val:.5f}', ha='center', va='bottom', fontsize=7)
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2196F3', label='Position (xyz)'), Patch(facecolor='#FF9800', label='Quaternion')]
    ax.legend(handles=legend_elements, fontsize=8)
    fig.tight_layout()
    return (fig, per_dim_mse)

def _plot_error_heatmap(all_action_preds, gt_actions, n_obs_steps, epoch):
    horizon = all_action_preds[0].shape[0]
    D = N_VALID_ACTION_DIMS
    T_total = len(all_action_preds)
    error_sum = np.zeros((horizon, D))
    count = np.zeros((horizon, 1))
    for t in range(T_total):
        pred_window = all_action_preds[t][:, :D]
        gt_start = t
        gt_end = min(t + horizon, len(gt_actions))
        valid_len = gt_end - gt_start
        if valid_len <= 0:
            continue
        gt_window = gt_actions[gt_start:gt_end, :D]
        error = (pred_window[:valid_len] - gt_window) ** 2
        error_sum[:valid_len] += error
        count[:valid_len] += 1
    count = np.maximum(count, 1)
    avg_error = error_sum / count
    names = DIM_NAMES[:D]
    fig, ax = plt.subplots(figsize=(12, 4))
    im = ax.imshow(avg_error.T, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    ax.set_xlabel('Horizon Step')
    ax.set_ylabel('Action Dimension')
    ax.set_yticks(range(D))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_title(f'Val Pose Error Heatmap (7D MSE) | Epoch {epoch}')
    plt.colorbar(im, ax=ax, label='MSE')
    fig.tight_layout()
    return fig

def run_carotid_validation(policy, dataset_obj, device, epoch, output_dir, val_zarr_path=None, n_obs_steps=2):
    log = {}
    if val_zarr_path is None:
        train_zarr = dataset_obj.replay_buffer.path if hasattr(dataset_obj.replay_buffer, 'path') else None
        if train_zarr:
            val_zarr_path = os.path.join(os.path.dirname(train_zarr), 'carotid_val.zarr')
        else:
            val_zarr_path = os.path.join(os.path.dirname(__file__), 'data', 'carotid_val.zarr')
    if not os.path.exists(val_zarr_path):
        cprint(f'[Val] carotid_val.zarr not found: {val_zarr_path}', 'red')
        return log
    cprint(f'[Val] Running carotid validation (epoch {epoch})...', 'cyan')
    extra_keys = []
    if dataset_obj.use_us_img:
        extra_keys.append('us_img')
    if dataset_obj.use_wrench:
        extra_keys.append('wrench')
    val_data = _load_val_episode(val_zarr_path, keys=extra_keys)
    T_ep = val_data['action'].shape[0]
    if dataset_obj.use_us_img and 'us_img' not in val_data:
        cprint('[Val] us_img not in val zarr, filling zeros', 'yellow')
        us_h, us_w = (224, 224)
        val_data['us_img'] = np.zeros((T_ep, us_h, us_w, 3), dtype=np.uint8)
    if dataset_obj.use_wrench and 'wrench' not in val_data:
        cprint('[Val] wrench not in val zarr, filling zeros (6,)', 'yellow')
        val_data['wrench'] = np.zeros((T_ep, 6), dtype=np.float32)
    batches, gt_actions = _build_sequential_batches(val_data, dataset_obj, device)
    with torch.no_grad():
        val_losses = []
        pred_actions, all_action_preds = ([], [])
        for batch in batches:
            obs_dict = {k: v.to(device) for k, v in batch['obs'].items()}
            gt_action_batch = batch['action'].to(device)
            result = policy.predict_action(obs_dict)
            action_pred = result['action_pred']
            loss = torch.nn.functional.mse_loss(action_pred, gt_action_batch)
            val_losses.append(loss.item())
            ap = action_pred[0].cpu().numpy()
            all_action_preds.append(ap)
            pred_actions.append(ap[n_obs_steps - 1])
    pred_actions = np.stack(pred_actions, axis=0)
    val_loss = np.mean(val_losses)
    log['val/loss'] = val_loss
    per_dim_mse_all = np.mean((pred_actions - gt_actions) ** 2, axis=0)
    log['val/mse_position'] = float(np.mean(per_dim_mse_all[:3]))
    log['val/mse_quaternion'] = float(np.mean(per_dim_mse_all[3:7]))
    cprint(f"[Val] val_loss={val_loss:.6f} (pos={log['val/mse_position']:.6f} quat={log['val/mse_quaternion']:.6f})", 'cyan')
    vis_dir = os.path.join(output_dir, 'vis_val')
    os.makedirs(vis_dir, exist_ok=True)
    try:
        fig_traj = _plot_trajectory(pred_actions, gt_actions, epoch)
        path = os.path.join(vis_dir, f'val_trajectory_ep{epoch}.png')
        fig_traj.savefig(path, dpi=120)
        log['val/trajectory'] = wandb.Image(fig_traj)
        plt.close(fig_traj)
        traj_vid_path = _render_trajectory_video(pred_actions, gt_actions, epoch, vis_dir)
        if traj_vid_path:
            log['val/trajectory_video'] = wandb.Video(traj_vid_path, fps=10, format='mp4')
        fig_mse, per_dim_mse = _plot_per_dim_mse(pred_actions, gt_actions, epoch)
        path = os.path.join(vis_dir, f'val_per_dim_mse_ep{epoch}.png')
        fig_mse.savefig(path, dpi=120)
        plt.close(fig_mse)
        fig_hm = _plot_error_heatmap(all_action_preds, gt_actions, n_obs_steps, epoch)
        path = os.path.join(vis_dir, f'val_error_heatmap_ep{epoch}.png')
        fig_hm.savefig(path, dpi=120)
        log['val/error_heatmap'] = wandb.Image(fig_hm)
        plt.close(fig_hm)
        cprint(f"[Val] Saved {len([k for k in log if 'val/' in k])} items to wandb", 'green')
    except Exception as e:
        cprint(f'[Val] Visualization failed: {e}', 'red')
        import traceback
        traceback.print_exc()
    return log
