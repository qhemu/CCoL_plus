from __future__ import annotations
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
import dill
import hydra
import numpy as np
import torch
import yaml
PROJECT_DIR = Path('/path/to/CCoL_plus/carotid_3da')
sys.path.insert(0, str(PROJECT_DIR))

@dataclass
class ObsFrame:
    point_cloud: np.ndarray
    agent_pos: np.ndarray
    us_img: np.ndarray
    wrench: np.ndarray
    timestamp: float

@dataclass
class SafetyConfig:
    workspace_min_xyz: tuple = (0.3, -0.2, 0.1)
    workspace_max_xyz: tuple = (0.8, 0.3, 0.4)
    max_force_n: float = 6.0
    max_torque_nm: float = 1.0
    max_xyz_step_m: float = 0.01
    max_quat_step_deg: float = 5.0

def load_policy(ckpt_path: Path, device: str):
    from train import TrainDP3Workspace
    payload = torch.load(ckpt_path, map_location='cpu', pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    cfg.training.device = device
    workspace = TrainDP3Workspace(cfg, output_dir=str(ckpt_path.parent.parent))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    normalizer = dataset.get_normalizer()
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.set_normalizer(normalizer)
    policy.eval()
    policy.to(device)
    return (cfg, policy)

def init_realsense(serial: str | None) -> 'RealSensePipeline':
    raise NotImplementedError('Hardware team: pyrealsense2 pipeline init')

def init_ultrasound(dev: str) -> 'USGrabber':
    raise NotImplementedError('Hardware team: V4L2 / SDK init')

def init_franka(ip: str) -> 'FrankaInterface':
    raise NotImplementedError('Hardware team: libfranka cartesian impedance init')

def grab_obs(rs, us, fr, calib_T_base_cam) -> ObsFrame:
    raise NotImplementedError('Hardware team: synchronised obs grab')

def is_action_safe(target_pose: np.ndarray, current_pose: np.ndarray, wrench: np.ndarray, safety: SafetyConfig) -> tuple[bool, str]:
    for axis, lo, hi in zip(range(3), safety.workspace_min_xyz, safety.workspace_max_xyz):
        if target_pose[axis] < lo or target_pose[axis] > hi:
            return (False, f'target xyz[{axis}]={target_pose[axis]:.3f} out of [{lo:.3f},{hi:.3f}]')
    dxyz = np.linalg.norm(target_pose[:3] - current_pose[:3])
    if dxyz > safety.max_xyz_step_m:
        return (False, f'target step {dxyz * 1000:.1f}mm exceeds {safety.max_xyz_step_m * 1000:.0f}mm')
    f_mag = float(np.linalg.norm(wrench[:3]))
    if f_mag > safety.max_force_n:
        return (False, f'|F|={f_mag:.2f}N exceeds {safety.max_force_n:.1f}N')
    t_mag = float(np.linalg.norm(wrench[3:]))
    if t_mag > safety.max_torque_nm:
        return (False, f'|T|={t_mag:.2f}Nm exceeds {safety.max_torque_nm:.1f}Nm')
    return (True, 'ok')

def run_session(args):
    from diffusion_policy_3d.common.pytorch_util import dict_apply
    ckpt_path = Path(args.ckpt)
    cfg, policy = load_policy(ckpt_path, args.device)
    n_obs = cfg.n_obs_steps
    n_action_steps = cfg.n_action_steps
    horizon = cfg.horizon
    safety = SafetyConfig(max_force_n=args.max_force_n, max_torque_nm=args.max_torque_nm)
    rs = init_realsense(args.realsense_serial)
    us = init_ultrasound(args.us_grabber_dev)
    fr = init_franka(args.franka_ip)
    with open(args.calib_yaml) as f:
        calib = yaml.safe_load(f)
    T_base_cam = np.array(calib['T_base_cam']['matrix'], dtype=np.float64)
    logdir = Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    log = []
    obs_buf: list[ObsFrame] = []
    print('[deploy] entering control loop. Ctrl-C to abort.')
    try:
        step = 0
        while step < args.max_steps:
            t_loop = time.time()
            obs = grab_obs(rs, us, fr, T_base_cam)
            obs_buf.append(obs)
            if len(obs_buf) > n_obs:
                obs_buf.pop(0)
            if len(obs_buf) < n_obs:
                time.sleep(1.0 / args.control_hz)
                continue
            obs_dict = {'point_cloud': torch.from_numpy(np.stack([o.point_cloud for o in obs_buf])).unsqueeze(0).float().to(args.device), 'agent_pos': torch.from_numpy(np.stack([o.agent_pos for o in obs_buf])).unsqueeze(0).float().to(args.device), 'us_img': torch.from_numpy(np.stack([o.us_img for o in obs_buf])).unsqueeze(0).float().to(args.device), 'wrench': torch.from_numpy(np.stack([o.wrench for o in obs_buf])).unsqueeze(0).float().to(args.device)}
            with torch.no_grad():
                pred = policy.predict_action(obs_dict)
            chunk = pred['action_pred'][0].cpu().numpy()
            current = obs_buf[-1].agent_pos
            for j in range(n_action_steps):
                target = chunk[j]
                ok, reason = is_action_safe(target, current, obs_buf[-1].wrench, safety)
                if not ok:
                    print(f'[safety] step {step + j} blocked: {reason}; holding pose.')
                    target = current
                fr.set_cartesian_target(target)
                log.append({'t': time.time(), 'step': step + j, 'target': target.tolist(), 'current': current.tolist(), 'wrench': obs_buf[-1].wrench.tolist(), 'safe_ok': ok, 'safe_reason': reason})
                time.sleep(max(0, 1.0 / args.control_hz - (time.time() - t_loop) / max(j + 1, 1)))
                current = target
            step += n_action_steps
    except KeyboardInterrupt:
        print('[deploy] aborted by user')
    finally:
        log_path = logdir / 'trial_log.json'
        with open(log_path, 'w') as f:
            json.dump(log, f, indent=2)
        print(f'[deploy] wrote {log_path}')
        try:
            iqs = input('Clinician IQS rating (1-5, blank to skip): ').strip()
            note = input('Free-text note: ').strip()
            with open(logdir / 'iqs.json', 'w') as f:
                json.dump({'iqs': iqs, 'note': note}, f, indent=2)
        except EOFError:
            pass

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True, help='path to .pth checkpoint')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--realsense_serial', default=None)
    p.add_argument('--us_grabber_dev', default='/dev/video2')
    p.add_argument('--franka_ip', default='172.16.0.2')
    p.add_argument('--calib_yaml', required=True)
    p.add_argument('--max_force_n', type=float, default=6.0)
    p.add_argument('--max_torque_nm', type=float, default=1.0)
    p.add_argument('--max_steps', type=int, default=400)
    p.add_argument('--control_hz', type=float, default=10.0, help='model inference Hz; with n_action_steps=8 effective robot control is ~80 Hz')
    p.add_argument('--logdir', required=True)
    args = p.parse_args()
    run_session(args)
if __name__ == '__main__':
    main()
