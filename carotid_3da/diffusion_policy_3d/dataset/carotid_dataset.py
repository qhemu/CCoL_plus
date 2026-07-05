from typing import Dict
import torch
import torch.nn.functional as F
import numpy as np
import copy
from diffusion_policy_3d.common.pytorch_util import dict_apply
from diffusion_policy_3d.common.replay_buffer import ReplayBuffer
from diffusion_policy_3d.common.sampler import SequenceSampler, get_val_mask, downsample_mask
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from diffusion_policy_3d.dataset.base_dataset import BaseDataset

class CarotidDataset(BaseDataset):

    def __init__(self, zarr_path, horizon=1, pad_before=0, pad_after=0, seed=42, val_ratio=0.0, max_train_episodes=None, task_name=None, use_us_img=False, use_wrench=False, us_augment_crop_ratio=0.0, aug_pc_subsample_prob=0.0, aug_pc_subsample_n_min=256, aug_pc_subsample_n_max=768, aug_us_dropout_prob=0.0, aug_us_dropout_rate=0.5, aug_us_gauss_prob=0.0, aug_us_gauss_sigma=0.05, aug_proprio_jitter_prob=0.0, aug_proprio_jitter_std_m=0.002):
        super().__init__()
        self.task_name = task_name
        self.use_us_img = use_us_img
        self.use_wrench = use_wrench
        self.us_augment_crop_ratio = us_augment_crop_ratio
        self.aug_pc_subsample_prob = aug_pc_subsample_prob
        self.aug_pc_subsample_n_min = aug_pc_subsample_n_min
        self.aug_pc_subsample_n_max = aug_pc_subsample_n_max
        self.aug_us_dropout_prob = aug_us_dropout_prob
        self.aug_us_dropout_rate = aug_us_dropout_rate
        self.aug_us_gauss_prob = aug_us_gauss_prob
        self.aug_us_gauss_sigma = aug_us_gauss_sigma
        self.aug_proprio_jitter_prob = aug_proprio_jitter_prob
        self.aug_proprio_jitter_std_m = aug_proprio_jitter_std_m
        self.is_training = True
        keys = ['state', 'action', 'point_cloud', 'img']
        if use_us_img:
            keys.append('us_img')
        if use_wrench:
            keys.append('wrench')
        self.replay_buffer = ReplayBuffer.copy_from_path(zarr_path, keys=keys)
        val_mask = get_val_mask(n_episodes=self.replay_buffer.n_episodes, val_ratio=val_ratio, seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(mask=train_mask, max_n=max_train_episodes, seed=seed)
        self.sampler = SequenceSampler(replay_buffer=self.replay_buffer, sequence_length=horizon, pad_before=pad_before, pad_after=pad_after, episode_mask=train_mask)
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(replay_buffer=self.replay_buffer, sequence_length=self.horizon, pad_before=self.pad_before, pad_after=self.pad_after, episode_mask=~self.train_mask)
        val_set.train_mask = ~self.train_mask
        val_set.is_training = False
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        data = {'action': self.replay_buffer['action'][..., :7], 'agent_pos': self.replay_buffer['state'][..., :], 'point_cloud': self.replay_buffer['point_cloud']}
        if self.use_wrench:
            data['wrench'] = self.replay_buffer['wrench']
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        agent_pos = sample['state'][:,].astype(np.float32)
        point_cloud = sample['point_cloud'][:,].astype(np.float32)
        data = {'obs': {'point_cloud': point_cloud, 'agent_pos': agent_pos}, 'action': sample['action'][:, :7].astype(np.float32)}
        if self.use_us_img:
            us_img = sample['us_img'].astype(np.float32) / 255.0
            us_img = np.transpose(us_img, (0, 3, 1, 2))
            data['obs']['us_img'] = us_img
        if self.use_wrench:
            data['obs']['wrench'] = sample['wrench'][:,].astype(np.float32)
        return data

    def _augment_us_img(self, us_img: torch.Tensor) -> torch.Tensor:
        T_len, C, H, W = us_img.shape
        crop_h = int(H * self.us_augment_crop_ratio)
        crop_w = int(W * self.us_augment_crop_ratio)
        top = torch.randint(0, H - crop_h + 1, (1,)).item()
        left = torch.randint(0, W - crop_w + 1, (1,)).item()
        cropped = us_img[:, :, top:top + crop_h, left:left + crop_w]
        resized = F.interpolate(cropped, size=(H, W), mode='bilinear', align_corners=False)
        return resized

    def _apply_perturbation_aug(self, torch_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        obs = torch_data['obs']
        if self.aug_pc_subsample_prob > 0 and torch.rand(()).item() < self.aug_pc_subsample_prob:
            pc = obs['point_cloud']
            N_full = pc.shape[1]
            if self.aug_pc_subsample_n_max < N_full:
                lo = max(1, int(self.aug_pc_subsample_n_min))
                hi = min(N_full - 1, int(self.aug_pc_subsample_n_max))
                if hi > lo:
                    N_keep = int(torch.randint(lo, hi + 1, (1,)).item())
                else:
                    N_keep = lo
                idx = torch.randperm(N_full)[:N_keep]
                idx_full = idx[torch.arange(N_full) % N_keep]
                obs['point_cloud'] = pc[:, idx_full, :]
        if self.use_us_img and 'us_img' in obs and (self.aug_us_dropout_prob > 0) and (torch.rand(()).item() < self.aug_us_dropout_prob):
            us = obs['us_img'].clone()
            drop_mask = torch.rand(us.shape[0]) < self.aug_us_dropout_rate
            if drop_mask.any():
                us[drop_mask] = 0.0
            obs['us_img'] = us
        if self.use_us_img and 'us_img' in obs and (self.aug_us_gauss_prob > 0) and (torch.rand(()).item() < self.aug_us_gauss_prob):
            us = obs['us_img']
            noise = torch.randn_like(us) * float(self.aug_us_gauss_sigma)
            obs['us_img'] = (us + noise).clamp(0.0, 1.0)
        if self.aug_proprio_jitter_prob > 0 and torch.rand(()).item() < self.aug_proprio_jitter_prob:
            ap = obs['agent_pos'].clone()
            jitter = torch.randn(ap.shape[0], 3) * float(self.aug_proprio_jitter_std_m)
            ap[:, :3] = ap[:, :3] + jitter
            obs['agent_pos'] = ap
        return torch_data

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        if self.is_training and self.use_us_img and (self.us_augment_crop_ratio > 0):
            torch_data['obs']['us_img'] = self._augment_us_img(torch_data['obs']['us_img'])
        if self.is_training:
            torch_data = self._apply_perturbation_aug(torch_data)
        return torch_data
