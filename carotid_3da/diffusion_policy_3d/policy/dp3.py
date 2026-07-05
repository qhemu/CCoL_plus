from typing import Dict
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from termcolor import cprint
import copy
import time
import pytorch3d.ops as torch3d_ops
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer
from diffusion_policy_3d.policy.base_policy import BasePolicy
from diffusion_policy_3d.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy_3d.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy_3d.common.pytorch_util import dict_apply
from diffusion_policy_3d.common.model_util import print_params
from diffusion_policy_3d.model.vision.pointnet_extractor import DP3Encoder
from torchdiffeq import odeint

class ForceConditionedODE(nn.Module):

    def __init__(self, feat_dim, force_dim=0):
        super().__init__()
        self.force_dim = force_dim
        self.net = nn.Sequential(nn.Linear(feat_dim + force_dim, feat_dim * 2), nn.Tanh(), nn.Linear(feat_dim * 2, feat_dim))
        self.force_cond = None

    def forward(self, t, x):
        if self.force_dim > 0:
            return self.net(torch.cat([x, self.force_cond], dim=-1))
        return self.net(x)

class DP3(BasePolicy):

    def __init__(self, shape_meta: dict, noise_scheduler: DDPMScheduler, horizon, n_action_steps, n_obs_steps, num_inference_steps=None, obs_as_global_cond=True, diffusion_step_embed_dim=256, down_dims=(256, 512, 1024), kernel_size=5, n_groups=8, condition_type='film', use_down_condition=True, use_mid_condition=True, use_up_condition=True, encoder_output_dim=256, crop_shape=None, use_pc_color=False, pointnet_type='pointnet', pointcloud_encoder_cfg=None, use_us_img=False, use_wrench=False, us_encoder_dim=64, us_backbone='resnet18', wrench_mlp_size=(64, 64), wrench_encoder_type='mlp', wrench_conv1d_channels=32, freeze_us_backbone=True, use_cross_attn=False, cross_attn_nhead=4, cross_attn_ffn_dim=256, cross_attn_direction='bidir', use_us_in_fusion=True, use_language=False, language_instruction='', language_encoder_dim=64, roberta_path='roberta-base', use_ode=False, ode_solver='midpoint', ode_step_size=0.25, ode_force_loss_weight=0.1, ode_force_cond=False, use_discontinuity_penalty=False, discontinuity_loss_weight=0.01, use_force_cfg=False, cfg_drop_prob=0.1, cfg_scale=1.5, use_us_guidance=False, us_guidance_head_path=None, us_guidance_strength=0.0, us_guidance_lateral_axis=1, us_guidance_lateral_scale=0.05, **kwargs):
        super().__init__()
        self.condition_type = condition_type
        self.use_us_img = use_us_img
        self.use_wrench = use_wrench
        self.use_force_cfg = use_force_cfg
        self.cfg_drop_prob = cfg_drop_prob
        self.cfg_scale = cfg_scale
        action_shape = shape_meta['action']['shape']
        self.action_shape = action_shape
        if len(action_shape) == 1:
            action_dim = action_shape[0]
        elif len(action_shape) == 2:
            action_dim = action_shape[0] * action_shape[1]
        else:
            raise NotImplementedError(f'Unsupported action shape {action_shape}')
        obs_shape_meta = shape_meta['obs']
        obs_dict = dict_apply(obs_shape_meta, lambda x: x['shape'])
        obs_encoder = DP3Encoder(observation_space=obs_dict, img_crop_shape=crop_shape, out_channel=encoder_output_dim, pointcloud_encoder_cfg=pointcloud_encoder_cfg, use_pc_color=use_pc_color, pointnet_type=pointnet_type, use_us_img=use_us_img, use_wrench=use_wrench, us_encoder_dim=us_encoder_dim, us_backbone=us_backbone, wrench_mlp_size=wrench_mlp_size, wrench_encoder_type=wrench_encoder_type, wrench_conv1d_channels=wrench_conv1d_channels, freeze_us_backbone=freeze_us_backbone, use_cross_attn=use_cross_attn, cross_attn_nhead=cross_attn_nhead, cross_attn_ffn_dim=cross_attn_ffn_dim, cross_attn_direction=cross_attn_direction, use_us_in_fusion=use_us_in_fusion, use_language=use_language, language_instruction=language_instruction, language_encoder_dim=language_encoder_dim, roberta_path=roberta_path)
        self.use_language = use_language
        self.language_instruction = language_instruction
        self.use_us_guidance = use_us_guidance
        self.us_guidance_strength = us_guidance_strength
        self.us_guidance_lateral_axis = us_guidance_lateral_axis
        self.us_guidance_lateral_scale = us_guidance_lateral_scale
        object.__setattr__(self, '_us_head', None)
        if use_us_guidance:
            if not us_guidance_head_path:
                raise ValueError('use_us_guidance=True requires us_guidance_head_path')
            from diffusion_policy_3d.model.vision.us_guidance_head import UsCenterlineHead
            head = UsCenterlineHead.load_pretrained(us_guidance_head_path, device='cpu')
            head.eval()
            object.__setattr__(self, '_us_head', head)
            cprint(f'[DP3] P3 US guidance enabled: head={us_guidance_head_path}, strength={us_guidance_strength}, lateral_axis={us_guidance_lateral_axis}, lateral_scale={us_guidance_lateral_scale}', 'magenta')
        self.use_ode = use_ode
        self.ode_force_cond = ode_force_cond
        self.use_discontinuity_penalty = use_discontinuity_penalty
        self.discontinuity_loss_weight = discontinuity_loss_weight
        obs_feature_dim = obs_encoder.output_shape()
        if use_ode:
            ode_force_dim = 6 if use_wrench and ode_force_cond else 0
            self.ode_func = ForceConditionedODE(obs_feature_dim, ode_force_dim)
            self.ode_solver = ode_solver
            self.ode_step_size = ode_step_size
            self.ode_force_loss_weight = ode_force_loss_weight
            if use_wrench:
                self.force_head = nn.Linear(obs_feature_dim, 6)
            cprint(f'[DP3] NeuralODE enabled: solver={ode_solver}, step_size={ode_step_size}, force_cond={ode_force_cond}, force_dim={ode_force_dim}, force_loss_w={ode_force_loss_weight}', 'green')
        if use_force_cfg:
            assert use_wrench, 'use_force_cfg requires use_wrench=True'
            cprint(f'[DP3] Force CFG enabled: drop_prob={cfg_drop_prob}, scale={cfg_scale}', 'green')
        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            if 'cross_attention' in self.condition_type:
                global_cond_dim = obs_feature_dim
            else:
                global_cond_dim = obs_feature_dim * n_obs_steps
        self.use_pc_color = use_pc_color
        self.pointnet_type = pointnet_type
        cprint(f'[DiffusionUnetHybridPointcloudPolicy] use_pc_color: {self.use_pc_color}', 'yellow')
        cprint(f'[DiffusionUnetHybridPointcloudPolicy] pointnet_type: {self.pointnet_type}', 'yellow')
        model = ConditionalUnet1D(input_dim=input_dim, local_cond_dim=None, global_cond_dim=global_cond_dim, diffusion_step_embed_dim=diffusion_step_embed_dim, down_dims=down_dims, kernel_size=kernel_size, n_groups=n_groups, condition_type=condition_type, use_down_condition=use_down_condition, use_mid_condition=use_mid_condition, use_up_condition=use_up_condition)
        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.noise_scheduler_pc = copy.deepcopy(noise_scheduler)
        self.mask_generator = LowdimMaskGenerator(action_dim=action_dim, obs_dim=0 if obs_as_global_cond else obs_feature_dim, max_n_obs_steps=n_obs_steps, fix_obs_steps=True, action_visible=False)
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.kwargs = kwargs
        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps
        print_params(self)

    def _ensure_language_encoded(self):
        if self.use_language and self.obs_encoder.lang_encoder._cached_cls is None:
            self.obs_encoder.lang_encoder.encode_text(self.language_instruction, device=self.device)
            cprint(f"[DP3] Language encoded: '{self.language_instruction}'", 'green')

    def _apply_ode(self, nobs_features, wrench=None):
        if self.ode_force_cond and self.use_wrench and (wrench is not None):
            self.ode_func.force_cond = wrench
        t_span = torch.tensor([0.0, 1.0], device=nobs_features.device)
        smoothed = odeint(self.ode_func, nobs_features, t_span, method=self.ode_solver, options={'step_size': self.ode_step_size})[-1]
        force_pred = None
        if self.use_wrench and hasattr(self, 'force_head'):
            force_pred = self.force_head(smoothed)
        return (smoothed, force_pred)

    def conditional_sample(self, condition_data, condition_mask, condition_data_pc=None, condition_mask_pc=None, local_cond=None, global_cond=None, global_cond_uncond=None, generator=None, **kwargs):
        model = self.model
        scheduler = self.noise_scheduler
        use_cfg = global_cond_uncond is not None and self.cfg_scale != 1.0
        trajectory = torch.randn(size=condition_data.shape, dtype=condition_data.dtype, device=condition_data.device)
        scheduler.set_timesteps(self.num_inference_steps)
        for t in scheduler.timesteps:
            trajectory[condition_mask] = condition_data[condition_mask]
            if use_cfg:
                cond_output = model(sample=trajectory, timestep=t, local_cond=local_cond, global_cond=global_cond)
                uncond_output = model(sample=trajectory, timestep=t, local_cond=local_cond, global_cond=global_cond_uncond)
                model_output = uncond_output + self.cfg_scale * (cond_output - uncond_output)
            else:
                model_output = model(sample=trajectory, timestep=t, local_cond=local_cond, global_cond=global_cond)
            trajectory = scheduler.step(model_output, t, trajectory).prev_sample
        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        self._ensure_language_encoded()
        us_img_cache = obs_dict.get('us_img', None)
        obs_to_norm = {k: v for k, v in obs_dict.items() if k != 'us_img'}
        nobs = self.normalizer.normalize(obs_to_norm)
        if us_img_cache is not None:
            nobs['us_img'] = us_img_cache
        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]
        this_n_point_cloud = nobs['point_cloud']
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        T = self.horizon
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps
        device = self.device
        dtype = self.dtype
        local_cond = None
        global_cond = None
        global_cond_uncond = None
        if self.obs_as_global_cond:
            this_nobs = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            if self.use_ode:
                wrench = this_nobs.get('wrench', None)
                nobs_features, _ = self._apply_ode(nobs_features, wrench)
            if 'cross_attention' in self.condition_type:
                global_cond = nobs_features.reshape(B, self.n_obs_steps, -1)
            else:
                global_cond = nobs_features.reshape(B, -1)
            if self.use_force_cfg and self.use_wrench:
                this_nobs_uncond = {k: torch.zeros_like(v) if k == 'wrench' else v for k, v in this_nobs.items()}
                nobs_feat_uncond = self.obs_encoder(this_nobs_uncond)
                if self.use_ode:
                    nobs_feat_uncond, _ = self._apply_ode(nobs_feat_uncond, torch.zeros_like(this_nobs['wrench']))
                if 'cross_attention' in self.condition_type:
                    global_cond_uncond = nobs_feat_uncond.reshape(B, self.n_obs_steps, -1)
                else:
                    global_cond_uncond = nobs_feat_uncond.reshape(B, -1)
            cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            this_nobs = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            if self.use_ode:
                wrench = this_nobs.get('wrench', None)
                nobs_features, _ = self._apply_ode(nobs_features, wrench)
            nobs_features = nobs_features.reshape(B, To, -1)
            cond_data = torch.zeros(size=(B, T, Da + Do), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:, :To, Da:] = nobs_features
            cond_mask[:, :To, Da:] = True
        nsample = self.conditional_sample(cond_data, cond_mask, local_cond=local_cond, global_cond=global_cond, global_cond_uncond=global_cond_uncond, **self.kwargs)
        naction_pred = nsample[..., :Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)
        if self.use_us_guidance and self._us_head is not None and (self.us_guidance_strength > 0):
            us_img_for_head = obs_dict.get('us_img', None)
            if us_img_for_head is not None:
                us_last = us_img_for_head[:, -1].to(device)
                head = self._us_head.to(device)
                with torch.no_grad():
                    centerline_norm = head(us_last)
                offset_m = -self.us_guidance_strength * centerline_norm * self.us_guidance_lateral_scale
                ax = self.us_guidance_lateral_axis
                action_pred[..., ax] = action_pred[..., ax] + offset_m[:, None]
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]
        result = {'action': action, 'action_pred': action_pred}
        return result

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        self._ensure_language_encoded()
        obs_for_norm = batch['obs']
        us_img_cache = obs_for_norm.get('us_img', None)
        obs_to_norm = {k: v for k, v in obs_for_norm.items() if k != 'us_img'}
        nobs = self.normalizer.normalize(obs_to_norm)
        if us_img_cache is not None:
            nobs['us_img'] = us_img_cache
        nactions = self.normalizer['action'].normalize(batch['action'])
        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]
        wrench_for_force_loss = None
        if self.use_force_cfg and self.use_wrench and ('wrench' in nobs) and self.training:
            wrench_for_force_loss = nobs['wrench'][:, :self.n_obs_steps, ...].clone()
            drop_mask = torch.rand(batch_size, device=nactions.device) < self.cfg_drop_prob
            nobs['wrench'] = nobs['wrench'] * (~drop_mask).float().view(-1, 1, 1)
        local_cond = None
        global_cond = None
        trajectory = nactions
        cond_data = trajectory
        force_loss = None
        if self.obs_as_global_cond:
            this_nobs = dict_apply(nobs, lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            if self.use_ode:
                wrench = this_nobs.get('wrench', None)
                nobs_features, force_pred = self._apply_ode(nobs_features, wrench)
                if force_pred is not None and wrench is not None:
                    force_target = wrench_for_force_loss.reshape(-1, wrench.shape[-1]) if wrench_for_force_loss is not None else wrench
                    force_loss = F.mse_loss(force_pred, force_target)
            if 'cross_attention' in self.condition_type:
                global_cond = nobs_features.reshape(batch_size, self.n_obs_steps, -1)
            else:
                global_cond = nobs_features.reshape(batch_size, -1)
            this_n_point_cloud = this_nobs['point_cloud'].reshape(batch_size, -1, *this_nobs['point_cloud'].shape[1:])
            this_n_point_cloud = this_n_point_cloud[..., :3]
        else:
            this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            if self.use_ode:
                wrench = this_nobs.get('wrench', None)
                nobs_features, force_pred = self._apply_ode(nobs_features, wrench)
                if force_pred is not None and wrench is not None:
                    force_target = wrench_for_force_loss.reshape(-1, wrench.shape[-1]) if wrench_for_force_loss is not None else wrench
                    force_loss = F.mse_loss(force_pred, force_target)
            nobs_features = nobs_features.reshape(batch_size, horizon, -1)
            cond_data = torch.cat([nactions, nobs_features], dim=-1)
            trajectory = cond_data.detach()
        condition_mask = self.mask_generator(trajectory.shape)
        noise = torch.randn(trajectory.shape, device=trajectory.device)
        bsz = trajectory.shape[0]
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=trajectory.device).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)
        loss_mask = ~condition_mask
        noisy_trajectory[condition_mask] = cond_data[condition_mask]
        pred = self.model(sample=noisy_trajectory, timestep=timesteps, local_cond=local_cond, global_cond=global_cond)
        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        elif pred_type == 'v_prediction':
            self.noise_scheduler.alpha_t = self.noise_scheduler.alpha_t.to(self.device)
            self.noise_scheduler.sigma_t = self.noise_scheduler.sigma_t.to(self.device)
            alpha_t, sigma_t = (self.noise_scheduler.alpha_t[timesteps], self.noise_scheduler.sigma_t[timesteps])
            alpha_t = alpha_t.unsqueeze(-1).unsqueeze(-1)
            sigma_t = sigma_t.unsqueeze(-1).unsqueeze(-1)
            v_t = alpha_t * noise - sigma_t * trajectory
            target = v_t
        else:
            raise ValueError(f'Unsupported prediction type {pred_type}')
        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        loss = loss.mean()
        loss_dict = {'bc_loss': loss.item()}
        if self.use_ode and force_loss is not None:
            loss = loss + self.ode_force_loss_weight * force_loss
            loss_dict['force_loss'] = force_loss.item()
        if self.use_ode and self.use_discontinuity_penalty:
            try:
                z_seq = nobs_features.reshape(batch_size, self.n_obs_steps, -1)
                if z_seq.shape[1] >= 2:
                    diff = z_seq[:, 1:] - z_seq[:, :-1]
                    disc_loss = (diff ** 2).sum(dim=-1).mean()
                    loss = loss + self.discontinuity_loss_weight * disc_loss
                    loss_dict['disc_loss'] = float(disc_loss.item())
            except Exception:
                pass
        return (loss, loss_dict)
