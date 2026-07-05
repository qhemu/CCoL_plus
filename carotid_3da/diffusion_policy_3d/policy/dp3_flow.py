from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
from termcolor import cprint
from diffusion_policy_3d.model.common.normalizer import LinearNormalizer
from diffusion_policy_3d.policy.base_policy import BasePolicy
from diffusion_policy_3d.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy_3d.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy_3d.common.pytorch_util import dict_apply
from diffusion_policy_3d.common.model_util import print_params
from diffusion_policy_3d.model.vision.pointnet_extractor import DP3Encoder

class DP3Flow(BasePolicy):

    def __init__(self, shape_meta: dict, horizon, n_action_steps, n_obs_steps, num_inference_steps=None, obs_as_global_cond=True, diffusion_step_embed_dim=256, down_dims=(256, 512, 1024), kernel_size=5, n_groups=8, condition_type='film', use_down_condition=True, use_mid_condition=True, use_up_condition=True, encoder_output_dim=256, crop_shape=None, use_pc_color=False, pointnet_type='pointnet', pointcloud_encoder_cfg=None, use_us_img=False, use_wrench=False, us_encoder_dim=64, us_backbone='resnet18', wrench_mlp_size=(64, 64), wrench_encoder_type='mlp', wrench_conv1d_channels=32, freeze_us_backbone=True, use_cross_attn=False, cross_attn_nhead=4, cross_attn_ffn_dim=256, cross_attn_direction='bidir', use_us_in_fusion=True, use_language=False, language_instruction='', language_encoder_dim=64, roberta_path='roberta-base', cfm_eps=0.01, cfm_num_segments=2, cfm_boundary=1, cfm_delta=0.01, cfm_alpha=1e-05, cfm_num_inference_step=1, **kwargs):
        super().__init__()
        self.condition_type = condition_type
        self.use_us_img = use_us_img
        self.use_wrench = use_wrench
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
        obs_feature_dim = obs_encoder.output_shape()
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
        model = ConditionalUnet1D(input_dim=input_dim, local_cond_dim=None, global_cond_dim=global_cond_dim, diffusion_step_embed_dim=diffusion_step_embed_dim, down_dims=down_dims, kernel_size=kernel_size, n_groups=n_groups, condition_type=condition_type, use_down_condition=use_down_condition, use_mid_condition=use_mid_condition, use_up_condition=use_up_condition)
        self.obs_encoder = obs_encoder
        self.model = model
        self.mask_generator = LowdimMaskGenerator(action_dim=action_dim, obs_dim=0 if obs_as_global_cond else obs_feature_dim, max_n_obs_steps=n_obs_steps, fix_obs_steps=True, action_visible=False)
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.kwargs = kwargs
        self.eps = cfm_eps
        self.num_segments = cfm_num_segments
        self.boundary = cfm_boundary
        self.delta = cfm_delta
        self.alpha = cfm_alpha
        self.num_inference_step = cfm_num_inference_step
        cprint(f'[DP3Flow] consistency-FM head: eps={cfm_eps}, num_segments={cfm_num_segments}, boundary={cfm_boundary}, delta={cfm_delta}, alpha={cfm_alpha}, num_inference_step={cfm_num_inference_step}', 'cyan')
        cprint(f'[DP3Flow] encoder: use_us_img={use_us_img}, use_cross_attn={use_cross_attn}, use_us_in_fusion={use_us_in_fusion}, use_language={use_language}', 'cyan')
        print_params(self)

    def _ensure_language_encoded(self):
        if self.use_language and self.obs_encoder.lang_encoder._cached_cls is None:
            self.obs_encoder.lang_encoder.encode_text(self.language_instruction, device=self.device)
            cprint(f"[DP3Flow] Language encoded: '{self.language_instruction}'", 'green')

    def _normalize_obs(self, obs):
        us_img_cache = obs.get('us_img', None)
        obs_to_norm = {k: v for k, v in obs.items() if k != 'us_img'}
        nobs = self.normalizer.normalize(obs_to_norm)
        if us_img_cache is not None:
            nobs['us_img'] = us_img_cache
        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]
        return nobs

    def _build_global_cond(self, nobs):
        this_nobs = dict_apply(nobs, lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        batch_size = next(iter(nobs.values())).shape[0]
        if 'cross_attention' in self.condition_type:
            global_cond = nobs_features.reshape(batch_size, self.n_obs_steps, -1)
        else:
            global_cond = nobs_features.reshape(batch_size, -1)
        return global_cond

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    @torch.no_grad()
    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        self._ensure_language_encoded()
        nobs = self._normalize_obs(obs_dict)
        value = next(iter(nobs.values()))
        B = value.shape[0]
        T = self.horizon
        Da = self.action_dim
        device = self.device
        dtype = self.dtype
        assert self.obs_as_global_cond, 'DP3Flow supports obs_as_global_cond=True only'
        local_cond = None
        global_cond = self._build_global_cond(nobs)
        cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        z = torch.randn(size=cond_data.shape, dtype=dtype, device=device)
        N = max(int(self.num_inference_step), 1)
        dt = 1.0 / N
        eps = self.eps
        for i in range(N):
            num_t = i / N * (1 - eps) + eps
            t = torch.ones(B, device=device) * num_t
            v = self.model(sample=z, timestep=t * 99, local_cond=local_cond, global_cond=global_cond)
            z = z + v * dt
        z[cond_mask] = cond_data[cond_mask]
        naction_pred = z[..., :Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)
        start = self.n_obs_steps - 1
        end = start + self.n_action_steps
        action = action_pred[:, start:end]
        return {'action': action, 'action_pred': action_pred}

    def compute_loss(self, batch):
        self._ensure_language_encoded()
        nobs = self._normalize_obs(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        target = nactions
        trajectory = nactions
        cond_data = trajectory
        assert self.obs_as_global_cond, 'DP3Flow supports obs_as_global_cond=True only'
        local_cond = None
        global_cond = self._build_global_cond(nobs)
        eps = self.eps
        num_segments = self.num_segments
        boundary = self.boundary
        delta = self.delta
        alpha = self.alpha
        reduce_op = torch.mean
        condition_mask = self.mask_generator(trajectory.shape)
        a0 = torch.randn(trajectory.shape, device=trajectory.device)
        t = torch.rand(target.shape[0], device=target.device) * (1 - eps) + eps
        r = torch.clamp(t + delta, max=1.0)
        t_expand = t.view(-1, 1, 1).repeat(1, target.shape[1], target.shape[2])
        r_expand = r.view(-1, 1, 1).repeat(1, target.shape[1], target.shape[2])
        xt = t_expand * target + (1.0 - t_expand) * a0
        xr = r_expand * target + (1.0 - r_expand) * a0
        xt[condition_mask] = cond_data[condition_mask]
        xr[condition_mask] = cond_data[condition_mask]
        segments = torch.linspace(0, 1, num_segments + 1, device=target.device)
        seg_indices = torch.searchsorted(segments, t, side='left').clamp(min=1)
        segment_ends = segments[seg_indices]
        segment_ends_expand = segment_ends.view(-1, 1, 1).repeat(1, target.shape[1], target.shape[2])
        x_at_segment_ends = segment_ends_expand * target + (1.0 - segment_ends_expand) * a0

        def f_euler(t_expand, segment_ends_expand, xt, vt):
            return xt + (segment_ends_expand - t_expand) * vt

        def threshold_based_f_euler(t_expand, segment_ends_expand, xt, vt, threshold, x_at_segment_ends):
            if isinstance(threshold, int) and threshold == 0:
                return x_at_segment_ends
            less_than_threshold = t_expand < threshold
            return less_than_threshold * f_euler(t_expand, segment_ends_expand, xt, vt) + ~less_than_threshold * x_at_segment_ends
        vt = self.model(sample=xt, timestep=t * 99, local_cond=local_cond, global_cond=global_cond)
        vr = self.model(sample=xr, timestep=r * 99, local_cond=local_cond, global_cond=global_cond)
        vt[condition_mask] = cond_data[condition_mask]
        vr[condition_mask] = cond_data[condition_mask]
        vr = torch.nan_to_num(vr)
        ft = f_euler(t_expand, segment_ends_expand, xt, vt)
        fr = threshold_based_f_euler(r_expand, segment_ends_expand, xr, vr, boundary, x_at_segment_ends)
        losses_f = torch.square(ft - fr)
        losses_f = reduce_op(losses_f.reshape(losses_f.shape[0], -1), dim=-1)

        def masked_losses_v(vt, vr, threshold, segment_ends, t):
            if isinstance(threshold, int) and threshold == 0:
                return 0
            less_than_threshold = t_expand < threshold
            far_from_segment_ends = segment_ends - t > 1.01 * delta
            far_from_segment_ends = far_from_segment_ends.view(-1, 1, 1).repeat(1, trajectory.shape[1], trajectory.shape[2])
            losses_v = torch.square(vt - vr)
            losses_v = less_than_threshold * far_from_segment_ends * losses_v
            losses_v = reduce_op(losses_v.reshape(losses_v.shape[0], -1), dim=-1)
            return losses_v
        losses_v = masked_losses_v(vt, vr, boundary, segment_ends, t)
        loss = torch.mean(losses_f + alpha * losses_v)
        loss_dict = {'bc_loss': loss.item()}
        return (loss, loss_dict)
