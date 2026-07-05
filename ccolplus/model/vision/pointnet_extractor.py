import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import copy
from typing import Optional, Dict, Tuple, Union, List, Type
from termcolor import cprint

def create_mlp(input_dim: int, output_dim: int, net_arch: List[int], activation_fn: Type[nn.Module]=nn.ReLU, squash_output: bool=False) -> List[nn.Module]:
    if len(net_arch) > 0:
        modules = [nn.Linear(input_dim, net_arch[0]), activation_fn()]
    else:
        modules = []
    for idx in range(len(net_arch) - 1):
        modules.append(nn.Linear(net_arch[idx], net_arch[idx + 1]))
        modules.append(activation_fn())
    if output_dim > 0:
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
        modules.append(nn.Linear(last_layer_dim, output_dim))
    if squash_output:
        modules.append(nn.Tanh())
    return modules

class PointNetEncoderXYZRGB(nn.Module):

    def __init__(self, in_channels: int, out_channels: int=1024, use_layernorm: bool=False, final_norm: str='none', use_projection: bool=True, **kwargs):
        super().__init__()
        block_channel = [64, 128, 256, 512]
        cprint('pointnet use_layernorm: {}'.format(use_layernorm), 'cyan')
        cprint('pointnet use_final_norm: {}'.format(final_norm), 'cyan')
        self.mlp = nn.Sequential(nn.Linear(in_channels, block_channel[0]), nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(), nn.ReLU(), nn.Linear(block_channel[0], block_channel[1]), nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(), nn.ReLU(), nn.Linear(block_channel[1], block_channel[2]), nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(), nn.ReLU(), nn.Linear(block_channel[2], block_channel[3]))
        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(nn.Linear(block_channel[-1], out_channels), nn.LayerNorm(out_channels))
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f'final_norm: {final_norm}')

    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x

class PointNetEncoderXYZ(nn.Module):

    def __init__(self, in_channels: int=3, out_channels: int=1024, use_layernorm: bool=False, final_norm: str='none', use_projection: bool=True, **kwargs):
        super().__init__()
        block_channel = [64, 128, 256]
        cprint('[PointNetEncoderXYZ] use_layernorm: {}'.format(use_layernorm), 'cyan')
        cprint('[PointNetEncoderXYZ] use_final_norm: {}'.format(final_norm), 'cyan')
        assert in_channels == 3, cprint(f'PointNetEncoderXYZ only supports 3 channels, but got {in_channels}', 'red')
        self.mlp = nn.Sequential(nn.Linear(in_channels, block_channel[0]), nn.LayerNorm(block_channel[0]) if use_layernorm else nn.Identity(), nn.ReLU(), nn.Linear(block_channel[0], block_channel[1]), nn.LayerNorm(block_channel[1]) if use_layernorm else nn.Identity(), nn.ReLU(), nn.Linear(block_channel[1], block_channel[2]), nn.LayerNorm(block_channel[2]) if use_layernorm else nn.Identity(), nn.ReLU())
        if final_norm == 'layernorm':
            self.final_projection = nn.Sequential(nn.Linear(block_channel[-1], out_channels), nn.LayerNorm(out_channels))
        elif final_norm == 'none':
            self.final_projection = nn.Linear(block_channel[-1], out_channels)
        else:
            raise NotImplementedError(f'final_norm: {final_norm}')
        self.use_projection = use_projection
        if not use_projection:
            self.final_projection = nn.Identity()
            cprint('[PointNetEncoderXYZ] not use projection', 'yellow')
        VIS_WITH_GRAD_CAM = False
        if VIS_WITH_GRAD_CAM:
            self.gradient = None
            self.feature = None
            self.input_pointcloud = None
            self.mlp[0].register_forward_hook(self.save_input)
            self.mlp[6].register_forward_hook(self.save_feature)
            self.mlp[6].register_backward_hook(self.save_gradient)

    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x

    def save_gradient(self, module, grad_input, grad_output):
        self.gradient = grad_output[0]

    def save_feature(self, module, input, output):
        if isinstance(output, tuple):
            self.feature = output[0].detach()
        else:
            self.feature = output.detach()

    def save_input(self, module, input, output):
        self.input_pointcloud = input[0].detach()

def _build_vim_backbone(vim_variant='vim_tiny', vim_checkpoint=None):
    import sys, os
    vim_dir = os.path.join(os.path.dirname(__file__), '..', 'Vim', 'vim')
    if vim_dir not in sys.path:
        sys.path.insert(0, os.path.abspath(vim_dir))
    from models_mamba import VisionMamba
    VIM_CONFIGS = {'vim_tiny': dict(embed_dim=192, depth=24), 'vim_small': dict(embed_dim=384, depth=24), 'vim_base': dict(embed_dim=768, depth=24)}
    assert vim_variant in VIM_CONFIGS, f'Unknown vim_variant: {vim_variant}, choose from {list(VIM_CONFIGS.keys())}'
    cfg = VIM_CONFIGS[vim_variant]
    model = VisionMamba(patch_size=16, embed_dim=cfg['embed_dim'], depth=cfg['depth'], rms_norm=True, residual_in_fp32=True, fused_add_norm=True, final_pool_type='mean', if_abs_pos_embed=True, if_rope=False, if_rope_residual=False, bimamba_type='v2', if_cls_token=True, if_divide_out=True, use_middle_cls_token=True, num_classes=1000)
    if vim_checkpoint is None:
        ckpt_dir = os.path.join(os.path.dirname(__file__), '..', 'Vim', 'checkpoint')
        CKPT_MAP = {'vim_tiny': 'vim-tiny_7m/vim_t_midclstok_76p1acc.pth', 'vim_small': 'vim_small_26m/vim_s_midclstok_80p5acc.pth', 'vim_base': 'vim_base_98m/vim_b_midclstok_81p9acc.pth'}
        vim_checkpoint = os.path.join(ckpt_dir, CKPT_MAP[vim_variant])
    if os.path.exists(vim_checkpoint):
        ckpt = torch.load(vim_checkpoint, map_location='cpu', weights_only=False)
        state = ckpt['model'] if 'model' in ckpt else ckpt
        msg = model.load_state_dict(state, strict=False)
        cprint(f'[ViM] loaded {vim_checkpoint}', 'green')
        if msg.missing_keys:
            cprint(f'[ViM] missing keys: {msg.missing_keys[:5]}', 'yellow')
        if msg.unexpected_keys:
            cprint(f'[ViM] unexpected keys: {msg.unexpected_keys[:5]}', 'yellow')
    else:
        cprint(f'[ViM] checkpoint not found: {vim_checkpoint}, using random init', 'red')
    model.head = nn.Identity()
    return (model, cfg['embed_dim'])

class UltrasoundEncoder(nn.Module):

    def __init__(self, out_dim=64, freeze_backbone=True, backbone='resnet18', vim_checkpoint=None):
        super().__init__()
        self.backbone_name = backbone
        if backbone == 'resnet18':
            resnet = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
            self.backbone = nn.Sequential(*list(resnet.children())[:-2])
            self.pool = nn.AdaptiveAvgPool2d(1)
            feat_dim = 512
        elif backbone.startswith('vim'):
            self.backbone, feat_dim = _build_vim_backbone(backbone, vim_checkpoint)
            self.pool = None
        elif backbone in ('vit_s', 'vit_s_16'):
            try:
                from torchvision.models import vit_b_16, ViT_B_16_Weights
            except Exception as e:
                raise ImportError(f'torchvision ViT requires recent version; {e}')
            try:
                from torchvision.models import vit_b_16, ViT_B_16_Weights
                vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
            except Exception:
                vit = vit_b_16(weights=None)
                cprint('[UltrasoundEncoder] ViT-B/16 weights download failed, init random', 'yellow')
            self.backbone = vit
            self.pool = None
            feat_dim = vit.heads[0].in_features
        else:
            raise ValueError(f'Unknown us backbone: {backbone}')
        self.projection = nn.Linear(feat_dim, out_dim)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            cprint(f'[UltrasoundEncoder] backbone frozen ({backbone})', 'cyan')
        cprint(f'[UltrasoundEncoder] {backbone}, feat_dim={feat_dim} -> {out_dim}', 'green')

    def forward(self, x):
        if self.backbone_name == 'resnet18':
            feat = self.backbone(x)
            feat = self.pool(feat)
            feat = feat.flatten(1)
        elif self.backbone_name in ('vit_s', 'vit_s_16'):
            x = self.backbone._process_input(x)
            n = x.shape[0]
            cls = self.backbone.class_token.expand(n, -1, -1)
            x = torch.cat([cls, x], dim=1)
            x = self.backbone.encoder(x)
            feat = x[:, 0]
        else:
            feat = self.backbone(x, return_features=True)
        feat = self.projection(feat)
        return feat

class LanguageEncoder(nn.Module):

    def __init__(self, out_dim=64, roberta_path='roberta-base'):
        super().__init__()
        from transformers import RobertaModel, RobertaTokenizer
        self.tokenizer = RobertaTokenizer.from_pretrained(roberta_path)
        self.roberta = RobertaModel.from_pretrained(roberta_path)
        for param in self.roberta.parameters():
            param.requires_grad = False
        self.projection = nn.Linear(self.roberta.config.hidden_size, out_dim)
        self._cached_cls = None
        cprint(f'[LanguageEncoder] frozen RoBERTa ({roberta_path}), {self.roberta.config.hidden_size} -> {out_dim}', 'green')

    def encode_text(self, text: str, device):
        tokens = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True)
        tokens = {k: v.to(device) for k, v in tokens.items()}
        with torch.no_grad():
            out = self.roberta(**tokens)
        cls_feat = out.last_hidden_state[:, 0, :].detach()
        self._cached_cls = cls_feat
        return self.projection(cls_feat)

    def forward(self, batch_size: int, device):
        assert self._cached_cls is not None, 'Call encode_text() first'
        feat = self.projection(self._cached_cls)
        return feat.expand(batch_size, -1)

class ModalityCrossAttention(nn.Module):

    def __init__(self, d_model, nhead=4, dim_feedforward=256, dropout=0.1, direction='bidir'):
        super().__init__()
        assert direction in ('bidir', 'g2b', 'b2g'), f'direction must be one of bidir/g2b/b2g, got {direction}'
        self.direction = direction
        if direction in ('bidir', 'g2b'):
            self.cross_attn_b2g = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        if direction in ('bidir', 'b2g'):
            self.cross_attn_g2b = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.ReLU(), nn.Linear(dim_feedforward, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, base_tokens, guide_tokens):
        if self.direction in ('bidir', 'g2b'):
            ca1, _ = self.cross_attn_b2g(base_tokens, guide_tokens, guide_tokens)
        else:
            ca1 = torch.zeros_like(base_tokens)
        if self.direction in ('bidir', 'b2g'):
            ca2, _ = self.cross_attn_g2b(guide_tokens, base_tokens, base_tokens)
        else:
            ca2 = torch.zeros_like(guide_tokens)
        all_tokens = torch.cat([base_tokens, guide_tokens], dim=1)
        ca_out = torch.cat([ca1, ca2], dim=1)
        all_tokens = self.norm1(all_tokens + self.dropout(ca_out))
        all_tokens = self.norm2(all_tokens + self.dropout(self.ffn(all_tokens)))
        return all_tokens

class WrenchConv1DEncoder(nn.Module):

    def __init__(self, wrench_dim=6, out_dim=64, mid_channels=32):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, mid_channels, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.Conv1d(mid_channels, mid_channels * 2, kernel_size=3, padding=1), nn.ReLU(inplace=True), nn.AdaptiveAvgPool1d(1))
        self.fc = nn.Linear(mid_channels * 2, out_dim)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = x.squeeze(-1)
        x = self.fc(x)
        return x

class CCoLPlusEncoder(nn.Module):

    def __init__(self, observation_space: Dict, img_crop_shape=None, out_channel=256, state_mlp_size=(64, 64), state_mlp_activation_fn=nn.ReLU, pointcloud_encoder_cfg=None, use_pc_color=False, pointnet_type='pointnet', use_us_img=False, use_wrench=False, us_encoder_dim=64, us_backbone='resnet18', wrench_mlp_size=(64, 64), wrench_encoder_type='mlp', wrench_conv1d_channels=32, freeze_us_backbone=True, use_cross_attn=False, cross_attn_nhead=4, cross_attn_ffn_dim=256, cross_attn_direction='bidir', use_us_in_fusion=True, use_language=False, language_instruction='', language_encoder_dim=64, roberta_path='roberta-base'):
        super().__init__()
        self.imagination_key = 'imagin_robot'
        self.state_key = 'agent_pos'
        self.point_cloud_key = 'point_cloud'
        self.rgb_image_key = 'image'
        self.n_output_channels = out_channel
        self.use_us_img = use_us_img
        self.use_wrench = use_wrench
        self.use_language = use_language
        self.language_instruction = language_instruction
        self.use_imagined_robot = self.imagination_key in observation_space.keys()
        self.point_cloud_shape = observation_space[self.point_cloud_key]
        self.state_shape = observation_space[self.state_key]
        if self.use_imagined_robot:
            self.imagination_shape = observation_space[self.imagination_key]
        else:
            self.imagination_shape = None
        cprint(f'[CCoLPlusEncoder] point cloud shape: {self.point_cloud_shape}', 'yellow')
        cprint(f'[CCoLPlusEncoder] state shape: {self.state_shape}', 'yellow')
        cprint(f'[CCoLPlusEncoder] imagination point shape: {self.imagination_shape}', 'yellow')
        self.use_pc_color = use_pc_color
        self.pointnet_type = pointnet_type
        if pointnet_type == 'pointnet':
            if use_pc_color:
                pointcloud_encoder_cfg.in_channels = 6
                self.extractor = PointNetEncoderXYZRGB(**pointcloud_encoder_cfg)
            else:
                pointcloud_encoder_cfg.in_channels = 3
                self.extractor = PointNetEncoderXYZ(**pointcloud_encoder_cfg)
        else:
            raise NotImplementedError(f'pointnet_type: {pointnet_type}')
        if len(state_mlp_size) == 0:
            raise RuntimeError(f'State mlp size is empty')
        elif len(state_mlp_size) == 1:
            net_arch = []
        else:
            net_arch = state_mlp_size[:-1]
        output_dim = state_mlp_size[-1]
        self.n_output_channels += output_dim
        self.state_mlp = nn.Sequential(*create_mlp(self.state_shape[0], output_dim, net_arch, state_mlp_activation_fn))
        if use_us_img:
            self.us_encoder = UltrasoundEncoder(out_dim=us_encoder_dim, freeze_backbone=freeze_us_backbone, backbone=us_backbone)
            self.n_output_channels += us_encoder_dim
            cprint(f'[CCoLPlusEncoder] ultrasound encoder enabled, out_dim={us_encoder_dim}', 'green')
        self.wrench_encoder_type = wrench_encoder_type
        if use_wrench:
            wrench_dim = observation_space['wrench'][0]
            if wrench_encoder_type == 'conv1d':
                w_output_dim = wrench_mlp_size[-1]
                self.wrench_encoder = WrenchConv1DEncoder(wrench_dim=wrench_dim, out_dim=w_output_dim, mid_channels=wrench_conv1d_channels)
                self.n_output_channels += w_output_dim
                cprint(f'[CCoLPlusEncoder] wrench Conv1D enabled, mid={wrench_conv1d_channels}, out_dim={w_output_dim}', 'green')
            else:
                if len(wrench_mlp_size) == 1:
                    w_net_arch = []
                else:
                    w_net_arch = list(wrench_mlp_size[:-1])
                w_output_dim = wrench_mlp_size[-1]
                self.wrench_encoder = nn.Sequential(*create_mlp(wrench_dim, w_output_dim, w_net_arch, state_mlp_activation_fn))
                self.n_output_channels += w_output_dim
                cprint(f'[CCoLPlusEncoder] wrench MLP enabled, out_dim={w_output_dim}', 'green')
        if use_language:
            self.lang_encoder = LanguageEncoder(out_dim=language_encoder_dim, roberta_path=roberta_path)
            self.n_output_channels += language_encoder_dim
            cprint(f"[CCoLPlusEncoder] language encoder enabled, instruction='{language_instruction}'", 'green')
        self.use_us_in_fusion = use_us_in_fusion
        if use_us_img and (not use_us_in_fusion):
            cprint(f'[CCoLPlusEncoder] B-option (P1): US encoded but EXCLUDED from CSA — bypasses to final_feat (UltraDP-style)', 'magenta')
        us_in_guide = use_us_img and use_us_in_fusion
        has_guide = us_in_guide or use_wrench or use_language
        self.use_cross_attn = use_cross_attn and has_guide
        if self.use_cross_attn:
            self.cross_attn = ModalityCrossAttention(d_model=out_channel, nhead=cross_attn_nhead, dim_feedforward=cross_attn_ffn_dim, dropout=0.1, direction=cross_attn_direction)
            cprint(f'[CCoLPlusEncoder] Cross-Attention fusion enabled, d_model={out_channel}, nhead={cross_attn_nhead}, direction={cross_attn_direction}', 'green')
        elif use_cross_attn and (not has_guide):
            cprint('[CCoLPlusEncoder] use_cross_attn=True but no guide modality, fallback to concat', 'yellow')
        cprint(f'[CCoLPlusEncoder] total output dim: {self.n_output_channels}', 'red')

    def forward(self, observations: Dict) -> torch.Tensor:
        points = observations[self.point_cloud_key]
        assert len(points.shape) == 3, cprint(f'point cloud shape: {points.shape}, length should be 3', 'red')
        if self.use_imagined_robot:
            img_points = observations[self.imagination_key][..., :points.shape[-1]]
            points = torch.concat([points, img_points], dim=1)
        pn_feat = self.extractor(points)
        state = observations[self.state_key]
        state_feat = self.state_mlp(state)
        B = pn_feat.shape[0]
        us_feat = self.us_encoder(observations['us_img']) if self.use_us_img else None
        wrench_feat = self.wrench_encoder(observations['wrench']) if self.use_wrench else None
        lang_feat = self.lang_encoder(B, pn_feat.device) if self.use_language else None
        if self.use_cross_attn:
            base_tokens = torch.stack([pn_feat, state_feat], dim=1)
            guide_list = []
            if lang_feat is not None:
                guide_list.append(lang_feat)
            if us_feat is not None and self.use_us_in_fusion:
                guide_list.append(us_feat)
            if wrench_feat is not None:
                guide_list.append(wrench_feat)
            guide_tokens = torch.stack(guide_list, dim=1)
            fused = self.cross_attn(base_tokens, guide_tokens)
            final_feat = fused.reshape(fused.shape[0], -1)
            if us_feat is not None and (not self.use_us_in_fusion):
                final_feat = torch.cat([final_feat, us_feat], dim=-1)
        else:
            feats = [pn_feat, state_feat]
            if lang_feat is not None:
                feats.append(lang_feat)
            if us_feat is not None:
                feats.append(us_feat)
            if wrench_feat is not None:
                feats.append(wrench_feat)
            final_feat = torch.cat(feats, dim=-1)
        return final_feat

    def output_shape(self):
        return self.n_output_channels
