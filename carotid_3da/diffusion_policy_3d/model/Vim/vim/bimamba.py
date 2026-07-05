import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    causal_conv1d_fn = None

class BiMamba(nn.Module):

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank='auto', dt_min=0.001, dt_max=0.1, dt_init='random', dt_scale=1.0, dt_init_floor=0.0001, conv_bias=True, bias=False, use_fast_path=True, layer_idx=None, device=None, dtype=None, bimamba_type='none', if_divide_out=False, init_layer_scale=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == 'auto' else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        self.bimamba_type = bimamba_type
        self.if_divide_out = if_divide_out
        self.init_layer_scale = init_layer_scale
        if init_layer_scale is not None:
            self.gamma = nn.Parameter(init_layer_scale * torch.ones(d_model), requires_grad=True)
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv1d = nn.Conv1d(in_channels=self.d_inner, out_channels=self.d_inner, bias=conv_bias, kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1, **factory_kwargs)
        self.activation = 'silu'
        self.act = nn.SiLU()
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
        dt_init_std = self.dt_rank ** (-0.5) * dt_scale
        if dt_init == 'constant':
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == 'random':
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(torch.rand(self.d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True
        A = repeat(torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device), 'n -> d n', d=self.d_inner).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D._no_weight_decay = True
        if bimamba_type == 'v1':
            A_b = repeat(torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device), 'n -> d n', d=self.d_inner).contiguous()
            self.A_b_log = nn.Parameter(torch.log(A_b))
            self.A_b_log._no_weight_decay = True
        elif bimamba_type == 'v2':
            A_b = repeat(torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device), 'n -> d n', d=self.d_inner).contiguous()
            self.A_b_log = nn.Parameter(torch.log(A_b))
            self.A_b_log._no_weight_decay = True
            self.conv1d_b = nn.Conv1d(in_channels=self.d_inner, out_channels=self.d_inner, bias=conv_bias, kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1, **factory_kwargs)
            self.x_proj_b = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
            self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            self.D_b = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_b._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def _ssm_scan(self, x, z, conv1d, x_proj, dt_proj, A, D, seqlen):
        if causal_conv1d_fn is None:
            x = self.act(conv1d(x)[..., :seqlen])
        else:
            x = causal_conv1d_fn(x=x, weight=rearrange(conv1d.weight, 'd 1 w -> d w'), bias=conv1d.bias, activation=self.activation)
        x_dbl = x_proj(rearrange(x, 'b d l -> (b l) d'))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = dt_proj.weight @ dt.t()
        dt = rearrange(dt, 'd (b l) -> b d l', l=seqlen)
        B = rearrange(B, '(b l) dstate -> b dstate l', l=seqlen).contiguous()
        C = rearrange(C, '(b l) dstate -> b dstate l', l=seqlen).contiguous()
        y = selective_scan_fn(x, dt, A, B, C, D, z=z, delta_bias=dt_proj.bias.float(), delta_softplus=True, return_last_state=False)
        return y

    def forward(self, hidden_states, inference_params=None):
        batch, seqlen, dim = hidden_states.shape
        xz = rearrange(self.in_proj.weight @ rearrange(hidden_states, 'b l d -> d (b l)'), 'd (b l) -> b d l', l=seqlen)
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), 'd -> d 1')
        A = -torch.exp(self.A_log.float())
        if self.bimamba_type == 'v2':
            x, z = xz.chunk(2, dim=1)
            A_b = -torch.exp(self.A_b_log.float())
            y_fwd = self._ssm_scan(x, z, self.conv1d, self.x_proj, self.dt_proj, A, self.D.float(), seqlen)
            y_bwd = self._ssm_scan(x.flip([-1]), z.flip([-1]), self.conv1d_b, self.x_proj_b, self.dt_proj_b, A_b, self.D_b.float(), seqlen)
            if self.if_divide_out:
                y = rearrange(y_fwd + y_bwd.flip([-1]), 'b d l -> b l d') / 2
            else:
                y = rearrange(y_fwd + y_bwd.flip([-1]), 'b d l -> b l d')
            out = self.out_proj(y)
        else:
            x, z = xz.chunk(2, dim=1)
            if causal_conv1d_fn is None:
                x = self.act(self.conv1d(x)[..., :seqlen])
            else:
                x = causal_conv1d_fn(x=x, weight=rearrange(self.conv1d.weight, 'd 1 w -> d w'), bias=self.conv1d.bias, activation=self.activation)
            x_dbl = self.x_proj(rearrange(x, 'b d l -> (b l) d'))
            dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = self.dt_proj.weight @ dt.t()
            dt = rearrange(dt, 'd (b l) -> b d l', l=seqlen)
            B = rearrange(B, '(b l) dstate -> b dstate l', l=seqlen).contiguous()
            C = rearrange(C, '(b l) dstate -> b dstate l', l=seqlen).contiguous()
            y = selective_scan_fn(x, dt, A, B, C, self.D.float(), z=z, delta_bias=self.dt_proj.bias.float(), delta_softplus=True, return_last_state=False)
            y = rearrange(y, 'b d l -> b l d')
            out = self.out_proj(y)
        if self.init_layer_scale is not None:
            out = out * self.gamma
        return out

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
        conv_state = torch.zeros(batch_size, self.d_model * self.expand, self.d_conv, device=device, dtype=conv_dtype)
        ssm_dtype = self.dt_proj.weight.dtype if dtype is None else dtype
        ssm_state = torch.zeros(batch_size, self.d_model * self.expand, self.d_state, device=device, dtype=ssm_dtype)
        return (conv_state, ssm_state)
