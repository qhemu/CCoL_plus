from __future__ import annotations
import torch
import torch.nn as nn
import torchvision
IMG_SIZE = 224

class UsCenterlineHead(nn.Module):

    def __init__(self, freeze_backbone: bool=True):
        super().__init__()
        try:
            resnet = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
        except Exception:
            resnet = torchvision.models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Dropout(0.1), nn.Linear(256, 1), nn.Tanh())
        self.register_buffer('img_mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('img_std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def forward(self, x):
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        x = (x - self.img_mean) / self.img_std
        with torch.set_grad_enabled(self.training and any((p.requires_grad for p in self.backbone.parameters()))):
            feat = self.backbone(x)
        return self.head(feat).squeeze(-1)

    @staticmethod
    def load_pretrained(ckpt_path: str, device: str='cpu') -> 'UsCenterlineHead':
        model = UsCenterlineHead(freeze_backbone=True)
        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.head.load_state_dict(payload['head_state_dict'])
        model.eval()
        model.to(device)
        return model
