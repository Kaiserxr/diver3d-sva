"""Frozen DINOv3 image encoder: photo -> one feature per 16 x 16 pixel patch (docs/FUSION.md).

ViT-S/16 on 1280 x 720: 80 x 45 = 3,600 patches x 384 numbers, last layer after its layer norm. The CLS token and
the 4 register tokens are dropped.

WEIGHTS: a folder with the released model in Hugging Face format (facebook/dinov3-vits16-pretrain-lvd1689m). It is
gated: its licence has to be accepted once on the website. WEIGHTS: random builds the same network with random
weights, for shape tests only.
"""
import torch
import torch.nn as nn


class DINOv3Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from transformers import AutoModel
        weights = cfg.WEIGHTS
        if weights == 'random':
            from transformers import DINOv3ViTConfig
            self.vit = AutoModel.from_config(DINOv3ViTConfig(patch_size=16, hidden_size=384, intermediate_size=1536,
                                                             num_hidden_layers=12, num_attention_heads=6, num_register_tokens=4))
        else:
            self.vit = AutoModel.from_pretrained(weights, local_files_only=True)
        self.patch = self.vit.config.patch_size
        self.dim = self.vit.config.hidden_size
        self.skip = 1 + self.vit.config.num_register_tokens
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)                        # always frozen, always in test mode

    @torch.no_grad()
    def forward(self, photo):
        """(B, 3, H, W) in 0..255 -> (B, H/16, W/16, C)."""
        B, _, H, W = photo.shape
        x = (photo.float() / 255 - self.mean) / self.std
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
            t = self.vit(pixel_values=x).last_hidden_state[:, self.skip:]
        return t.float().reshape(B, H // self.patch, W // self.patch, self.dim)
