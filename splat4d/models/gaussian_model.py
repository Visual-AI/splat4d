"""Feed-forward Asymmetric U-Net 3D/4D Gaussian Model (LGM & L4GM checkpoint compatible)."""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from splat4d.camera import build_lgm_plucker_rays
from splat4d.config import Coarse4DGSConfig
from splat4d.models.renderer import GaussianRenderer
from splat4d.models.unet import AsymmetricUNet


class FeedForward4DGSModel(nn.Module):
    """Feed-forward multi-view Asymmetric U-Net predicting Splatter-Image 3D/4D Gaussians.

    Supports both:
    - `backbone == "l4gm"` (`use_temp_attn=True`, loads `jiawei011/L4GM/recon.safetensors`)
    - `backbone == "lgm"`  (`use_temp_attn=False`, loads `ashawkey/LGM/model_fp16_fixrot.safetensors`)
    """

    def __init__(self, cfg: Coarse4DGSConfig, device: str = "cuda"):
        super().__init__()
        self.cfg = cfg
        self.use_temp_attn = cfg.backbone == "l4gm"

        self.unet = AsymmetricUNet(
            in_channels=9,
            out_channels=14,
            down_channels=cfg.down_channels,
            down_attention=cfg.down_attention,
            mid_attention=cfg.mid_attention,
            up_channels=cfg.up_channels,
            up_attention=cfg.up_attention,
            num_views=cfg.num_input_views,
            num_frames=cfg.temp_window_size,
            use_temp_attn=self.use_temp_attn,
        )
        self.conv = nn.Conv2d(14, 14, kernel_size=1)
        self.gs = GaussianRenderer(
            output_size=cfg.output_size,
            fovy=cfg.fovy,
            znear=cfg.znear,
            zfar=cfg.zfar,
            cam_radius=cfg.cam_radius,
            device=device,
        )

    @staticmethod
    def activate_gaussians(raw: torch.Tensor) -> torch.Tensor:
        """Convert raw U-Net splatter predictions [..., 14] into valid 3DGS parameters."""
        pos = raw[..., 0:3].clamp(-1.0, 1.0)
        opacity = torch.sigmoid(raw[..., 3:4])
        scale = 0.1 * F.softplus(raw[..., 4:7])
        rot = F.normalize(raw[..., 7:11], dim=-1)
        rgb = 0.5 * torch.tanh(raw[..., 11:14]) + 0.5
        return torch.cat([pos, opacity, scale, rot, rgb], dim=-1)

    def prepare_default_rays(self, device: torch.device, elevation: float = 0.0) -> torch.Tensor:
        return build_lgm_plucker_rays(
            azimuths=(0.0, 90.0, 180.0, 270.0),
            elevation=elevation,
            radius=self.cfg.cam_radius,
            image_size=self.cfg.input_size,
            fovy=self.cfg.fovy,
            device=device,
        )

    def forward_gaussians(self, images: torch.Tensor, num_frames: int = 1) -> torch.Tensor:
        """Predict 3D/4D Gaussians from multi-view feature tensor.

        Args:
            images: [B, T * V, 9, H, W] (RGB normalized + 6D Plucker rays)
            num_frames: T (number of temporal frames in this batch)
        Returns:
            gaussians: [B * T, V * splat_size^2, 14]
        """
        B, TV, C, H, W = images.shape
        V = TV // num_frames
        x = images.view(B * num_frames * V, C, H, W)
        x = self.unet(x, num_frames=num_frames, num_views=V)
        x = self.conv(x)
        x = x.reshape(B * num_frames, V, 14, self.cfg.splat_size, self.cfg.splat_size)
        x = x.permute(0, 1, 3, 4, 2).reshape(B * num_frames, -1, 14).contiguous()
        return self.activate_gaussians(x)

    def load_pretrained(self, ckpt_path: Optional[str] = None) -> str:
        """Load pretrained L4GM or LGM weights, auto-downloading from HuggingFace if needed."""
        path = ckpt_path or self.cfg.checkpoint_path
        if path is None:
            if self.cfg.backbone == "l4gm":
                path = hf_hub_download(
                    repo_id=self.cfg.l4gm_repo, filename=self.cfg.l4gm_filename
                )
            else:
                path = hf_hub_download(
                    repo_id=self.cfg.lgm_repo, filename=self.cfg.lgm_filename
                )

        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        if path.endswith(".safetensors"):
            ckpt = load_file(path, device="cpu")
        else:
            ckpt = torch.load(path, map_location="cpu", weights_only=True)

        missing, unexpected = self.load_state_dict(ckpt, strict=False)
        # Filter out harmless lpips_loss keys if present in training checkpoints
        unexpected = [k for k in unexpected if "lpips_loss" not in k]
        print(
            f"[Coarse4DGS] Loaded {self.cfg.backbone.upper()} weights from {path} "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
        if missing:
            print(f"  [WARN] Missing keys (first 5): {missing[:5]}")
        return path
