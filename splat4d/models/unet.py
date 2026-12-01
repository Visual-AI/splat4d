"""Unified Asymmetric U-Net supporting both LGM (3D) and L4GM (4D temporal attention).

State-dict keys are 100% compatible with:
- `jiawei011/L4GM` (`recon.safetensors`, `interp.safetensors`) when `use_temp_attn=True`
- `ashawkey/LGM` (`model_fp16_fixrot.safetensors`, `model.safetensors`) when `use_temp_attn=False`

Additionally, `num_frames` can be passed dynamically at forward time so arbitrary video
lengths work seamlessly without re-instantiating the network.
"""

from __future__ import annotations

from functools import partial
from typing import Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from splat4d.models.attention import MemEffAttention


class MVAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        groups: int = 32,
        eps: float = 1e-5,
        residual: bool = True,
        skip_scale: float = 1.0,
        num_views: int = 4,
    ):
        super().__init__()
        self.residual = residual
        self.skip_scale = skip_scale
        self.num_views = num_views

        self.norm = nn.GroupNorm(num_groups=groups, num_channels=dim, eps=eps, affine=True)
        self.attn = MemEffAttention(dim, num_heads, qkv_bias, proj_bias, attn_drop, proj_drop)

    def forward(self, x: torch.Tensor, num_views: Optional[int] = None) -> torch.Tensor:
        V = num_views or self.num_views
        BTV, C, H, W = x.shape
        BT = BTV // V

        res = x
        x = self.norm(x)
        x = x.reshape(BT, V, C, H, W).permute(0, 1, 3, 4, 2).contiguous().reshape(BT, -1, C)
        x = self.attn(x)
        x = x.reshape(BT, V, H, W, C).permute(0, 1, 4, 2, 3).contiguous().reshape(BTV, C, H, W)
        if self.residual:
            x = (x + res) * self.skip_scale
        return x


class TempAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        groups: int = 32,
        eps: float = 1e-5,
        residual: bool = True,
        skip_scale: float = 1.0,
        num_views: int = 4,
        num_frames: int = 8,
    ):
        super().__init__()
        self.residual = residual
        self.skip_scale = skip_scale
        self.num_views = num_views
        self.num_frames = num_frames

        self.norm = nn.GroupNorm(num_groups=groups, num_channels=dim, eps=eps, affine=True)
        self.attn = MemEffAttention(dim, num_heads, qkv_bias, proj_bias, attn_drop, proj_drop)

    def forward(
        self, x: torch.Tensor, num_frames: Optional[int] = None, num_views: Optional[int] = None
    ) -> torch.Tensor:
        T = num_frames or self.num_frames
        V = num_views or self.num_views
        BTV, C, H, W = x.shape
        BV = BTV // T
        B = BV // V

        res = x
        x = self.norm(x)
        x = x.reshape(B, T, V, C, H, W).permute(0, 2, 1, 3, 4, 5).contiguous()
        x = x.reshape(BV, T, C, H, W).permute(0, 1, 3, 4, 2).contiguous().reshape(BV, -1, C)
        x = self.attn(x)
        x = x.reshape(BV, T, H, W, C).permute(0, 1, 4, 2, 3).contiguous().reshape(B, V, T, C, H, W)
        x = x.permute(0, 2, 1, 3, 4, 5).contiguous().reshape(BTV, C, H, W)
        if self.residual:
            x = (x + res) * self.skip_scale
        return x


class ResnetBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        resample: Literal["default", "up", "down"] = "default",
        groups: int = 32,
        eps: float = 1e-5,
        skip_scale: float = 1.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.skip_scale = skip_scale

        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=in_channels, eps=eps, affine=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps, affine=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.act = F.silu

        self.resample = None
        if resample == "up":
            self.resample = partial(F.interpolate, scale_factor=2.0, mode="nearest")
        elif resample == "down":
            self.resample = nn.AvgPool2d(kernel_size=2, stride=2)

        self.shortcut = nn.Identity()
        if self.in_channels != self.out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = self.act(self.norm1(x))
        if self.resample is not None:
            res = self.resample(res)
            x = self.resample(x)
        x = self.conv1(x)
        x = self.conv2(self.act(self.norm2(x)))
        return (x + self.shortcut(res)) * self.skip_scale


class DownBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int = 1,
        downsample: bool = True,
        attention: bool = True,
        attention_heads: int = 16,
        skip_scale: float = 1.0,
        num_views: int = 4,
        num_frames: int = 8,
        use_temp_attn: bool = True,
    ):
        super().__init__()
        nets, attns, t_attns = [], [], []
        for i in range(num_layers):
            cin = in_channels if i == 0 else out_channels
            nets.append(ResnetBlock(cin, out_channels, skip_scale=skip_scale))
            if attention:
                attns.append(MVAttention(out_channels, attention_heads, skip_scale=skip_scale, num_views=num_views))
                t_attns.append(
                    TempAttention(
                        out_channels, attention_heads, skip_scale=skip_scale, num_views=num_views, num_frames=num_frames
                    )
                    if use_temp_attn
                    else None
                )
            else:
                attns.append(None)
                t_attns.append(None)
        self.nets = nn.ModuleList(nets)
        self.attns = nn.ModuleList(attns)
        self.t_attns = nn.ModuleList(t_attns)
        self.downsample = (
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1) if downsample else None
        )

    def forward(self, x: torch.Tensor, num_frames: int, num_views: int):
        xs = []
        for attn, t_attn, net in zip(self.attns, self.t_attns, self.nets):
            x = net(x)
            if attn is not None:
                x = attn(x, num_views=num_views)
            if t_attn is not None:
                x = t_attn(x, num_frames=num_frames, num_views=num_views)
            xs.append(x)
        if self.downsample is not None:
            x = self.downsample(x)
            xs.append(x)
        return x, xs


class MidBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_layers: int = 1,
        attention: bool = True,
        attention_heads: int = 16,
        skip_scale: float = 1.0,
        num_views: int = 4,
        num_frames: int = 8,
        use_temp_attn: bool = True,
    ):
        super().__init__()
        nets = [ResnetBlock(in_channels, in_channels, skip_scale=skip_scale)]
        attns, t_attns = [], []
        for _ in range(num_layers):
            nets.append(ResnetBlock(in_channels, in_channels, skip_scale=skip_scale))
            if attention:
                attns.append(MVAttention(in_channels, attention_heads, skip_scale=skip_scale, num_views=num_views))
                t_attns.append(
                    TempAttention(
                        in_channels, attention_heads, skip_scale=skip_scale, num_views=num_views, num_frames=num_frames
                    )
                    if use_temp_attn
                    else None
                )
            else:
                attns.append(None)
                t_attns.append(None)
        self.nets = nn.ModuleList(nets)
        self.attns = nn.ModuleList(attns)
        self.t_attns = nn.ModuleList(t_attns)

    def forward(self, x: torch.Tensor, num_frames: int, num_views: int) -> torch.Tensor:
        x = self.nets[0](x)
        for attn, t_attn, net in zip(self.attns, self.t_attns, self.nets[1:]):
            if attn is not None:
                x = attn(x, num_views=num_views)
            if t_attn is not None:
                x = t_attn(x, num_frames=num_frames, num_views=num_views)
            x = net(x)
        return x


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        prev_out_channels: int,
        out_channels: int,
        num_layers: int = 1,
        upsample: bool = True,
        attention: bool = True,
        attention_heads: int = 16,
        skip_scale: float = 1.0,
        num_views: int = 4,
        num_frames: int = 8,
        use_temp_attn: bool = True,
    ):
        super().__init__()
        nets, attns, t_attns = [], [], []
        for i in range(num_layers):
            cin = in_channels if i == 0 else out_channels
            cskip = prev_out_channels if (i == num_layers - 1) else out_channels
            nets.append(ResnetBlock(cin + cskip, out_channels, skip_scale=skip_scale))
            if attention:
                attns.append(MVAttention(out_channels, attention_heads, skip_scale=skip_scale, num_views=num_views))
                t_attns.append(
                    TempAttention(
                        out_channels, attention_heads, skip_scale=skip_scale, num_views=num_views, num_frames=num_frames
                    )
                    if use_temp_attn
                    else None
                )
            else:
                attns.append(None)
                t_attns.append(None)
        self.nets = nn.ModuleList(nets)
        self.attns = nn.ModuleList(attns)
        self.t_attns = nn.ModuleList(t_attns)
        self.upsample = (
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1) if upsample else None
        )

    def forward(self, x: torch.Tensor, xs, num_frames: int, num_views: int) -> torch.Tensor:
        for attn, t_attn, net in zip(self.attns, self.t_attns, self.nets):
            res_x = xs[-1]
            xs = xs[:-1]
            x = torch.cat([x, res_x], dim=1)
            x = net(x)
            if attn is not None:
                x = attn(x, num_views=num_views)
            if t_attn is not None:
                x = t_attn(x, num_frames=num_frames, num_views=num_views)
        if self.upsample is not None:
            x = F.interpolate(x, scale_factor=2.0, mode="nearest")
            x = self.upsample(x)
        return x


class AsymmetricUNet(nn.Module):
    """Asymmetric multi-view (and optionally temporal) U-Net for Splatter-Image 3D/4D GS."""

    def __init__(
        self,
        in_channels: int = 9,
        out_channels: int = 14,
        down_channels: Tuple[int, ...] = (64, 128, 256, 512, 1024, 1024),
        down_attention: Tuple[bool, ...] = (False, False, False, True, True, True),
        mid_attention: bool = True,
        up_channels: Tuple[int, ...] = (1024, 1024, 512, 256, 128),
        up_attention: Tuple[bool, ...] = (True, True, True, False, False),
        layers_per_block: int = 2,
        skip_scale: float = float(np.sqrt(0.5)),
        num_views: int = 4,
        num_frames: int = 8,
        use_temp_attn: bool = True,
    ):
        super().__init__()
        self.num_views = num_views
        self.num_frames = num_frames
        self.use_temp_attn = use_temp_attn

        self.conv_in = nn.Conv2d(in_channels, down_channels[0], kernel_size=3, stride=1, padding=1)

        down_blocks = []
        cout = down_channels[0]
        for i in range(len(down_channels)):
            cin = cout
            cout = down_channels[i]
            down_blocks.append(
                DownBlock(
                    cin,
                    cout,
                    num_layers=layers_per_block,
                    downsample=(i != len(down_channels) - 1),
                    attention=down_attention[i],
                    skip_scale=skip_scale,
                    num_views=num_views,
                    num_frames=num_frames,
                    use_temp_attn=use_temp_attn,
                )
            )
        self.down_blocks = nn.ModuleList(down_blocks)

        self.mid_block = MidBlock(
            down_channels[-1],
            attention=mid_attention,
            skip_scale=skip_scale,
            num_views=num_views,
            num_frames=num_frames,
            use_temp_attn=use_temp_attn,
        )

        up_blocks = []
        cout = up_channels[0]
        for i in range(len(up_channels)):
            cin = cout
            cout = up_channels[i]
            cskip = down_channels[max(-2 - i, -len(down_channels))]
            up_blocks.append(
                UpBlock(
                    cin,
                    cskip,
                    cout,
                    num_layers=layers_per_block + 1,
                    upsample=(i != len(up_channels) - 1),
                    attention=up_attention[i],
                    skip_scale=skip_scale,
                    num_views=num_views,
                    num_frames=num_frames,
                    use_temp_attn=use_temp_attn,
                )
            )
        self.up_blocks = nn.ModuleList(up_blocks)

        self.norm_out = nn.GroupNorm(num_channels=up_channels[-1], num_groups=32, eps=1e-5)
        self.conv_out = nn.Conv2d(up_channels[-1], out_channels, kernel_size=3, stride=1, padding=1)

    def forward(
        self, x: torch.Tensor, num_frames: Optional[int] = None, num_views: Optional[int] = None
    ) -> torch.Tensor:
        T = num_frames or self.num_frames
        V = num_views or self.num_views

        x = self.conv_in(x)
        xss = [x]
        for block in self.down_blocks:
            x, xs = block(x, num_frames=T, num_views=V)
            xss.extend(xs)

        x = self.mid_block(x, num_frames=T, num_views=V)

        for block in self.up_blocks:
            xs = xss[-len(block.nets) :]
            xss = xss[: -len(block.nets)]
            x = block(x, xs, num_frames=T, num_views=V)

        x = F.silu(self.norm_out(x))
        return self.conv_out(x)
