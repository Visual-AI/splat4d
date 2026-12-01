"""Differentiable gsplat 3D/4D Gaussian Renderer returning RGB, Alpha, and Expected Depth."""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional, Sequence

# Ensure venv bin directory (containing ninja) is on PATH for gsplat JIT loading
_venv_bin = os.path.dirname(sys.executable)
if _venv_bin and _venv_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{_venv_bin}:{os.environ.get('PATH', '')}"

import imageio
import numpy as np
import torch
from gsplat.rendering import rasterization
from plyfile import PlyData, PlyElement

from splat4d.camera import build_gsplat_cameras


def _inverse_sigmoid(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


class GaussianRenderer:
    """Fast GPU 3D/4D Gaussian Splatting renderer backed by `gsplat`."""

    def __init__(
        self,
        output_size: int = 512,
        fovy: float = 49.1,
        znear: float = 0.5,
        zfar: float = 2.5,
        cam_radius: float = 1.5,
        device: str = "cuda",
    ):
        self.output_size = output_size
        self.fovy = fovy
        self.znear = znear
        self.zfar = zfar
        self.cam_radius = cam_radius
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

    def render_views(
        self,
        gaussians: torch.Tensor,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
        image_size: Optional[int] = None,
        bg_color: Optional[torch.Tensor] = None,
        return_depth: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Render a single-frame Gaussian set [N, 14] from V camera views.

        Gaussian 14-channel layout (LGM/L4GM standard):
          [0:3]   pos (xyz in [-1, 1])
          [3:4]   opacity in (0, 1)
          [4:7]   scale > 0
          [7:11]  rotation quaternion (w, x, y, z) normalized
          [11:14] rgb in [0, 1]
        """
        H = W = image_size or self.output_size
        V = viewmats.shape[0]
        device = gaussians.device

        if bg_color is None:
            bg = torch.ones((V, 3), dtype=torch.float32, device=device)
        elif bg_color.ndim == 1:
            bg = bg_color.to(device=device, dtype=torch.float32).unsqueeze(0).expand(V, -1).contiguous()
        else:
            bg = bg_color.to(device=device, dtype=torch.float32)

        means = gaussians[:, 0:3].contiguous().float()
        opacities = gaussians[:, 3].contiguous().float()
        scales = gaussians[:, 4:7].contiguous().float()
        quats = gaussians[:, 7:11].contiguous().float()
        colors = gaussians[:, 11:14].contiguous().float()

        mode = "RGB+ED" if return_depth else "RGB"
        renders, alphas, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats.float().to(device),
            Ks=Ks.float().to(device),
            width=W,
            height=H,
            near_plane=self.znear,
            far_plane=self.zfar,
            packed=False,
            backgrounds=None if return_depth else bg,
            render_mode=mode,
        )

        rgb_hwc = renders[..., :3]
        if return_depth:
            rgb_hwc = rgb_hwc + (1.0 - alphas) * bg.view(V, 1, 1, 3)
        rgb = rgb_hwc.permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0)  # [V, 3, H, W]
        alpha = alphas.permute(0, 3, 1, 2).contiguous().clamp(0.0, 1.0)  # [V, 1, H, W]
        out = {"image": rgb, "alpha": alpha}
        if return_depth:
            depth = renders[..., 3:4].permute(0, 3, 1, 2).contiguous()  # [V, 1, H, W]
            out["depth"] = depth
        return out

    @torch.inference_mode()
    def render_sequence(
        self,
        gaussians_seq: torch.Tensor,
        azimuths: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
        elevation: float = 0.0,
        image_size: Optional[int] = None,
        return_depth: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Render a 4D Gaussian sequence [T, N, 14] across fixed views -> numpy arrays."""
        H = image_size or self.output_size
        viewmats, Ks = build_gsplat_cameras(
            azimuths=azimuths,
            elevations=elevation,
            radius=self.cam_radius,
            fovy=self.fovy,
            image_size=H,
            device=gaussians_seq.device,
        )
        T = gaussians_seq.shape[0]
        imgs_list, alps_list, deps_list = [], [], []
        for t in range(T):
            res = self.render_views(
                gaussians_seq[t], viewmats, Ks, image_size=H, return_depth=return_depth
            )
            imgs_list.append(res["image"].permute(0, 2, 3, 1).cpu().numpy())  # [V, H, W, 3]
            alps_list.append(res["alpha"].squeeze(1).cpu().numpy())  # [V, H, W]
            if return_depth:
                deps_list.append(res["depth"].squeeze(1).cpu().numpy())

        out = {
            "images": np.stack(imgs_list, axis=0),  # [T, V, H, W, 3]
            "alphas": np.stack(alps_list, axis=0),  # [T, V, H, W]
        }
        if return_depth:
            out["depths"] = np.stack(deps_list, axis=0)  # [T, V, H, W]
        return out

    @torch.inference_mode()
    def render_turntable_video(
        self,
        gaussians_seq: torch.Tensor,
        output_mp4: str,
        fps: int = 15,
        num_orbit_frames: int = 90,
        elevation: float = 0.0,
        image_size: Optional[int] = None,
    ) -> None:
        """Render a smooth 360-degree dynamic turntable MP4 cycling through the 4D motion."""
        H = image_size or self.output_size
        T = gaussians_seq.shape[0]
        azimuths = np.linspace(0.0, 360.0, num_orbit_frames, endpoint=False)
        viewmats, Ks = build_gsplat_cameras(
            azimuths=azimuths,
            elevations=elevation,
            radius=self.cam_radius,
            fovy=self.fovy,
            image_size=H,
            device=gaussians_seq.device,
        )
        frames = []
        for i in range(num_orbit_frames):
            t_idx = i % T
            res = self.render_views(
                gaussians_seq[t_idx], viewmats[i : i + 1], Ks[i : i + 1], image_size=H
            )
            img = (res["image"][0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            frames.append(img)

        os.makedirs(os.path.dirname(output_mp4) or ".", exist_ok=True)
        imageio.mimwrite(output_mp4, frames, fps=fps)

    @staticmethod
    def save_ply(gaussians: torch.Tensor, path: str, opacity_threshold: float = 0.005) -> None:
        """Save single-frame Gaussians [N, 14] in standard 3DGS PLY format."""
        g = gaussians.detach().float()
        mask = g[:, 3] >= opacity_threshold
        if mask.sum() == 0:
            mask = torch.ones_like(mask, dtype=torch.bool)
        g = g[mask]

        xyz = g[:, 0:3].cpu().numpy()
        opacity = _inverse_sigmoid(g[:, 3:4]).cpu().numpy()
        scales = torch.log(g[:, 4:7].clamp(min=1e-7)).cpu().numpy()
        rots = g[:, 7:11].cpu().numpy()
        f_dc = ((g[:, 11:14] - 0.5) / 0.28209479177387814).cpu().numpy()

        attrs = [
            "x", "y", "z",
            "f_dc_0", "f_dc_1", "f_dc_2",
            "opacity",
            "scale_0", "scale_1", "scale_2",
            "rot_0", "rot_1", "rot_2", "rot_3",
        ]
        dtype_full = [(a, "f4") for a in attrs]
        data = np.concatenate([xyz, f_dc, opacity, scales, rots], axis=1)
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        elements[:] = list(map(tuple, data))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        PlyData([PlyElement.describe(elements, "vertex")]).write(path)
