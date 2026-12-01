"""Stage 2: Feed-Forward Coarse 4D Gaussian Field Initialization.

Supports both L4GM (temporal-attention Asymmetric U-Net with canonical medoid anchor or
dynamic multi-view inputs) and LGM (per-frame Asymmetric U-Net). Handles arbitrary video
lengths via single-pass temporal attention or overlapping sliding windows.
"""

from __future__ import annotations

import time
from typing import Optional

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from splat4d.config import Coarse4DGSConfig
from splat4d.models.gaussian_model import FeedForward4DGSModel
from splat4d.multiview import MultiViewSequence

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Coarse4DGSPredictor:
    """Predicts initial 4D Gaussian fields [T, N, 14] from multi-view image sequences."""

    def __init__(
        self,
        cfg: Coarse4DGSConfig,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.model: Optional[FeedForward4DGSModel] = None

    def load(self) -> FeedForward4DGSModel:
        if self.model is None:
            model = FeedForward4DGSModel(self.cfg, device=str(self.device))
            model.load_pretrained()
            model = model.to(self.device).eval()
            self.model = model
        return self.model

    def offload(self):
        if self.model is not None:
            self.model.to("cpu")
            torch.cuda.empty_cache()

    @torch.no_grad()
    def predict(self, mv: MultiViewSequence) -> torch.Tensor:
        """Run feed-forward 4DGS prediction -> [T, N, 14] float32 tensor on GPU."""
        model = self.load()
        t0 = time.time()

        T = mv.images.shape[0]
        # Extract the 4 canonical orthogonal views [0, 90, 180, 270]
        ortho_imgs = mv.images[:, list(mv.ortho_indices)]  # [T, 4, H, W, 3] float32 in [0, 1]

        if self.cfg.backbone == "l4gm" and not self.cfg.use_dynamic_mv_views:
            # Native L4GM canonical-anchor conditioning: dynamic front video [0..T-1]
            # paired with the consensus canonical medoid novel views for smooth 4D propagation
            c_idx = int(getattr(mv, "canonical_idx", 0))
            c_idx = max(0, min(T - 1, c_idx))
            ortho_imgs = ortho_imgs.copy()
            ortho_imgs[:, 1:] = ortho_imgs[c_idx : c_idx + 1, 1:]
            print(f"[Stage 2] L4GM using canonical medoid anchor frame t={c_idx} for smooth 4D motion propagation")

        rays = model.prepare_default_rays(self.device)  # [4, 6, input_size, input_size]

        # Prepare normalized RGB + Plucker ray tensor [T, 4, 9, input_size, input_size]
        x = torch.from_numpy(ortho_imgs).permute(0, 1, 4, 2, 3).float().to(self.device)  # [T, 4, 3, H, W]
        x = x.reshape(T * 4, 3, x.shape[-2], x.shape[-1])
        x = F.interpolate(x, size=(self.cfg.input_size, self.cfg.input_size), mode="bilinear", align_corners=False)
        x = TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD)
        x = x.reshape(T, 4, 3, self.cfg.input_size, self.cfg.input_size)
        rays_exp = rays.unsqueeze(0).expand(T, -1, -1, -1, -1)
        feat = torch.cat([x, rays_exp], dim=2)  # [T, 4, 9, input_size, input_size]

        use_amp = self.device.type == "cuda" and self.dtype in (torch.float16, torch.bfloat16)

        if self.cfg.backbone == "lgm":
            # LGM has no temporal attention -> process per frame
            gs_list = []
            with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=use_amp):
                for t in range(T):
                    g_t = model.forward_gaussians(feat[t : t + 1].reshape(1, 4, 9, self.cfg.input_size, self.cfg.input_size), num_frames=1)
                    gs_list.append(g_t.float())
            gaussians = torch.cat(gs_list, dim=0)  # [T, N, 14]
        else:
            # L4GM with temporal attention: run sliding chunks (or full sequence if T <= window)
            win = max(2, min(self.cfg.temp_window_size, T))
            if T <= win:
                with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=use_amp):
                    inp = feat.reshape(1, T * 4, 9, self.cfg.input_size, self.cfg.input_size)
                    gaussians = model.forward_gaussians(inp, num_frames=T).float()
            else:
                # Overlapping temporal windows (stride = win - 1) for seamless long videos
                stride = max(1, win - 1)
                starts = list(range(0, T - win + 1, stride))
                if starts[-1] + win < T:
                    starts.append(T - win)

                N_pts = 4 * self.cfg.splat_size * self.cfg.splat_size
                acc = torch.zeros((T, N_pts, 14), dtype=torch.float32, device=self.device)
                w_sum = torch.zeros((T, 1, 1), dtype=torch.float32, device=self.device)

                with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=use_amp):
                    for s in starts:
                        chunk = feat[s : s + win].reshape(1, win * 4, 9, self.cfg.input_size, self.cfg.input_size)
                        g_chunk = model.forward_gaussians(chunk, num_frames=win).float()
                        acc[s : s + win] += g_chunk
                        w_sum[s : s + win] += 1.0

                gaussians = acc / w_sum.clamp(min=1.0)
                # Re-normalize averaged quaternions
                gaussians[..., 7:11] = F.normalize(gaussians[..., 7:11], dim=-1)

        dt = time.time() - t0
        print(
            f"[Stage 2] Predicted coarse 4DGS ({self.cfg.backbone.upper()}): "
            f"shape={tuple(gaussians.shape)} in {dt:.2f}s"
        )
        return gaussians
