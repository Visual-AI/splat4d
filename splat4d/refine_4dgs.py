"""Stage 3c: Differentiable 4D Gaussian Splatting Optimization Feedback Loop.

Optimizes the 4DGS sequence [T, N, 14] against refined multi-view video sequences
using `gsplat` with per-view weighted L1 + SSIM + LPIPS photometric loss, foreground
alpha loss, first/second-order temporal smoothness, canonical appearance consistency,
and geometric initialization anchoring.
"""

from __future__ import annotations

import time
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from splat4d.camera import build_gsplat_cameras
from splat4d.config import Refine4DGSConfig
from splat4d.models.renderer import GaussianRenderer


def _inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def _inverse_softplus(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=eps)
    return x + torch.log(-torch.expm1(-x))


def _ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Fast differentiable 1 - SSIM loss for [B, C, H, W] tensors in [0, 1]."""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    pad = window_size // 2
    mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(target, window_size, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(pred * pred, window_size, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(target * target, window_size, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(pred * target, window_size, stride=1, padding=pad) - mu_x * mu_y

    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (
        (mu_x * mu_x + mu_y * mu_y + C1) * (sigma_x + sigma_y + C2).clamp(min=1e-6)
    )
    return (1.0 - ssim_map).mean()


class FourDGSRefiner:
    """Differentiable 4DGS optimizer aligning Gaussians to refined multi-view video targets."""

    def __init__(self, cfg: Refine4DGSConfig, renderer: GaussianRenderer, device: str = "cuda"):
        self.cfg = cfg
        self.renderer = renderer
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.lpips_fn = None

    def _get_lpips(self):
        if self.lpips_fn is None and self.cfg.weight_lpips > 0:
            import lpips

            self.lpips_fn = lpips.LPIPS(net="vgg", verbose=False).to(self.device).eval()
            self.lpips_fn.requires_grad_(False)
        return self.lpips_fn

    def offload(self):
        if self.lpips_fn is not None:
            self.lpips_fn.to("cpu")
            del self.lpips_fn
            self.lpips_fn = None
            torch.cuda.empty_cache()

    def optimize(
        self,
        init_gaussians: torch.Tensor,  # [T, N, 14]
        target_images: np.ndarray,  # [T, V, H, W, 3] float32 in [0, 1]
        target_alphas: np.ndarray,  # [T, V, H, W] float32 in [0, 1]
        azimuths: Sequence[float],
        front_view_idx: int = 0,
        confidence_weights: np.ndarray | None = None,  # [T, V, H, W] optional per-pixel weights
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Run differentiable 4DGS optimization -> (refined_gaussians [T, N, 14], metrics)."""
        if not self.cfg.enabled or self.cfg.num_iters <= 0:
            return init_gaussians, {}

        t0 = time.time()
        T, N, _ = init_gaussians.shape
        V = target_images.shape[1]
        H = W = self.cfg.render_size

        # Convert targets to GPU tensors [T, V, 3, H, W] and [T, V, 1, H, W]
        gt_rgb = torch.from_numpy(target_images).permute(0, 1, 4, 2, 3).float().to(self.device)
        gt_alp = torch.from_numpy(target_alphas).unsqueeze(2).float().to(self.device)
        if gt_rgb.shape[-1] != W or gt_rgb.shape[-2] != H:
            gt_rgb = F.interpolate(gt_rgb.reshape(T * V, 3, gt_rgb.shape[-2], gt_rgb.shape[-1]), (H, W), mode="bilinear", align_corners=False).reshape(T, V, 3, H, W)
            gt_alp = F.interpolate(gt_alp.reshape(T * V, 1, gt_alp.shape[-2], gt_alp.shape[-1]), (H, W), mode="bilinear", align_corners=False).reshape(T, V, 1, H, W)

        if confidence_weights is not None:
            conf = torch.from_numpy(confidence_weights).unsqueeze(2).float().to(self.device)
            if conf.shape[-1] != W or conf.shape[-2] != H:
                conf = F.interpolate(conf.reshape(T * V, 1, conf.shape[-2], conf.shape[-1]), (H, W), mode="bilinear", align_corners=False).reshape(T, V, 1, H, W)
        else:
            conf = torch.ones((T, V, 1, H, W), dtype=torch.float32, device=self.device)

        viewmats, Ks = build_gsplat_cameras(
            azimuths=azimuths,
            elevations=0.0,
            radius=self.renderer.cam_radius,
            fovy=self.renderer.fovy,
            image_size=H,
            device=self.device,
        )

        # Unconstrained parameterizations matching FeedForward4DGSModel activations
        # Ensure normal autograd-compatible tensors even if caller ran under inference_mode
        with torch.inference_mode(False):
            g0 = init_gaussians.detach().clone().float().to(self.device)
            p_pos = torch.nn.Parameter(g0[..., 0:3].clone())
            p_opa = torch.nn.Parameter(_inverse_sigmoid(g0[..., 3:4]).clone())
            p_scl = torch.nn.Parameter(_inverse_softplus(g0[..., 4:7] / 0.1).clone())
            p_rot = torch.nn.Parameter(g0[..., 7:11].clone())
            p_rgb = torch.nn.Parameter(_inverse_sigmoid(g0[..., 11:14]).clone())

            init_pos_ref = g0[..., 0:3].detach().clone()
            init_scl_ref = g0[..., 4:7].detach().clone()

        optimizer = torch.optim.Adam(
            [
                {"params": [p_pos], "lr": self.cfg.lr_pos},
                {"params": [p_opa], "lr": self.cfg.lr_opacity},
                {"params": [p_scl], "lr": self.cfg.lr_scale},
                {"params": [p_rot], "lr": self.cfg.lr_rot},
                {"params": [p_rgb], "lr": self.cfg.lr_rgb},
            ]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.cfg.num_iters, eta_min=1e-5
        )

        lpips_fn = self._get_lpips()

        # Per-view weights: stronger supervision on exact front input view
        view_weights = torch.full((V,), self.cfg.weight_novel_view, dtype=torch.float32, device=self.device)
        view_weights[front_view_idx] = self.cfg.weight_front_view
        view_weights = view_weights / view_weights.mean()

        def _assemble(t_idx: int) -> torch.Tensor:
            pos = p_pos[t_idx].clamp(-1.0, 1.0)
            opa = torch.sigmoid(p_opa[t_idx])
            scl = 0.1 * F.softplus(p_scl[t_idx])
            rot = F.normalize(p_rot[t_idx], dim=-1)
            rgb = torch.sigmoid(p_rgb[t_idx])
            return torch.cat([pos, opa, scl, rot, rgb], dim=-1)

        pbar = tqdm(range(self.cfg.num_iters), desc="[Stage 3c] Optimizing 4DGS")
        last_psnr_front = 0.0
        last_psnr_all = 0.0

        for it in pbar:
            optimizer.zero_grad()

            # Sample a mini-batch of consecutive frames each step for fast + temporally coupled grads
            batch_t = min(T, 5)
            if T <= batch_t:
                t_indices = list(range(T))
            else:
                start = int(torch.randint(0, T - batch_t + 1, (1,)).item())
                t_indices = list(range(start, start + batch_t))

            loss_photo = torch.tensor(0.0, device=self.device)
            loss_alpha = torch.tensor(0.0, device=self.device)
            loss_lpips_val = torch.tensor(0.0, device=self.device)
            mse_front_acc = 0.0
            mse_all_acc = 0.0

            for t_idx in t_indices:
                g_t = _assemble(t_idx)
                res = self.renderer.render_views(g_t, viewmats, Ks, image_size=H)
                pred_rgb = res["image"]  # [V, 3, H, W]
                pred_alp = res["alpha"]  # [V, 1, H, W]

                tgt_rgb = gt_rgb[t_idx]  # [V, 3, H, W]
                tgt_alp = gt_alp[t_idx]  # [V, 1, H, W]
                c_w = conf[t_idx]  # [V, 1, H, W]
                vw = view_weights.view(V, 1, 1, 1)

                l1 = (torch.abs(pred_rgb - tgt_rgb) * c_w * vw).mean()
                ssim = _ssim_loss(pred_rgb, tgt_rgb)
                loss_photo = loss_photo + (1.0 - self.cfg.weight_ssim) * l1 + self.cfg.weight_ssim * ssim
                loss_alpha = loss_alpha + (F.mse_loss(pred_alp, tgt_alp, reduction="none") * vw).mean()

                if lpips_fn is not None and (it % 2 == 0):
                    p256 = F.interpolate(pred_rgb * 2.0 - 1.0, (256, 256), mode="bilinear", align_corners=False)
                    t256 = F.interpolate(tgt_rgb * 2.0 - 1.0, (256, 256), mode="bilinear", align_corners=False)
                    loss_lpips_val = loss_lpips_val + (lpips_fn(p256, t256).view(V) * view_weights).mean()

                with torch.no_grad():
                    mse_front_acc += F.mse_loss(pred_rgb[front_view_idx], tgt_rgb[front_view_idx]).item()
                    mse_all_acc += F.mse_loss(pred_rgb, tgt_rgb).item()

            n_bt = float(len(t_indices))
            loss = loss_photo / n_bt + self.cfg.weight_alpha * (loss_alpha / n_bt)
            if lpips_fn is not None and (it % 2 == 0):
                loss = loss + self.cfg.weight_lpips * (loss_lpips_val / n_bt)

            # Temporal trajectory & attribute smoothness across adjacent frames in window
            if len(t_indices) > 1:
                t_slice = slice(t_indices[0], t_indices[-1] + 1)
                pos_w = p_pos[t_slice].clamp(-1.0, 1.0)
                opa_w = torch.sigmoid(p_opa[t_slice])
                scl_w = 0.1 * F.softplus(p_scl[t_slice])
                rgb_w = torch.sigmoid(p_rgb[t_slice])
                # Weight smoothness by opacity so invisible background Gaussians don't dominate
                vis = (0.5 * (opa_w[:-1] + opa_w[1:])).detach()
                l_tpos = (F.smooth_l1_loss(pos_w[1:], pos_w[:-1], beta=0.02, reduction="none") * vis).mean()
                l_tattr = (
                    (F.smooth_l1_loss(rgb_w[1:], rgb_w[:-1], beta=0.05, reduction="none") * vis).mean()
                    + (F.smooth_l1_loss(scl_w[1:], scl_w[:-1], beta=0.01, reduction="none") * vis).mean()
                    + F.smooth_l1_loss(opa_w[1:], opa_w[:-1], beta=0.05)
                )
                loss = loss + self.cfg.weight_temporal_pos * l_tpos + self.cfg.weight_temporal_attr * l_tattr

                # Second-order acceleration smoothness (zero for constant-velocity motion, suppresses flicker)
                if len(t_indices) >= 3 and self.cfg.weight_temporal_accel > 0:
                    vis2 = opa_w[1:-1].detach()
                    acc_pos = pos_w[2:] - 2.0 * pos_w[1:-1] + pos_w[:-2]
                    acc_rgb = rgb_w[2:] - 2.0 * rgb_w[1:-1] + rgb_w[:-2]
                    l_acc = (
                        (F.smooth_l1_loss(acc_pos, torch.zeros_like(acc_pos), beta=0.015, reduction="none") * vis2).mean()
                        + 0.5 * (F.smooth_l1_loss(acc_rgb, torch.zeros_like(acc_rgb), beta=0.03, reduction="none") * vis2).mean()
                    )
                    loss = loss + self.cfg.weight_temporal_accel * l_acc

                # Canonical albedo and scale consistency across time while 3D xyz/rot deform freely
                if T > 1 and (self.cfg.weight_canonical_rgb > 0 or self.cfg.weight_canonical_geom > 0):
                    vis_w = opa_w.detach()
                    if self.cfg.weight_canonical_rgb > 0:
                        rgb_canon = torch.sigmoid(p_rgb).mean(dim=0, keepdim=True).detach()
                        l_crgb = (F.smooth_l1_loss(rgb_w, rgb_canon.expand_as(rgb_w), beta=0.03, reduction="none") * vis_w).mean()
                        loss = loss + self.cfg.weight_canonical_rgb * l_crgb
                    if self.cfg.weight_canonical_geom > 0:
                        scl_canon = (0.1 * F.softplus(p_scl)).mean(dim=0, keepdim=True).detach()
                        opa_canon = torch.sigmoid(p_opa).mean(dim=0, keepdim=True).detach()
                        l_cgeom = (
                            (F.smooth_l1_loss(scl_w, scl_canon.expand_as(scl_w), beta=0.01, reduction="none") * vis_w).mean()
                            + F.smooth_l1_loss(opa_w, opa_canon.expand_as(opa_w), beta=0.05)
                        )
                        loss = loss + self.cfg.weight_canonical_geom * l_cgeom

            # Gentle geometry anchor to prevent unguided floaters
            if self.cfg.weight_init_anchor > 0:
                l_anch = (
                    F.mse_loss(p_pos.clamp(-1.0, 1.0), init_pos_ref)
                    + F.mse_loss(0.1 * F.softplus(p_scl), init_scl_ref)
                )
                loss = loss + self.cfg.weight_init_anchor * l_anch

            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_pos, p_opa, p_scl, p_rot, p_rgb], 1.0)
            optimizer.step()
            scheduler.step()

            last_psnr_front = -10.0 * np.log10(max(mse_front_acc / n_bt, 1e-8))
            last_psnr_all = -10.0 * np.log10(max(mse_all_acc / n_bt, 1e-8))
            if it % 20 == 0 or it == self.cfg.num_iters - 1:
                pbar.set_postfix(
                    loss=f"{loss.item():.4f}",
                    psnr_f=f"{last_psnr_front:.2f}",
                    psnr_all=f"{last_psnr_all:.2f}",
                )

        with torch.no_grad():
            final_gs = torch.stack([_assemble(t) for t in range(T)], dim=0)

        self.offload()
        dt = time.time() - t0
        print(
            f"[Stage 3c] 4DGS refinement done in {dt:.2f}s "
            f"(Front PSNR={last_psnr_front:.2f} dB, All-View PSNR={last_psnr_all:.2f} dB)"
        )
        return final_gs, {
            "refine_time_s": dt,
            "train_psnr_front": float(last_psnr_front),
            "train_psnr_all": float(last_psnr_all),
        }
