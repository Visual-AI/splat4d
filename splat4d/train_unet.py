"""Stage 4: Generalizable 3D/4D Gaussian Field Predictor Fine-Tuning.

Fine-tunes the Asymmetric U-Net (LGM or L4GM) on multi-view datasets with:
- AdamW (lr=4e-4, weight_decay=0.05, betas=(0.9, 0.95)), cosine annealing, grad clip 1.0
- MSE (RGB + Alpha) at 512x512 + LPIPS at 256x256
- Grid distortion and orbital camera jitter augmentation
- Support for both full fine-tuning and PEFT LoRA fine-tuning
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from splat4d.camera import build_gsplat_cameras, build_lgm_plucker_rays, orbit_camera
from splat4d.config import Coarse4DGSConfig
from splat4d.models.gaussian_model import FeedForward4DGSModel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class TrainUNetConfig:
    """Training hyperparameters for Asymmetric U-Net fine-tuning."""

    data_root: str = "data/multiview_train"
    output_dir: str = "outputs/unet_finetuned"
    backbone: str = "lgm"  # 'lgm' or 'l4gm'
    resume: Optional[str] = None
    use_lora: bool = False
    lora_rank: int = 16
    epochs: int = 10
    batch_size: int = 2
    lr: float = 4e-4
    weight_decay: float = 0.05
    lambda_lpips: float = 1.0
    grad_clip: float = 1.0
    prob_grid_distortion: float = 0.5
    prob_cam_jitter: float = 0.5
    input_size: int = 256
    output_size: int = 512
    num_workers: int = 4
    mixed_precision: str = "bf16"


def apply_grid_distortion(images: torch.Tensor, strength: float = 0.35) -> torch.Tensor:
    """Differentiable random grid distortion augmentation."""
    B, C, H, W = images.shape
    num_steps = int(np.random.randint(8, 17))
    grid_steps = torch.linspace(-1.0, 1.0, num_steps)
    grids = []
    for _ in range(B):
        xs_steps = torch.linspace(0.0, 1.0, num_steps)
        xs_steps = (xs_steps + strength * (torch.rand_like(xs_steps) - 0.5) / (num_steps - 1)).clamp(0, 1)
        xs_idx = (xs_steps * W).long()
        xs_idx[0], xs_idx[-1] = 0, W
        xs = torch.cat(
            [torch.linspace(grid_steps[i], grid_steps[i + 1], max(1, int(xs_idx[i + 1] - xs_idx[i]))) for i in range(num_steps - 1)]
        )[:W]
        if len(xs) < W:
            xs = F.pad(xs, (0, W - len(xs)), value=1.0)

        ys_steps = torch.linspace(0.0, 1.0, num_steps)
        ys_steps = (ys_steps + strength * (torch.rand_like(ys_steps) - 0.5) / (num_steps - 1)).clamp(0, 1)
        ys_idx = (ys_steps * H).long()
        ys_idx[0], ys_idx[-1] = 0, H
        ys = torch.cat(
            [torch.linspace(grid_steps[i], grid_steps[i + 1], max(1, int(ys_idx[i + 1] - ys_idx[i]))) for i in range(num_steps - 1)]
        )[:H]
        if len(ys) < H:
            ys = F.pad(ys, (0, H - len(ys)), value=1.0)

        gx, gy = torch.meshgrid(xs, ys, indexing="xy")
        grids.append(torch.stack([gx, gy], dim=-1))

    grid = torch.stack(grids, dim=0).to(images.device, dtype=images.dtype)
    return F.grid_sample(images, grid, align_corners=False)


class MultiViewPairDataset(Dataset):
    """Dataset of (MV-Adapter/Refined 4 orthogonal input views -> GT orthogonal/novel views).

    Expected directory structure per sample folder under `data_root`:
      sample_xxxx/
        in_000.png, in_090.png, in_180.png, in_270.png   (input MV-Adapter+Enhanced views, RGBA or RGB)
        gt_000.png, gt_090.png, gt_180.png, gt_270.png   (GT target views, RGBA or RGB; falls back to in_*)
    """

    def __init__(self, data_root: str, input_size: int = 256, output_size: int = 512):
        self.input_size = input_size
        self.output_size = output_size
        self.samples: List[str] = sorted(
            [d for d in glob.glob(os.path.join(data_root, "*")) if os.path.isdir(d)]
        )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _load_rgba(path: str, size: int) -> Tuple[np.ndarray, np.ndarray]:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(path)
        if img.ndim == 3 and img.shape[2] == 4:
            rgb = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            alp = img[..., 3].astype(np.float32) / 255.0
            rgb = rgb * alp[..., None] + 1.0 * (1.0 - alp[..., None])
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            # Estimate white-bg alpha
            alp = (np.linalg.norm(1.0 - rgb, axis=-1) > 0.03).astype(np.float32)
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        alp = cv2.resize(alp, (size, size), interpolation=cv2.INTER_LINEAR)
        return rgb, alp

    def __getitem__(self, idx: int):
        folder = self.samples[idx]
        azis = [0, 90, 180, 270]
        in_rgbs, gt_rgbs, gt_alps = [], [], []
        for a in azis:
            in_p = os.path.join(folder, f"in_{a:03d}.png")
            gt_p = os.path.join(folder, f"gt_{a:03d}.png")
            if not os.path.exists(gt_p):
                gt_p = in_p
            irgb, _ = self._load_rgba(in_p, self.input_size)
            grgb, galp = self._load_rgba(gt_p, self.output_size)
            in_rgbs.append(irgb)
            gt_rgbs.append(grgb)
            gt_alps.append(galp)

        return {
            "in_rgb": torch.from_numpy(np.stack(in_rgbs)).permute(0, 3, 1, 2).float(),  # [4, 3, Hin, Win]
            "gt_rgb": torch.from_numpy(np.stack(gt_rgbs)).permute(0, 3, 1, 2).float(),  # [4, 3, Hout, Wout]
            "gt_alp": torch.from_numpy(np.stack(gt_alps)).unsqueeze(1).float(),  # [4, 1, Hout, Wout]
        }


def inject_lora_into_unet(model: nn.Module, rank: int = 16) -> nn.Module:
    """Wrap attention QKV/proj layers in PEFT LoRA for low-overfit domain adaptation."""
    from peft import LoraConfig, get_peft_model

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank,
        target_modules=["qkv", "proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model.unet = get_peft_model(model.unet, lora_cfg)
    model.unet.print_trainable_parameters()
    return model


def train_gaussian_unet(cfg: TrainUNetConfig, device: str = "cuda") -> str:
    """Fine-tune the Asymmetric U-Net predictor and save a safetensors checkpoint."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.output_dir, exist_ok=True)

    dataset = MultiViewPairDataset(cfg.data_root, cfg.input_size, cfg.output_size)
    if len(dataset) == 0:
        raise ValueError(f"No training samples found in {cfg.data_root}")

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=len(dataset) >= cfg.batch_size,
    )

    coarse_cfg = Coarse4DGSConfig(
        backbone=cfg.backbone,
        checkpoint_path=cfg.resume,
        input_size=cfg.input_size,
        output_size=cfg.output_size,
    )
    model = FeedForward4DGSModel(coarse_cfg, device=str(dev))
    model.load_pretrained()
    if cfg.use_lora:
        model = inject_lora_into_unet(model, rank=cfg.lora_rank)
    model = model.to(dev).train()

    import lpips

    lpips_fn = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval() if cfg.lambda_lpips > 0 else None
    if lpips_fn is not None:
        lpips_fn.requires_grad_(False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95)
    )
    total_steps = max(1, cfg.epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    rays_base = model.prepare_default_rays(dev)  # [4, 6, Hin, Win]
    viewmats, Ks = build_gsplat_cameras(
        azimuths=(0.0, 90.0, 180.0, 270.0),
        elevations=0.0,
        radius=coarse_cfg.cam_radius,
        fovy=coarse_cfg.fovy,
        image_size=cfg.output_size,
        device=dev,
    )

    amp_dtype = torch.bfloat16 if cfg.mixed_precision == "bf16" else torch.float16
    use_amp = dev.type == "cuda" and cfg.mixed_precision in ("bf16", "fp16")

    for epoch in range(cfg.epochs):
        total_loss = 0.0
        total_psnr = 0.0
        pbar = tqdm(loader, desc=f"[Stage 4 Train] Epoch {epoch + 1}/{cfg.epochs}")
        for batch in pbar:
            in_rgb = batch["in_rgb"].to(dev)  # [B, 4, 3, Hin, Win]
            gt_rgb = batch["gt_rgb"].to(dev)  # [B, 4, 3, Hout, Wout]
            gt_alp = batch["gt_alp"].to(dev)  # [B, 4, 1, Hout, Wout]
            B = in_rgb.shape[0]

            # Random grid distortion on novel input views
            if np.random.rand() < cfg.prob_grid_distortion:
                in_rgb[:, 1:] = apply_grid_distortion(
                    in_rgb[:, 1:].reshape(B * 3, 3, cfg.input_size, cfg.input_size)
                ).reshape(B, 3, 3, cfg.input_size, cfg.input_size)

            # Random azimuth/elevation jitter on input ray embeddings
            if np.random.rand() < cfg.prob_cam_jitter:
                d_el = float(np.random.uniform(-3.0, 3.0))
                d_az = float(np.random.uniform(-5.0, 5.0))
                rays = build_lgm_plucker_rays(
                    azimuths=(0.0, 90.0 + d_az, 180.0 + d_az, 270.0 + d_az),
                    elevation=d_el,
                    radius=coarse_cfg.cam_radius,
                    image_size=cfg.input_size,
                    fovy=coarse_cfg.fovy,
                    device=dev,
                )
            else:
                rays = rays_base

            in_norm = TF.normalize(
                in_rgb.reshape(B * 4, 3, cfg.input_size, cfg.input_size), IMAGENET_MEAN, IMAGENET_STD
            ).reshape(B, 4, 3, cfg.input_size, cfg.input_size)
            rays_b = rays.unsqueeze(0).expand(B, -1, -1, -1, -1)
            feat = torch.cat([in_norm, rays_b], dim=2)  # [B, 4, 9, Hin, Win]

            optimizer.zero_grad()
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                gs = model.forward_gaussians(feat, num_frames=1)  # [B, N, 14]

            # Render in float32 via gsplat
            loss_mse = torch.tensor(0.0, device=dev)
            loss_lp = torch.tensor(0.0, device=dev)
            psnr_b = 0.0
            for b in range(B):
                res = model.gs.render_views(gs[b], viewmats, Ks, image_size=cfg.output_size)
                pred_rgb = res["image"]  # [4, 3, Hout, Wout]
                pred_alp = res["alpha"]  # [4, 1, Hout, Wout]
                loss_mse = loss_mse + F.mse_loss(pred_rgb, gt_rgb[b]) + F.mse_loss(pred_alp, gt_alp[b])
                if lpips_fn is not None:
                    p256 = F.interpolate(pred_rgb * 2.0 - 1.0, (256, 256), mode="bilinear", align_corners=False)
                    g256 = F.interpolate(gt_rgb[b] * 2.0 - 1.0, (256, 256), mode="bilinear", align_corners=False)
                    loss_lp = loss_lp + lpips_fn(p256, g256).mean()
                with torch.no_grad():
                    psnr_b += -10.0 * np.log10(max(F.mse_loss(pred_rgb, gt_rgb[b]).item(), 1e-8))

            loss = loss_mse / B + cfg.lambda_lpips * (loss_lp / B)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            total_psnr += psnr_b / B
            pbar.set_postfix(loss=f"{loss.item():.4f}", psnr=f"{psnr_b / B:.2f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        print(
            f"[Stage 4 Train] Epoch {epoch + 1}: avg_loss={total_loss / len(loader):.4f}, "
            f"avg_psnr={total_psnr / len(loader):.2f} dB"
        )

    out_path = os.path.join(cfg.output_dir, f"splat4d_{cfg.backbone}_finetuned.safetensors")
    if cfg.use_lora:
        model.unet = model.unet.merge_and_unload()
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, out_path)
    print(f"[Stage 4 Train] Saved fine-tuned checkpoint to {out_path}")
    return out_path
