"""Quantitative Evaluation Suite for 4D Generation.

Computes:
- LPIPS (VGG perceptual distance, lower is better)
- CLIP-S (CLIP image-to-image cosine similarity, higher is better)
- PSNR & SSIM (reconstruction fidelity, higher is better)
- FVD-F (Fréchet Video Distance across frames per view, lower is better)
- FVD-V (Fréchet Video Distance across views per frame, lower is better)
- Temporal Consistency (tLPIPS & Optical-Flow Warp Error, lower is better)
"""

from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from skimage.metrics import structural_similarity as compute_ssim


def _frechet_distance(feats_a: np.ndarray, feats_b: np.ndarray) -> float:
    """Compute Fréchet distance between two sets of feature vectors [N, D]."""
    if feats_a.shape[0] < 2 or feats_b.shape[0] < 2:
        diff = feats_a.mean(axis=0) - feats_b.mean(axis=0)
        return float(np.dot(diff, diff))

    mu1, mu2 = feats_a.mean(axis=0), feats_b.mean(axis=0)
    sigma1 = np.cov(feats_a, rowvar=False) + np.eye(feats_a.shape[1]) * 1e-6
    sigma2 = np.cov(feats_b, rowvar=False) + np.eye(feats_b.shape[1]) * 1e-6
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


class Splat4DEvaluator:
    """Evaluates generated 4D multi-view sequences against ground truth or self-consistency."""

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._lpips = None
        self._clip_model = None
        self._clip_preprocess = None
        self._video_net = None

    def _get_lpips(self):
        if self._lpips is None:
            import lpips

            self._lpips = lpips.LPIPS(net="vgg", verbose=False).to(self.device).eval()
        return self._lpips

    def _get_clip(self):
        if self._clip_model is None:
            import open_clip

            model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
            self._clip_model = model.to(self.device).eval()
        return self._clip_model

    def _get_video_net(self):
        """Pretrained 3D ResNet-18 video feature extractor for FVD-F / FVD-V."""
        if self._video_net is None:
            from torchvision.models.video import R3D_18_Weights, r3d_18

            net = r3d_18(weights=R3D_18_Weights.DEFAULT)
            net.fc = torch.nn.Identity()
            self._video_net = net.to(self.device).eval()
        return self._video_net

    @torch.inference_mode()
    def _extract_video_features(self, clips: np.ndarray) -> np.ndarray:
        """Extract 512-d video embeddings from clips [N, L, H, W, 3] in [0, 1]."""
        net = self._get_video_net()
        mean = torch.tensor([0.43216, 0.394666, 0.37645], device=self.device).view(1, 3, 1, 1, 1)
        std = torch.tensor([0.22803, 0.22145, 0.216989], device=self.device).view(1, 3, 1, 1, 1)

        feats = []
        for i in range(clips.shape[0]):
            clip = torch.from_numpy(clips[i]).permute(0, 3, 1, 2).float().to(self.device)  # [L, 3, H, W]
            clip = F.interpolate(clip, (112, 112), mode="bilinear", align_corners=False)
            clip = clip.permute(1, 0, 2, 3).unsqueeze(0)  # [1, 3, L, 112, 112]
            clip = (clip - mean) / std
            feat = net(clip)  # [1, 512]
            feats.append(feat.cpu().numpy())
        return np.concatenate(feats, axis=0)

    @torch.inference_mode()
    def compute_temporal_consistency(self, pred_mv: np.ndarray) -> Dict[str, float]:
        """Reference-free temporal stability metrics on [T, V, H, W, 3] float32 in [0, 1]."""
        T, V, H, W, _ = pred_mv.shape
        if T <= 1:
            return {"tLPIPS": 0.0, "warp_error": 0.0, "temporal_clip": 1.0}

        lpips_fn = self._get_lpips()
        clip_model = self._get_clip()
        c_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
        c_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)

        tlpips_vals = []
        tclip_vals = []
        warp_vals = []

        flow_s = min(256, H)
        gx, gy = np.meshgrid(np.arange(flow_s, dtype=np.float32), np.arange(flow_s, dtype=np.float32))

        for v in range(V):
            seq = torch.from_numpy(pred_mv[:, v]).permute(0, 3, 1, 2).float().to(self.device)
            seq256 = F.interpolate(seq, (256, 256), mode="bilinear", align_corners=False) * 2.0 - 1.0
            tlp = lpips_fn(seq256[:-1], seq256[1:]).mean().item()
            tlpips_vals.append(tlp)

            seq224 = (F.interpolate(seq, (224, 224), mode="bilinear", align_corners=False) - c_mean) / c_std
            c_feats = F.normalize(clip_model.encode_image(seq224).float(), dim=-1)
            tclip = (c_feats[:-1] * c_feats[1:]).sum(dim=-1).mean().item()
            tclip_vals.append(tclip)

            grays = [
                cv2.cvtColor(cv2.resize((pred_mv[t, v] * 255).clip(0, 255).astype(np.uint8), (flow_s, flow_s)), cv2.COLOR_RGB2GRAY)
                for t in range(T)
            ]
            rgbs = [cv2.resize(pred_mv[t, v], (flow_s, flow_s), interpolation=cv2.INTER_AREA) for t in range(T)]
            for t in range(T - 1):
                flow = cv2.calcOpticalFlowFarneback(grays[t], grays[t + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
                warped = cv2.remap(
                    rgbs[t + 1], gx + flow[..., 0], gy + flow[..., 1],
                    interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )
                warp_vals.append(float(np.abs(rgbs[t] - warped).mean()))

        return {
            "tLPIPS": float(np.mean(tlpips_vals)),
            "temporal_clip": float(np.mean(tclip_vals)),
            "warp_error": float(np.mean(warp_vals)),
        }

    @torch.inference_mode()
    def evaluate_against_gt(
        self,
        pred_mv: np.ndarray,  # [T, V, H, W, 3] float32 in [0, 1]
        gt_mv: np.ndarray,  # [T, V, H, W, 3] float32 in [0, 1]
        compute_fvd: bool = True,
    ) -> Dict[str, float]:
        """Full quantitative evaluation against ground-truth multi-view video."""
        T, V, H, W, _ = pred_mv.shape
        assert gt_mv.shape[:2] == (T, V), f"Shape mismatch: pred {pred_mv.shape} vs gt {gt_mv.shape}"

        if gt_mv.shape[2] != H or gt_mv.shape[3] != W:
            gt_resized = np.empty_like(pred_mv)
            for t in range(T):
                for v in range(V):
                    gt_resized[t, v] = cv2.resize(gt_mv[t, v], (W, H), interpolation=cv2.INTER_AREA)
            gt_mv = gt_resized

        lpips_fn = self._get_lpips()
        clip_model = self._get_clip()
        c_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
        c_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)

        psnrs, ssims, lpipss, clips = [], [], [], []
        for t in range(T):
            p_t = torch.from_numpy(pred_mv[t]).permute(0, 3, 1, 2).float().to(self.device)  # [V, 3, H, W]
            g_t = torch.from_numpy(gt_mv[t]).permute(0, 3, 1, 2).float().to(self.device)

            mse = F.mse_loss(p_t, g_t, reduction="none").mean(dim=(1, 2, 3))
            psnrs.extend((-10.0 * torch.log10(mse.clamp(min=1e-8))).cpu().tolist())

            p256 = F.interpolate(p_t, (256, 256), mode="bilinear", align_corners=False) * 2.0 - 1.0
            g256 = F.interpolate(g_t, (256, 256), mode="bilinear", align_corners=False) * 2.0 - 1.0
            lpipss.extend(lpips_fn(p256, g256).view(-1).cpu().tolist())

            p224 = (F.interpolate(p_t, (224, 224), mode="bilinear", align_corners=False) - c_mean) / c_std
            g224 = (F.interpolate(g_t, (224, 224), mode="bilinear", align_corners=False) - c_mean) / c_std
            fp = F.normalize(clip_model.encode_image(p224).float(), dim=-1)
            fg = F.normalize(clip_model.encode_image(g224).float(), dim=-1)
            clips.extend((fp * fg).sum(dim=-1).cpu().tolist())

            for v in range(V):
                ssims.append(float(compute_ssim(pred_mv[t, v], gt_mv[t, v], channel_axis=2, data_range=1.0)))

        metrics: Dict[str, float] = {
            "PSNR": float(np.mean(psnrs)),
            "SSIM": float(np.mean(ssims)),
            "LPIPS": float(np.mean(lpipss)),
            "CLIP_S": float(np.mean(clips)),
        }

        if compute_fvd and T >= 4 and V >= 2:
            # FVD-F: across frames for each view -> [V, T, H, W, 3]
            pred_f = np.transpose(pred_mv, (1, 0, 2, 3, 4))
            gt_f = np.transpose(gt_mv, (1, 0, 2, 3, 4))
            feats_pf = self._extract_video_features(pred_f)
            feats_gf = self._extract_video_features(gt_f)
            metrics["FVD_F"] = _frechet_distance(feats_pf, feats_gf)

            # FVD-V: across views for each frame -> [T, V, H, W, 3]
            feats_pv = self._extract_video_features(pred_mv)
            feats_gv = self._extract_video_features(gt_mv)
            metrics["FVD_V"] = _frechet_distance(feats_pv, feats_gv)

        metrics.update(self.compute_temporal_consistency(pred_mv))
        return metrics
