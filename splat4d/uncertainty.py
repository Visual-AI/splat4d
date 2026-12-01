"""Stage 3a: Multi-Cue Spatial-Temporal Inconsistency and Uncertainty Masking.

Combines four complementary inconsistency signals to localize unreliable regions in
coarse 4DGS multi-view renderings while preserving consistent regions and the front view:
  1. DINOv2 / multi-scale RGB perceptual feature residual
  2. Bidirectional optical-flow temporal warping error
  3. Cross-view geometric depth-reprojection disagreement
  4. Foreground alpha silhouette discrepancy and boundary uncertainty
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from splat4d.camera import build_gsplat_cameras
from splat4d.config import UncertaintyConfig


@dataclass
class UncertaintyResult:
    """Inconsistency scores and binary/soft masks for video inpainting."""

    # Continuous uncertainty score in [0, 1]: [T, V, H, W] float32
    score: np.ndarray
    # Binary inpainting mask (0 or 1): [T, V, H, W] float32
    binary_mask: np.ndarray
    # Feathered soft mask in [0, 1] for seamless blending: [T, V, H, W] float32
    soft_mask: np.ndarray
    # Breakdown of individual cue maps for diagnostics/visualization
    cues: Dict[str, np.ndarray]


class MultiCueUncertaintyEstimator:
    """Computes spatial-temporal inconsistency maps across multi-view rendered sequences."""

    def __init__(self, cfg: UncertaintyConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dino = None

    def _load_dino(self):
        if self.dino is not None or not self.cfg.use_dinov2:
            return
        try:
            from transformers import AutoModel

            self.dino = AutoModel.from_pretrained(self.cfg.dinov2_model).to(self.device).eval()
            print(f"[Uncertainty] Loaded DINOv2 ({self.cfg.dinov2_model}) for semantic inconsistency")
        except Exception as e:
            print(f"[Uncertainty] DINOv2 unavailable ({e}), using multi-scale gradient residual")
            self.dino = None

    def offload(self):
        if self.dino is not None:
            self.dino.to("cpu")
            del self.dino
            self.dino = None
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def _compute_perceptual_cue(
        self, rendered: np.ndarray, target_mv: np.ndarray
    ) -> np.ndarray:
        """DINOv2 dense patch cosine distance + multi-scale RGB residual: [T, V, H, W]."""
        T, V, H, W, _ = rendered.shape
        # Multi-scale RGB L1 residual
        rgb_diff = np.abs(rendered - target_mv).mean(axis=-1)  # [T, V, H, W]

        if self.dino is None:
            return rgb_diff.astype(np.float32)

        # DINOv2 patch feature cosine distance at 224x224 (16x16 patches for patch14)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        dino_err = np.zeros((T, V, H, W), dtype=np.float32)
        for v in range(V):
            r_t = torch.from_numpy(rendered[:, v]).permute(0, 3, 1, 2).float().to(self.device)
            m_t = torch.from_numpy(target_mv[:, v]).permute(0, 3, 1, 2).float().to(self.device)
            r_224 = (F.interpolate(r_t, (224, 224), mode="bilinear", align_corners=False) - mean) / std
            m_224 = (F.interpolate(m_t, (224, 224), mode="bilinear", align_corners=False) - mean) / std

            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                fr = self.dino(pixel_values=r_224).last_hidden_state[:, 1:, :]  # [T, 256, C]
                fm = self.dino(pixel_values=m_224).last_hidden_state[:, 1:, :]

            cos_dist = (1.0 - F.cosine_similarity(fr.float(), fm.float(), dim=-1)).clamp(0.0, 1.0)
            grid = int(round(cos_dist.shape[1] ** 0.5))
            cos_map = cos_dist.reshape(T, 1, grid, grid)
            cos_up = F.interpolate(cos_map, (H, W), mode="bilinear", align_corners=False).squeeze(1)
            dino_err[:, v] = cos_up.cpu().numpy()

        return (0.65 * dino_err + 0.35 * rgb_diff).astype(np.float32)

    @staticmethod
    def _compute_temporal_flow_cue(rendered: np.ndarray) -> np.ndarray:
        """Bidirectional optical-flow warping inconsistency + flicker detector: [T, V, H, W]."""
        T, V, H, W, _ = rendered.shape
        out = np.zeros((T, V, H, W), dtype=np.float32)
        if T <= 1:
            return out

        # Compute optical flow at 256x256 for speed and noise robustness
        flow_s = min(256, H)
        gx, gy = np.meshgrid(np.arange(flow_s, dtype=np.float32), np.arange(flow_s, dtype=np.float32))

        for v in range(V):
            grays = [
                cv2.cvtColor(
                    cv2.resize((rendered[t, v] * 255).clip(0, 255).astype(np.uint8), (flow_s, flow_s)),
                    cv2.COLOR_RGB2GRAY,
                )
                for t in range(T)
            ]
            rgbs = [
                cv2.resize(rendered[t, v], (flow_s, flow_s), interpolation=cv2.INTER_AREA)
                for t in range(T)
            ]

            for t in range(T):
                errs = []
                for nb in (t - 1, t + 1):
                    if 0 <= nb < T:
                        flow = cv2.calcOpticalFlowFarneback(
                            grays[t], grays[nb], None, 0.5, 3, 15, 3, 5, 1.2, 0
                        )
                        map_x = gx + flow[..., 0]
                        map_y = gy + flow[..., 1]
                        warped = cv2.remap(
                            rgbs[nb], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                        )
                        err = np.abs(rgbs[t] - warped).mean(axis=-1)
                        errs.append(err)
                mean_err = np.mean(errs, axis=0)
                out[t, v] = cv2.resize(mean_err, (W, H), interpolation=cv2.INTER_LINEAR)

        return out

    @staticmethod
    def _compute_multiview_geom_cue(
        rendered: np.ndarray,
        depths: Optional[np.ndarray],
        alphas: np.ndarray,
        azimuths: Sequence[float],
        cam_radius: float = 1.5,
        fovy: float = 49.1,
    ) -> np.ndarray:
        """Cross-view depth reprojection color/visibility consistency: [T, V, H, W]."""
        T, V, H, W, _ = rendered.shape
        out = np.zeros((T, V, H, W), dtype=np.float32)
        if depths is None or V < 2:
            return out

        # Evaluate at 128x128 for fast batched matrix projection
        S = min(128, H)
        viewmats, Ks = build_gsplat_cameras(
            azimuths=azimuths, elevations=0.0, radius=cam_radius, fovy=fovy, image_size=S, device="cpu"
        )
        c2ws = torch.inverse(viewmats)  # [V, 4, 4]
        K = Ks[0]  # [3, 3]
        fx, fy, cx, cy = K[0, 0].item(), K[1, 1].item(), K[0, 2].item(), K[1, 2].item()

        u, v_grid = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32))
        x_norm = (u - cx) / fx
        y_norm = (v_grid - cy) / fy

        # Sort views by azimuth to compare each view against its nearest angular neighbors
        order = np.argsort(azimuths)
        pos_in_order = {int(idx): i for i, idx in enumerate(order)}

        for t in range(T):
            imgs_s = [cv2.resize(rendered[t, vi], (S, S), interpolation=cv2.INTER_AREA) for vi in range(V)]
            deps_s = [cv2.resize(depths[t, vi], (S, S), interpolation=cv2.INTER_NEAREST) for vi in range(V)]
            alps_s = [cv2.resize(alphas[t, vi], (S, S), interpolation=cv2.INTER_LINEAR) for vi in range(V)]

            for vi in range(V):
                z = deps_s[vi]
                valid = (alps_s[vi] > 0.3) & (z > 0.1) & (z < 5.0)
                if valid.sum() < 10:
                    continue

                # Back-project view vi pixels into world 3D coordinates
                Xc = np.stack([x_norm * z, y_norm * z, z, np.ones_like(z)], axis=-1)  # [S, S, 4]
                c2w_i = c2ws[vi].numpy()
                Xw = Xc @ c2w_i.T  # [S, S, 4]

                o_pos = pos_in_order[vi]
                neighbors = [int(order[(o_pos - 1) % V]), int(order[(o_pos + 1) % V])]

                nb_errs = []
                for nj in neighbors:
                    if nj == vi:
                        continue
                    w2c_j = viewmats[nj].numpy()
                    Xj = Xw @ w2c_j.T  # [S, S, 4]
                    zj = Xj[..., 2]
                    uj = (Xj[..., 0] / np.maximum(zj, 1e-4)) * fx + cx
                    vj = (Xj[..., 1] / np.maximum(zj, 1e-4)) * fy + cy

                    in_bounds = valid & (zj > 0.1) & (uj >= 0) & (uj < S - 1) & (vj >= 0) & (vj < S - 1)
                    sampled_z = cv2.remap(
                        deps_s[nj], uj.astype(np.float32), vj.astype(np.float32), cv2.INTER_NEAREST
                    )
                    sampled_rgb = cv2.remap(
                        imgs_s[nj], uj.astype(np.float32), vj.astype(np.float32), cv2.INTER_LINEAR
                    )
                    # Only compare non-occluded points where depth roughly matches
                    visible = in_bounds & (np.abs(sampled_z - zj) < 0.15)
                    err = np.zeros((S, S), dtype=np.float32)
                    color_diff = np.abs(imgs_s[vi] - sampled_rgb).mean(axis=-1)
                    depth_diff = np.clip(np.abs(sampled_z - zj) * 2.0, 0.0, 1.0)
                    err[visible] = color_diff[visible]
                    # Also flag strong depth contradictions where projected point is in front of neighbor surface
                    conflict = in_bounds & ((sampled_z - zj) > 0.25) & (alps_s[nj] > 0.5)
                    err[conflict] = np.maximum(err[conflict], depth_diff[conflict] * 0.5)
                    nb_errs.append(err)

                if nb_errs:
                    out[t, vi] = cv2.resize(np.mean(nb_errs, axis=0), (W, H), interpolation=cv2.INTER_LINEAR)

        return out

    @staticmethod
    def _compute_silhouette_cue(
        rendered_alphas: np.ndarray, target_alphas: np.ndarray
    ) -> np.ndarray:
        """Alpha boundary & silhouette disagreement cue: [T, V, H, W]."""
        diff = np.abs(rendered_alphas - target_alphas)
        fuzziness = 4.0 * rendered_alphas * (1.0 - rendered_alphas)  # peaks at 0.5 alpha
        return np.clip(0.75 * diff + 0.25 * fuzziness, 0.0, 1.0).astype(np.float32)

    def estimate(
        self,
        rendered_images: np.ndarray,
        rendered_alphas: np.ndarray,
        target_images: np.ndarray,
        target_alphas: np.ndarray,
        azimuths: Sequence[float],
        rendered_depths: Optional[np.ndarray] = None,
        front_view_idx: int = 0,
        cam_radius: float = 1.5,
        fovy: float = 49.1,
    ) -> UncertaintyResult:
        """Compute multi-cue inconsistency score, binary mask, and soft mask."""
        T, V, H, W, _ = rendered_images.shape

        if not self.cfg.enabled:
            zeros = np.zeros((T, V, H, W), dtype=np.float32)
            return UncertaintyResult(score=zeros, binary_mask=zeros, soft_mask=zeros, cues={})

        self._load_dino()
        cue_perc = self._compute_perceptual_cue(rendered_images, target_images)
        cue_flow = self._compute_temporal_flow_cue(rendered_images)
        cue_geom = self._compute_multiview_geom_cue(
            rendered_images, rendered_depths, rendered_alphas, azimuths, cam_radius=cam_radius, fovy=fovy
        )
        cue_sil = self._compute_silhouette_cue(rendered_alphas, target_alphas)
        self.offload()

        # Normalize each cue robustly by its 98th percentile across foreground pixels
        fg_union = (rendered_alphas > 0.05) | (target_alphas > 0.05)

        def _norm(c: np.ndarray) -> np.ndarray:
            vals = c[fg_union] if fg_union.any() else c.reshape(-1)
            scale = float(np.percentile(vals, 98)) if vals.size > 0 else 1.0
            return np.clip(c / max(scale, 1e-4), 0.0, 1.0)

        n_perc = _norm(cue_perc)
        n_flow = _norm(cue_flow)
        n_geom = _norm(cue_geom)
        n_sil = _norm(cue_sil)

        score = (
            self.cfg.weight_perceptual * n_perc
            + self.cfg.weight_temporal_flow * n_flow
            + self.cfg.weight_multiview_geom * n_geom
            + self.cfg.weight_silhouette * n_sil
        )
        # Restrict uncertainty strictly to the dilated foreground region
        dil_fg = np.zeros_like(fg_union, dtype=np.float32)
        fg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        for t in range(T):
            for v in range(V):
                dil_fg[t, v] = cv2.dilate(fg_union[t, v].astype(np.uint8), fg_kernel).astype(np.float32)
        score = (score * dil_fg).astype(np.float32)

        # Build clean binary & feathered soft masks per frame and view
        binary_mask = np.zeros((T, V, H, W), dtype=np.float32)
        soft_mask = np.zeros((T, V, H, W), dtype=np.float32)
        k_dil = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.cfg.dilate_kernel, self.cfg.dilate_kernel)
        )

        for v in range(V):
            if self.cfg.protect_front_view and v == front_view_idx:
                continue
            for t in range(T):
                fg_t = dil_fg[t, v] > 0.5
                if fg_t.sum() < 20:
                    continue
                fg_scores = score[t, v][fg_t]
                thr = max(
                    float(np.percentile(fg_scores, self.cfg.mask_percentile)),
                    self.cfg.min_mask_threshold,
                )
                m = (score[t, v] >= thr).astype(np.uint8)
                # Morphological close + dilate to create clean inpaint holes
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_dil)
                m = cv2.dilate(m, k_dil)
                m = (m & (dil_fg[t, v] > 0.5).astype(np.uint8)).astype(np.float32)

                # Enforce max_mask_ratio cap so global 3D structure stays anchored
                ratio = m[fg_t].mean()
                if ratio > self.cfg.max_mask_ratio:
                    strict_thr = float(np.percentile(fg_scores, 100.0 * (1.0 - self.cfg.max_mask_ratio)))
                    m = ((score[t, v] >= strict_thr) & fg_t).astype(np.float32)

                binary_mask[t, v] = m
                if self.cfg.feather_sigma > 0:
                    sm = cv2.GaussianBlur(m, (0, 0), sigmaX=self.cfg.feather_sigma)
                    soft_mask[t, v] = np.clip(sm, 0.0, 1.0)
                else:
                    soft_mask[t, v] = m

        avg_fg_masked = float(binary_mask[:, 1:].sum() / max(dil_fg[:, 1:].sum(), 1.0)) if V > 1 else 0.0
        print(f"[Stage 3a] Uncertainty masks computed (avg novel-view fg masked: {avg_fg_masked * 100:.1f}%)")

        return UncertaintyResult(
            score=score,
            binary_mask=binary_mask,
            soft_mask=soft_mask,
            cues={
                "perceptual": n_perc,
                "temporal_flow": n_flow,
                "multiview_geom": n_geom,
                "silhouette": n_sil,
            },
        )
