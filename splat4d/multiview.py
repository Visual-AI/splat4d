"""Stage 1a: Multi-View Image & Video Generation via MV-Adapter SDXL.

Generates 6 orthogonal/diagonal views (0, 45, 90, 180, 270, 315 deg) at 768x768 on
neutral gray conditioning, re-segments onto a clean white background, aligns foreground
scale and vertical center against the input view, and supports consensus medoid keyframe
selection for temporally stable multi-view conditioning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image
from tqdm import tqdm

from splat4d.camera import build_mvadapter_plucker_ortho
from splat4d.config import MultiViewConfig
from splat4d.preprocess import ForegroundSegmenter, PreprocessedVideo


@dataclass
class MultiViewSequence:
    """Generated multi-view video sequence and clean foreground masks."""

    # All generated views on pure white background: [T, V_all, H, W, 3] float32 in [0, 1]
    images: np.ndarray
    # Foreground alpha masks for every frame & view: [T, V_all, H, W] float32 in [0, 1]
    alphas: np.ndarray
    # Azimuth angles in degrees for each view index (matching LGM/L4GM orbit_camera convention)
    azimuths: Tuple[int, ...]
    # Indices of the 4 orthogonal views [0, 90, 180, 270] within V_all
    ortho_indices: Tuple[int, int, int, int]
    # Index of the cleanest consensus canonical keyframe (medoid)
    canonical_idx: int = 0
    # True when novel views are anchored to a single clean canonical medoid keyframe
    is_canonical_medoid: bool = False


def select_canonical_medoid_frame(
    images: np.ndarray,  # [K, V, H, W, 3]
    alphas: np.ndarray,  # [K, V, H, W]
    front_view_idx: int = 0,
    front_consistency_errs: Optional[np.ndarray] = None,
) -> int:
    """Unsupervised consensus medoid selector across K multi-view candidates.

    Selects the candidate minimizing mean pairwise novel-view RGB/alpha distance to all
    other candidates combined with front-view reconstruction fidelity.
    """
    K, V = images.shape[:2]
    if K <= 1:
        return 0

    novel_vs = [v for v in range(V) if v != front_view_idx]
    S = 96
    # Downsample novel views for fast pairwise consensus scoring
    feats_rgb = np.zeros((K, len(novel_vs), S, S, 3), dtype=np.float32)
    feats_alp = np.zeros((K, len(novel_vs), S, S), dtype=np.float32)
    for k in range(K):
        for j, v in enumerate(novel_vs):
            feats_rgb[k, j] = cv2.resize(images[k, v], (S, S), interpolation=cv2.INTER_AREA)
            feats_alp[k, j] = cv2.resize(alphas[k, v], (S, S), interpolation=cv2.INTER_LINEAR)

    # Pairwise distance matrix [K, K]
    dist = np.zeros((K, K), dtype=np.float32)
    for i in range(K):
        for j in range(i + 1, K):
            rgb_d = float(np.abs(feats_rgb[i] - feats_rgb[j]).mean())
            alp_d = float(np.abs(feats_alp[i] - feats_alp[j]).mean())
            d = rgb_d + 0.5 * alp_d
            dist[i, j] = d
            dist[j, i] = d

    medoid_scores = dist.sum(axis=1) / max(K - 1, 1)
    if front_consistency_errs is not None and len(front_consistency_errs) == K:
        # Normalize both terms to comparable scale
        m_std = max(float(medoid_scores.std()), 1e-4)
        f_std = max(float(front_consistency_errs.std()), 1e-4)
        total = (medoid_scores - medoid_scores.mean()) / m_std + 0.35 * (
            front_consistency_errs - front_consistency_errs.mean()
        ) / f_std
    else:
        total = medoid_scores

    best_k = int(np.argmin(total))
    print(
        f"[MultiView] Canonical medoid selector picked candidate {best_k}/{K - 1} "
        f"(medoid_dist={medoid_scores[best_k]:.4f} vs worst={medoid_scores.max():.4f})"
    )
    return best_k


class MultiViewGenerator:
    """MV-Adapter SDXL multi-view video generator with cross-frame noise sharing."""

    def __init__(self, cfg: MultiViewConfig, device: str = "cuda", dtype: torch.dtype = torch.float16):
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.pipe = None

    def load(self):
        if self.pipe is not None:
            return
        from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline
        from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler

        num_views = len(self.cfg.azimuth_deg)
        print(
            f"[MultiView] Loading MV-Adapter SDXL ({self.cfg.base_model} + {self.cfg.adapter_path}, "
            f"{num_views} views @ {self.cfg.height}x{self.cfg.width})..."
        )
        vae = AutoencoderKL.from_pretrained(self.cfg.vae_model, torch_dtype=self.dtype)
        pipe = MVAdapterI2MVSDXLPipeline.from_pretrained(
            self.cfg.base_model, vae=vae, torch_dtype=self.dtype
        )
        pipe.scheduler = ShiftSNRScheduler.from_scheduler(
            pipe.scheduler, shift_mode="interpolated", shift_scale=8.0
        )
        pipe.init_custom_adapter(num_views=num_views)
        pipe.load_custom_adapter(self.cfg.adapter_path, weight_name=self.cfg.adapter_weight)
        pipe.to(device=self.device, dtype=self.dtype)
        pipe.cond_encoder.to(device=self.device, dtype=self.dtype)
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        self.pipe = pipe

    def offload(self):
        if self.pipe is not None:
            self.pipe.to("cpu")
            if hasattr(self.pipe, "cond_encoder"):
                self.pipe.cond_encoder.to("cpu")
            del self.pipe
            self.pipe = None
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def generate(
        self,
        preproc: PreprocessedVideo,
        output_size: int = 512,
        segmenter: Optional[ForegroundSegmenter] = None,
    ) -> MultiViewSequence:
        self.load()

        T = preproc.rgb_white.shape[0]
        azimuths = tuple(int(a) for a in self.cfg.azimuth_deg)
        num_views = len(azimuths)

        # Find indices of the 4 canonical orthogonal views [0, 90, 180, 270]
        ortho_indices = tuple(azimuths.index(a) for a in (0, 90, 180, 270))

        control_images = build_mvadapter_plucker_ortho(
            azimuth_deg=azimuths,
            elevation_deg=0.0,
            distance=1.8,
            image_size=self.cfg.width,
            device=self.device,
        )

        # Pre-generate shared initial latents for strong cross-frame temporal consistency
        shared_latents = None
        if self.cfg.share_noise_across_frames:
            gen = torch.Generator(device=self.device).manual_seed(self.cfg.seed)
            vae_scale = self.pipe.vae_scale_factor
            lat_shape = (
                num_views,
                self.pipe.unet.config.in_channels,
                self.cfg.height // vae_scale,
                self.cfg.width // vae_scale,
            )
            shared_latents = torch.randn(lat_shape, generator=gen, device=self.device, dtype=self.dtype)

        # Choose which frames to run MV-Adapter on:
        # - 'canonical_medoid': K evenly spaced keyframes with consensus medoid selection
        # - 'per_frame': all T frames
        is_canon_mode = self.cfg.generation_mode == "canonical_medoid"
        if is_canon_mode:
            K = max(1, min(T, self.cfg.num_canonical_keyframes))
            gen_frame_indices = sorted(set(np.linspace(0, T - 1, K).round().astype(int).tolist()))
        else:
            gen_frame_indices = list(range(T))
        K_gen = len(gen_frame_indices)

        raw_mv_frames: List[List[Image.Image]] = []
        desc = (
            f"[Stage 1a] MV-Adapter canonical keyframes ({K_gen}/{T})"
            if is_canon_mode
            else "[Stage 1a] MV-Adapter multi-view generation"
        )
        for k_i, t in enumerate(tqdm(gen_frame_indices, desc=desc)):
            ref_pil = Image.fromarray(preproc.rgb_gray_mv[t])
            call_kwargs = dict(
                prompt=self.cfg.prompt,
                height=self.cfg.height,
                width=self.cfg.width,
                num_inference_steps=self.cfg.num_inference_steps,
                guidance_scale=self.cfg.guidance_scale,
                num_images_per_prompt=num_views,
                control_image=control_images,
                control_conditioning_scale=1.0,
                reference_image=ref_pil,
                reference_conditioning_scale=self.cfg.reference_conditioning_scale,
                negative_prompt=self.cfg.negative_prompt,
            )
            if shared_latents is not None:
                call_kwargs["latents"] = shared_latents.clone()
            else:
                call_kwargs["generator"] = torch.Generator(device=self.device).manual_seed(
                    self.cfg.seed + t
                )
            imgs = self.pipe(**call_kwargs).images
            raw_mv_frames.append(imgs)

        # Offload MV-Adapter before running BiRefNet cleaning to keep VRAM super clean
        self.offload()

        # Re-segment novel views onto clean white background & align scale with input
        own_seg = False
        if self.cfg.clean_novel_bg and segmenter is None:
            segmenter = ForegroundSegmenter(backend="birefnet", device=str(self.device))
            own_seg = True

        # Measure per-keyframe (scale, vertical_center) alignment from MV-Adapter's view-0
        # against the preprocessed input frame t, together with front-view fidelity score
        default_ratio = (1.0 - 2.0 * 0.15) / (1.0 - 2.0 * 0.05)
        kf_scale = np.full(K_gen, default_ratio, dtype=np.float32)
        kf_cy_ref = np.full(K_gen, 0.5, dtype=np.float32)
        kf_cy_mv = np.full(K_gen, 0.5, dtype=np.float32)
        kf_front_err = np.zeros(K_gen, dtype=np.float32)

        def _paste_aligned(rgb_v: np.ndarray, alpha_v: np.ndarray, s_val: float, cy_r: float, cy_m: float):
            inner_sz = max(16, min(output_size, int(round(output_size * s_val))))
            pad_x = (output_size - inner_sz) // 2
            pad_y = int(round(cy_r * output_size - cy_m * inner_sz))
            rgb_small = cv2.resize(rgb_v, (inner_sz, inner_sz), interpolation=cv2.INTER_AREA)
            alp_small = cv2.resize(alpha_v, (inner_sz, inner_sz), interpolation=cv2.INTER_LINEAR)
            canvas_rgb = np.ones((output_size, output_size, 3), dtype=np.float32)
            canvas_alp = np.zeros((output_size, output_size), dtype=np.float32)
            dst_y0, dst_y1 = max(0, pad_y), min(output_size, pad_y + inner_sz)
            src_y0 = dst_y0 - pad_y
            src_y1 = src_y0 + (dst_y1 - dst_y0)
            dst_x0, dst_x1 = max(0, pad_x), min(output_size, pad_x + inner_sz)
            src_x0 = dst_x0 - pad_x
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            if dst_y1 > dst_y0 and dst_x1 > dst_x0:
                r_patch = rgb_small[src_y0:src_y1, src_x0:src_x1]
                a_patch = alp_small[src_y0:src_y1, src_x0:src_x1]
                a3 = a_patch[..., None]
                canvas_rgb[dst_y0:dst_y1, dst_x0:dst_x1] = r_patch * a3 + 1.0 * (1.0 - a3)
                canvas_alp[dst_y0:dst_y1, dst_x0:dst_x1] = a_patch
            return canvas_rgb, canvas_alp

        for k_i, t in enumerate(gen_frame_indices):
            try:
                ref_a = preproc.alpha[t]
                ys_ref = np.where(ref_a > 0.25)[0]
                if len(ys_ref) > 10:
                    h_ref = (ys_ref.max() - ys_ref.min() + 1) / float(ref_a.shape[0])
                    cy_ref = 0.5 * (ys_ref.min() + ys_ref.max()) / float(ref_a.shape[0])
                else:
                    h_ref, cy_ref = 0.70, 0.50

                pil_mv0 = raw_mv_frames[k_i][ortho_indices[0]]
                rgb_mv0 = np.array(pil_mv0.convert("RGB"), dtype=np.float32) / 255.0
                mv0_a = (
                    segmenter.predict_alpha(pil_mv0)
                    if (self.cfg.clean_novel_bg and segmenter is not None)
                    else (np.linalg.norm(rgb_mv0 - 0.5, axis=-1) > 0.06).astype(np.float32)
                )
                ys_mv = np.where(mv0_a > 0.25)[0]
                if len(ys_mv) > 10:
                    h_mv = (ys_mv.max() - ys_mv.min() + 1) / float(mv0_a.shape[0])
                    cy_mv = 0.5 * (ys_mv.min() + ys_mv.max()) / float(mv0_a.shape[0])
                else:
                    h_mv, cy_mv = 0.90, 0.50

                kf_scale[k_i] = float(np.clip(h_ref / max(h_mv, 0.1), 0.55, 0.98))
                kf_cy_ref[k_i] = float(cy_ref)
                kf_cy_mv[k_i] = float(cy_mv)

                # Measure how faithfully MV-Adapter reconstructed the front input view
                c_rgb0, c_alp0 = _paste_aligned(rgb_mv0, mv0_a, kf_scale[k_i], cy_ref, cy_mv)
                ref_rgb_s = cv2.resize(preproc.rgb_white[t], (output_size, output_size), interpolation=cv2.INTER_AREA)
                ref_alp_s = cv2.resize(ref_a, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
                kf_front_err[k_i] = float(
                    np.abs(c_rgb0 - ref_rgb_s).mean() + 0.5 * np.abs(c_alp0 - ref_alp_s).mean()
                )
            except Exception:
                pass

        print(
            f"[MultiView] Auto-matched scale ratio: "
            f"mean={kf_scale.mean():.3f} (min={kf_scale.min():.3f}, max={kf_scale.max():.3f})"
        )

        # Build aligned tensors for all K_gen generated keyframes
        kf_images = np.ones((K_gen, num_views, output_size, output_size, 3), dtype=np.float32)
        kf_alphas = np.zeros((K_gen, num_views, output_size, output_size), dtype=np.float32)

        for k_i, t in enumerate(tqdm(gen_frame_indices, desc="[Stage 1a] Matting & aligning novel views")):
            for v in range(num_views):
                if v == ortho_indices[0] and self.cfg.anchor_front_view:
                    img_f = preproc.rgb_white[t]
                    alp_f = preproc.alpha[t]
                    if img_f.shape[0] != output_size:
                        img_f = cv2.resize(img_f, (output_size, output_size), interpolation=cv2.INTER_AREA)
                        alp_f = cv2.resize(alp_f, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
                    kf_images[k_i, v] = img_f
                    kf_alphas[k_i, v] = alp_f
                    continue

                pil_v = raw_mv_frames[k_i][v]
                rgb_v = np.array(pil_v.convert("RGB"), dtype=np.float32) / 255.0
                if self.cfg.clean_novel_bg and segmenter is not None:
                    alpha_v = segmenter.predict_alpha(pil_v)
                else:
                    dist = np.linalg.norm(rgb_v - 0.5, axis=-1)
                    alpha_v = np.clip((dist - 0.04) / 0.06, 0.0, 1.0).astype(np.float32)

                c_rgb, c_alp = _paste_aligned(rgb_v, alpha_v, float(kf_scale[k_i]), float(kf_cy_ref[k_i]), float(kf_cy_mv[k_i]))
                kf_images[k_i, v] = c_rgb
                kf_alphas[k_i, v] = c_alp

        # Select the consensus medoid keyframe across candidates
        best_k = select_canonical_medoid_frame(
            kf_images, kf_alphas, front_view_idx=ortho_indices[0], front_consistency_errs=kf_front_err
        )
        canonical_idx = int(gen_frame_indices[best_k])

        if is_canon_mode:
            mv_images = np.ones((T, num_views, output_size, output_size, 3), dtype=np.float32)
            mv_alphas = np.zeros((T, num_views, output_size, output_size), dtype=np.float32)
            for t in range(T):
                img_f = preproc.rgb_white[t]
                alp_f = preproc.alpha[t]
                if img_f.shape[0] != output_size:
                    img_f = cv2.resize(img_f, (output_size, output_size), interpolation=cv2.INTER_AREA)
                    alp_f = cv2.resize(alp_f, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
                mv_images[t, ortho_indices[0]] = img_f
                mv_alphas[t, ortho_indices[0]] = alp_f
                for v in range(num_views):
                    if v == ortho_indices[0]:
                        continue
                    mv_images[t, v] = kf_images[best_k, v]
                    mv_alphas[t, v] = kf_alphas[best_k, v]
        else:
            mv_images = kf_images
            mv_alphas = kf_alphas

        if own_seg and segmenter is not None:
            segmenter.offload()

        return MultiViewSequence(
            images=mv_images,
            alphas=mv_alphas,
            azimuths=azimuths,
            ortho_indices=ortho_indices,
            canonical_idx=canonical_idx,
            is_canonical_medoid=is_canon_mode,
        )
