"""Stage 3b: Uncertainty-Guided Video Inpainting and Consistency Refinement.

Supports three backends:
- `wan_vace`: Wan2.1-VACE-1.3B masked video inpainting with canonical reference-image anchoring.
- `temporal_sdedit`: Optical-flow temporal consistency restoration baseline without video diffusion.
- `none`: Passthrough without video refinement.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from splat4d.config import VideoInpaintConfig
from splat4d.preprocess import ForegroundSegmenter
from splat4d.uncertainty import UncertaintyResult


def _pad_to_wan_frames(T: int) -> int:
    """Wan2.1-VACE requires num_frames = 4k + 1 (e.g., 5, 9, 13, 17, 21, 25, 33)."""
    if T <= 1:
        return 5
    rem = (T - 1) % 4
    return T if rem == 0 else T + (4 - rem)


class VideoInpaintRefiner:
    """Refines multi-view rendered videos inside uncertain/inconsistent regions."""

    def __init__(
        self,
        cfg: VideoInpaintConfig,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.pipe = None

    def load_wan_vace(self):
        if self.pipe is not None:
            return
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline

        print(f"[Stage 3b] Loading Wan2.1-VACE ({self.cfg.wan_vace_repo})...")
        vae = AutoencoderKLWan.from_pretrained(
            self.cfg.wan_vace_repo, subfolder="vae", torch_dtype=torch.float32
        )
        pipe = WanVACEPipeline.from_pretrained(
            self.cfg.wan_vace_repo, vae=vae, torch_dtype=self.dtype
        )
        pipe.scheduler = UniPCMultistepScheduler.from_config(
            pipe.scheduler.config, flow_shift=3.0
        )
        pipe.to(self.device)
        self.pipe = pipe

    def offload(self):
        if self.pipe is not None:
            self.pipe.to("cpu")
            del self.pipe
            self.pipe = None
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def _inpaint_view_wan_vace(
        self,
        video_rgb: np.ndarray,  # [T, H, W, 3] float32 in [0, 1]
        binary_mask: np.ndarray,  # [T, H, W] float32 in {0, 1}
        soft_mask: np.ndarray,  # [T, H, W] float32 in [0, 1]
        reference_rgb: Optional[np.ndarray] = None,  # [H, W, 3] float32 in [0, 1]
        seed: int = 42,
    ) -> np.ndarray:
        """Run Wan2.1-VACE masked video inpainting on a single view's video sequence."""
        self.load_wan_vace()
        T, H, W, _ = video_rgb.shape
        T_wan = _pad_to_wan_frames(T)
        # Wan2.1 requires spatial dims divisible by 16
        vh = (self.cfg.inpaint_height // 16) * 16
        vw = (self.cfg.inpaint_width // 16) * 16

        vid_pils: List[Image.Image] = []
        mask_pils: List[Image.Image] = []

        for t in range(T_wan):
            idx = min(t, T - 1)
            img_u8 = (video_rgb[idx] * 255.0).clip(0, 255).astype(np.uint8)
            img_res = cv2.resize(img_u8, (vw, vh), interpolation=cv2.INTER_AREA)
            vid_pils.append(Image.fromarray(img_res))

            # Grayscale mask: 255 = inpaint region, 0 = preserve region
            m_u8 = (binary_mask[idx] * 255.0).clip(0, 255).astype(np.uint8)
            m_res = cv2.resize(m_u8, (vw, vh), interpolation=cv2.INTER_NEAREST)
            mask_pils.append(Image.fromarray(m_res, mode="L"))

        ref_pils = None
        if self.cfg.use_reference_anchor and reference_rgb is not None:
            ref_u8 = (reference_rgb * 255.0).clip(0, 255).astype(np.uint8)
            ref_res = cv2.resize(ref_u8, (vw, vh), interpolation=cv2.INTER_AREA)
            ref_pils = [Image.fromarray(ref_res)]

        gen = torch.Generator(device=self.device).manual_seed(seed)
        out = self.pipe(
            prompt=self.cfg.prompt,
            negative_prompt=self.cfg.negative_prompt,
            video=vid_pils,
            mask=mask_pils,
            reference_images=ref_pils,
            conditioning_scale=self.cfg.conditioning_scale,
            height=vh,
            width=vw,
            num_frames=T_wan,
            num_inference_steps=self.cfg.num_inference_steps,
            guidance_scale=self.cfg.guidance_scale,
            generator=gen,
            output_type="np",
        ).frames[0]  # [T_wan, vh, vw, 3] float32 in [0, 1]

        out = np.clip(out[:T], 0.0, 1.0).astype(np.float32)

        # Resize back to original HxW and composite with soft uncertainty mask
        refined = np.empty_like(video_rgb)
        for t in range(T):
            inp_t = cv2.resize(out[t], (W, H), interpolation=cv2.INTER_LANCZOS4)
            if self.cfg.soft_mask_composite:
                # Full inpaint inside uncertain regions + light 15% temporal video-prior polish elsewhere
                w_m = np.clip(soft_mask[t][..., None] * 0.85 + 0.15, 0.0, 1.0)
                refined[t] = w_m * inp_t + (1.0 - w_m) * video_rgb[t]
            else:
                refined[t] = inp_t

        return np.clip(refined, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _inpaint_view_temporal_sdedit(
        rendered_rgb: np.ndarray,  # [T, H, W, 3]
        target_mv_rgb: np.ndarray,  # [T, H, W, 3]
        soft_mask: np.ndarray,  # [T, H, W]
    ) -> np.ndarray:
        """Lightweight flow-guided temporal consistency restoration baseline (no diffusion)."""
        T, H, W, _ = rendered_rgb.shape
        # First fuse sharp MV-Adapter texture with rendered 3DGS geometry
        base = 0.55 * target_mv_rgb + 0.45 * rendered_rgb
        if T <= 1:
            return base.astype(np.float32)

        gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        grays = [cv2.cvtColor((base[t] * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for t in range(T)]

        refined = np.empty_like(base)
        for t in range(T):
            acc = base[t] * 0.5
            w_tot = 0.5
            for nb in (t - 1, t + 1):
                if 0 <= nb < T:
                    flow = cv2.calcOpticalFlowFarneback(grays[t], grays[nb], None, 0.5, 3, 15, 3, 5, 1.2, 0)
                    warped = cv2.remap(
                        base[nb], gx + flow[..., 0], gy + flow[..., 1],
                        interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                    )
                    acc = acc + 0.25 * warped
                    w_tot += 0.25
            smooth_t = acc / w_tot
            m = soft_mask[t][..., None]
            refined[t] = m * smooth_t + (1.0 - m) * base[t]

        return np.clip(refined, 0.0, 1.0).astype(np.float32)

    def refine(
        self,
        rendered_images: np.ndarray,  # [T, V, H, W, 3]
        target_mv_images: np.ndarray,  # [T, V, H, W, 3]
        target_mv_alphas: np.ndarray,  # [T, V, H, W]
        uncertainty: UncertaintyResult,
        front_view_idx: int = 0,
        segmenter: Optional[ForegroundSegmenter] = None,
        rendered_alphas: Optional[np.ndarray] = None,
        canonical_idx: int = 0,
        use_rendered_alpha_for_novel: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Refine multi-view sequences -> (refined_images [T,V,H,W,3], refined_alphas [T,V,H,W])."""
        T, V, H, W, _ = rendered_images.shape
        c_idx = max(0, min(T - 1, int(canonical_idx)))

        if not self.cfg.enabled or self.cfg.backend == "none":
            if use_rendered_alpha_for_novel and rendered_alphas is not None:
                # Preserve smooth coarse novel views and exact ground-truth front view
                out_imgs = rendered_images.copy()
                out_alps = rendered_alphas.copy()
                out_imgs[:, front_view_idx] = target_mv_images[:, front_view_idx]
                out_alps[:, front_view_idx] = target_mv_alphas[:, front_view_idx]
                return out_imgs, out_alps
            return target_mv_images.copy(), target_mv_alphas.copy()

        t0 = time.time()
        # Start from coarse 4DGS renderings for novel views and input frames for front view
        refined_images = rendered_images.copy()
        refined_images[:, front_view_idx] = target_mv_images[:, front_view_idx]
        if use_rendered_alpha_for_novel and rendered_alphas is not None:
            refined_alphas = rendered_alphas.copy()
            refined_alphas[:, front_view_idx] = target_mv_alphas[:, front_view_idx]
        else:
            refined_alphas = target_mv_alphas.copy()

        views_to_refine = [
            v for v in range(V) if not (self.cfg.refine_views_only_novel and v == front_view_idx)
        ]

        for v in tqdm(views_to_refine, desc=f"[Stage 3b] Video inpainting ({self.cfg.backend})"):
            mask_v = uncertainty.binary_mask[:, v]
            soft_v = uncertainty.soft_mask[:, v]

            # Anchor identity to the canonical medoid multi-view reference frame
            ref_img = target_mv_images[c_idx, v]

            if self.cfg.backend == "wan_vace":
                # Fallback to full-foreground mask when uncertainty masking is disabled
                if mask_v.max() < 0.05:
                    fg_src = rendered_alphas[:, v] if (use_rendered_alpha_for_novel and rendered_alphas is not None) else target_mv_alphas[:, v]
                    fg_m = (fg_src > 0.1).astype(np.float32)
                    mask_v = fg_m
                    soft_v = fg_m
                # Feed coarse-rendered video with uncertain regions masked and canonical reference anchored
                ref_v = self._inpaint_view_wan_vace(
                    video_rgb=rendered_images[:, v],
                    binary_mask=mask_v,
                    soft_mask=soft_v,
                    reference_rgb=ref_img,
                    seed=self.cfg.seed + v,
                )
            elif self.cfg.backend == "temporal_sdedit":
                ref_v = self._inpaint_view_temporal_sdedit(
                    rendered_rgb=rendered_images[:, v],
                    target_mv_rgb=rendered_images[:, v] if use_rendered_alpha_for_novel else target_mv_images[:, v],
                    soft_mask=soft_v,
                )
            else:
                ref_v = rendered_images[:, v] if use_rendered_alpha_for_novel else target_mv_images[:, v]

            # Clean white background compositing and updated alpha after video diffusion:
            # synchronize foreground alpha if inpainting removed floaters inside the mask
            if self.cfg.clean_bg_after_inpaint:
                for t in range(T):
                    dist_white = np.linalg.norm(1.0 - ref_v[t], axis=-1)
                    inpaint_fg = np.clip((dist_white - 0.03) / 0.06, 0.0, 1.0).astype(np.float32)
                    sm = soft_v[t]
                    new_a = refined_alphas[t, v] * (1.0 - sm) + np.minimum(refined_alphas[t, v], inpaint_fg) * sm
                    refined_alphas[t, v] = new_a
                    ref_v[t] = ref_v[t] * new_a[..., None] + 1.0 * (1.0 - new_a[..., None])

            refined_images[:, v] = np.clip(ref_v, 0.0, 1.0)

        self.offload()
        print(f"[Stage 3b] Refined {len(views_to_refine)} views via {self.cfg.backend} in {time.time() - t0:.2f}s")
        return refined_images, refined_alphas
