"""End-to-End Splat4D Pipeline Orchestrator.

Connects all stages cleanly with full diagnostic artifact saving:
  Stage 0  : Temporally-consistent foreground extraction (BiRefNet + global union bbox)
  Stage 1a : Multi-view video generation (MV-Adapter SDXL + cross-frame noise sharing)
  Stage 1b : Multi-view image enhancement (Real-ESRGAN 4x-UltraSharp, alpha-preserving)
  Stage 2  : Feed-forward coarse 4DGS prediction (L4GM / LGM Asymmetric U-Net)
  Stage 3  : Spatial-Temporal Consistency Refinement Loop (K rounds):
             3a. Multi-cue inconsistency / uncertainty masking (DINOv2 + flow + depth + alpha)
             3b. Masked video inpainting refinement (Wan2.1-VACE-1.3B + frame-0 reference anchor)
             3c. Differentiable 4DGS optimization feedback loop (gsplat L1+SSIM+LPIPS+Alpha+Temporal)
  Exports  : 4D Gaussian tensor (.pt), per-frame 3DGS .ply files, 4-view fixed MP4, 360 turntable MP4,
             and visual comparison grids (MV-Adapter vs Coarse 4DGS vs Uncertainty vs Inpainted vs Final 4DGS).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from typing import Dict, Optional, Tuple

import cv2
import imageio
import numpy as np
import torch
from PIL import Image

from splat4d.coarse_4dgs import Coarse4DGSPredictor
from splat4d.config import Splat4DConfig
from splat4d.enhancer import MultiViewEnhancer
from splat4d.eval_metrics import Splat4DEvaluator
from splat4d.models.renderer import GaussianRenderer
from splat4d.multiview import MultiViewGenerator, MultiViewSequence, select_canonical_medoid_frame
from splat4d.preprocess import ForegroundSegmenter, PreprocessedVideo, preprocess_video
from splat4d.refine_4dgs import FourDGSRefiner
from splat4d.uncertainty import MultiCueUncertaintyEstimator, UncertaintyResult
from splat4d.video_inpaint import VideoInpaintRefiner


def _to_u8(arr: np.ndarray) -> np.ndarray:
    return (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)


def save_multiview_grid_png(
    mv_images: np.ndarray,
    path: str,
    frame_indices: Optional[list[int]] = None,
    tile_size: int = 256,
) -> None:
    """Save a [len(frame_indices) rows x V cols] PNG contact sheet for visual inspection."""
    T, V = mv_images.shape[:2]
    if frame_indices is None:
        frame_indices = sorted(set(np.linspace(0, T - 1, min(4, T)).round().astype(int).tolist()))

    rows = []
    for t in frame_indices:
        cols = [
            cv2.resize(_to_u8(mv_images[t, v]), (tile_size, tile_size), interpolation=cv2.INTER_AREA)
            for v in range(V)
        ]
        rows.append(np.concatenate(cols, axis=1))
    grid = np.concatenate(rows, axis=0)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray(grid).save(path)


def save_uncertainty_grid_png(
    rendered: np.ndarray,
    unc: UncertaintyResult,
    path: str,
    frame_indices: Optional[list[int]] = None,
    tile_size: int = 256,
) -> None:
    """Visualize rendered views overlaid with uncertainty heatmap (top) and binary mask (bottom)."""
    T, V = rendered.shape[:2]
    if frame_indices is None:
        frame_indices = sorted(set(np.linspace(0, T - 1, min(3, T)).round().astype(int).tolist()))

    rows = []
    for t in frame_indices:
        heat_cols, mask_cols = [], []
        for v in range(V):
            img_u8 = cv2.resize(_to_u8(rendered[t, v]), (tile_size, tile_size))
            sc_u8 = cv2.resize(_to_u8(unc.score[t, v]), (tile_size, tile_size))
            heat = cv2.applyColorMap(sc_u8, cv2.COLORMAP_JET)[..., ::-1]
            overlay = (0.55 * img_u8 + 0.45 * heat).clip(0, 255).astype(np.uint8)
            heat_cols.append(overlay)

            m_u8 = cv2.resize(_to_u8(unc.binary_mask[t, v]), (tile_size, tile_size))
            mask_rgb = np.stack([m_u8, m_u8, m_u8], axis=-1)
            mask_cols.append(mask_rgb)
        rows.append(np.concatenate(heat_cols, axis=1))
        rows.append(np.concatenate(mask_cols, axis=1))

    grid = np.concatenate(rows, axis=0)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    Image.fromarray(grid).save(path)


def save_fixed_multiview_video(mv_images: np.ndarray, path: str, fps: int = 12) -> None:
    """Save horizontal side-by-side multi-view video [T, H, V*W, 3]."""
    T, V = mv_images.shape[:2]
    frames = []
    for t in range(T):
        row = np.concatenate([_to_u8(mv_images[t, v]) for v in range(V)], axis=1)
        frames.append(row)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    imageio.mimwrite(path, frames, fps=fps)


class Splat4DPipeline:
    """Unified Splat4D Video-to-4D (and Image/Text/Edit-to-4D) generation pipeline."""

    def __init__(self, cfg: Splat4DConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        if cfg.dtype == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            self.dtype = torch.bfloat16
        elif cfg.dtype == "fp16" and torch.cuda.is_available():
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32

        self.renderer = GaussianRenderer(
            output_size=cfg.coarse.output_size,
            fovy=cfg.coarse.fovy,
            znear=cfg.coarse.znear,
            zfar=cfg.coarse.zfar,
            cam_radius=cfg.coarse.cam_radius,
            device=str(self.device),
        )

    def run_video_to_4d(
        self,
        video_path: str,
        workspace: Optional[str] = None,
        cached_mv_npz: Optional[str] = None,
    ) -> Dict[str, object]:
        """Run the full Splat4D pipeline from a monocular video (or frame directory).

        If `cached_mv_npz` is provided (or saved in workspace), Stage 0+1 can be reused
        across fast ablations of Stage 2 & Stage 3!
        """
        t_start = time.time()
        ws = workspace or self.cfg.workspace
        os.makedirs(ws, exist_ok=True)
        with open(os.path.join(ws, "config.json"), "w") as f:
            json.dump(asdict(self.cfg), f, indent=2)

        # ---- Stage 0 & Stage 1: Foreground Extraction + MV-Adapter + Enhancer ----
        if cached_mv_npz is not None and os.path.exists(cached_mv_npz):
            print(f"[Splat4D] Loading cached Stage 0+1 multi-view sequence from {cached_mv_npz}")
            data = np.load(cached_mv_npz)
            imgs_c = data["images"]
            alps_c = data["alphas"]
            azis_c = tuple(int(x) for x in data["azimuths"])
            ortho_c = tuple(int(x) for x in data["ortho_indices"])
            if "canonical_idx" in data:
                c_idx = int(data["canonical_idx"])
            else:
                # Backward-compatible auto-medoid selection on older full-sequence caches
                c_idx = select_canonical_medoid_frame(imgs_c, alps_c, front_view_idx=ortho_c[0])
            is_canon = bool(data["is_canonical_medoid"]) if "is_canonical_medoid" in data else False
            mv_enh = MultiViewSequence(
                images=imgs_c,
                alphas=alps_c,
                azimuths=azis_c,
                ortho_indices=ortho_c,
                canonical_idx=c_idx,
                is_canonical_medoid=is_canon,
            )
            fps = float(data["fps"])
        else:
            segmenter = ForegroundSegmenter(
                backend=self.cfg.preprocess.segmenter,
                birefnet_repo=self.cfg.preprocess.birefnet_repo,
                device=str(self.device),
            )
            preproc: PreprocessedVideo = preprocess_video(
                video_path, self.cfg.preprocess, device=str(self.device), segmenter=segmenter
            )
            fps = preproc.fps

            mv_gen = MultiViewGenerator(
                self.cfg.multiview, device=str(self.device), dtype=torch.float16
            )
            mv_raw = mv_gen.generate(
                preproc, output_size=self.cfg.preprocess.target_size, segmenter=segmenter
            )
            segmenter.offload()

            if self.cfg.save_intermediate:
                save_multiview_grid_png(mv_raw.images, os.path.join(ws, "stage1a_mv_raw.png"))

            enhancer = MultiViewEnhancer(self.cfg.enhancer, device=str(self.device))
            mv_enh = enhancer.enhance(mv_raw)
            if self.cfg.save_intermediate:
                save_multiview_grid_png(mv_enh.images, os.path.join(ws, "stage1b_mv_enhanced.png"))
                save_fixed_multiview_video(
                    mv_enh.images[:, list(mv_enh.ortho_indices)],
                    os.path.join(ws, "stage1b_mv_ortho.mp4"),
                    fps=int(round(fps)),
                )

            # Cache Stage 1 output for Stage 2/3 reuse and ablation runs
            np.savez_compressed(
                os.path.join(ws, "stage1_mv_cache.npz"),
                images=mv_enh.images,
                alphas=mv_enh.alphas,
                azimuths=np.array(mv_enh.azimuths, dtype=np.int32),
                ortho_indices=np.array(mv_enh.ortho_indices, dtype=np.int32),
                canonical_idx=np.array(mv_enh.canonical_idx, dtype=np.int32),
                is_canonical_medoid=np.array(mv_enh.is_canonical_medoid, dtype=np.bool_),
                fps=np.array(fps, dtype=np.float32),
            )

        # ---- Stage 2: Feed-Forward Coarse 4D Gaussian Prediction ----
        coarse_pred = Coarse4DGSPredictor(self.cfg.coarse, device=str(self.device), dtype=self.dtype)
        gaussians_coarse = coarse_pred.predict(mv_enh)  # [T, N, 14]
        coarse_pred.offload()

        # Choose views for rendering/refinement (all 6 MV-Adapter views or 4 orthogonal views)
        if self.cfg.refine.use_extra_views and len(mv_enh.azimuths) > 4:
            use_view_indices = list(range(len(mv_enh.azimuths)))
        else:
            use_view_indices = list(mv_enh.ortho_indices)

        use_azimuths = [mv_enh.azimuths[i] for i in use_view_indices]
        front_idx = use_view_indices.index(mv_enh.ortho_indices[0])
        target_mv_imgs = mv_enh.images[:, use_view_indices]
        target_mv_alps = mv_enh.alphas[:, use_view_indices]

        coarse_render = self.renderer.render_sequence(
            gaussians_coarse,
            azimuths=use_azimuths,
            image_size=self.cfg.refine.render_size,
            return_depth=True,
        )
        if self.cfg.save_intermediate:
            ortho_local = [use_azimuths.index(a) for a in (0, 90, 180, 270)]
            save_multiview_grid_png(
                coarse_render["images"][:, ortho_local],
                os.path.join(ws, "stage2_coarse_4dgs.png"),
            )
            save_fixed_multiview_video(
                coarse_render["images"][:, ortho_local],
                os.path.join(ws, "stage2_coarse_ortho.mp4"),
                fps=int(round(fps)),
            )
            self.renderer.render_turntable_video(
                gaussians_coarse,
                os.path.join(ws, "stage2_coarse_turntable.mp4"),
                fps=self.cfg.render_fps,
            )

        # ---- Stage 3: Spatial-Temporal Consistency Refinement Loop ----
        gaussians_curr = gaussians_coarse
        curr_render = coarse_render
        unc_estimator = MultiCueUncertaintyEstimator(self.cfg.uncertainty, device=str(self.device))
        video_refiner = VideoInpaintRefiner(self.cfg.inpaint, device=str(self.device), dtype=self.dtype)
        gs_refiner = FourDGSRefiner(self.cfg.refine, self.renderer, device=str(self.device))

        refine_metrics: Dict[str, float] = {}
        num_rounds = self.cfg.refine.num_rounds if self.cfg.refine.enabled else 0

        canonical_mode = (self.cfg.coarse.backbone == "l4gm" and not self.cfg.coarse.use_dynamic_mv_views) or mv_enh.is_canonical_medoid
        c_idx = max(0, min(target_mv_imgs.shape[0] - 1, int(mv_enh.canonical_idx)))

        for r in range(num_rounds):
            print(f"\n[Stage 3] === Refinement Round {r + 1}/{num_rounds} ===")
            if canonical_mode:
                # Drive uncertainty on t != c_idx from temporal flow, cross-view depth
                # geometry, and alpha boundaries, plus direct perceptual residual at c_idx and front view
                unc_tgt_imgs = curr_render["images"].copy()
                unc_tgt_alps = curr_render["alphas"].copy()
                unc_tgt_imgs[c_idx] = target_mv_imgs[c_idx]
                unc_tgt_alps[c_idx] = target_mv_alps[c_idx]
                unc_tgt_imgs[:, front_idx] = target_mv_imgs[:, front_idx]
                unc_tgt_alps[:, front_idx] = target_mv_alps[:, front_idx]
            else:
                unc_tgt_imgs = target_mv_imgs
                unc_tgt_alps = target_mv_alps

            unc = unc_estimator.estimate(
                rendered_images=curr_render["images"],
                rendered_alphas=curr_render["alphas"],
                target_images=unc_tgt_imgs,
                target_alphas=unc_tgt_alps,
                azimuths=use_azimuths,
                rendered_depths=curr_render.get("depths"),
                front_view_idx=front_idx,
                cam_radius=self.cfg.coarse.cam_radius,
                fovy=self.cfg.coarse.fovy,
            )
            if self.cfg.save_intermediate:
                ortho_local = [use_azimuths.index(a) for a in (0, 90, 180, 270)]
                unc_ortho = UncertaintyResult(
                    score=unc.score[:, ortho_local],
                    binary_mask=unc.binary_mask[:, ortho_local],
                    soft_mask=unc.soft_mask[:, ortho_local],
                    cues={},
                )
                save_uncertainty_grid_png(
                    curr_render["images"][:, ortho_local],
                    unc_ortho,
                    os.path.join(ws, f"stage3a_uncertainty_r{r + 1}.png"),
                )

            refined_imgs, refined_alps = video_refiner.refine(
                rendered_images=curr_render["images"],
                target_mv_images=target_mv_imgs,
                target_mv_alphas=target_mv_alps,
                uncertainty=unc,
                front_view_idx=front_idx,
                rendered_alphas=curr_render["alphas"],
                canonical_idx=c_idx,
                use_rendered_alpha_for_novel=canonical_mode,
            )
            # Anchor canonical keyframe c_idx with enhanced multi-view textures so canonical
            # appearance regularization propagates detail consistently across frames
            if canonical_mode and self.cfg.refine.canonical_frame_boost > 0:
                refined_imgs[c_idx] = 0.65 * target_mv_imgs[c_idx] + 0.35 * refined_imgs[c_idx]
                refined_imgs[c_idx, front_idx] = target_mv_imgs[c_idx, front_idx]
            if self.cfg.save_intermediate:
                ortho_local = [use_azimuths.index(a) for a in (0, 90, 180, 270)]
                save_multiview_grid_png(
                    refined_imgs[:, ortho_local],
                    os.path.join(ws, f"stage3b_inpainted_r{r + 1}.png"),
                )
                save_fixed_multiview_video(
                    refined_imgs[:, ortho_local],
                    os.path.join(ws, f"stage3b_inpainted_ortho_r{r + 1}.mp4"),
                    fps=int(round(fps)),
                )

            # Downweight residual high-uncertainty border pixels slightly during GS fitting
            conf_w = np.clip(1.0 - 0.35 * unc.score, 0.5, 1.0).astype(np.float32)
            conf_w[:, front_idx] = 1.0

            gaussians_curr, r_metrics = gs_refiner.optimize(
                init_gaussians=gaussians_curr,
                target_images=refined_imgs,
                target_alphas=refined_alps,
                azimuths=use_azimuths,
                front_view_idx=front_idx,
                confidence_weights=conf_w,
            )
            refine_metrics.update({f"r{r + 1}_{k}": v for k, v in r_metrics.items()})

            curr_render = self.renderer.render_sequence(
                gaussians_curr,
                azimuths=use_azimuths,
                image_size=self.cfg.refine.render_size,
                return_depth=(r + 1 < num_rounds),
            )

        # ---- Export Final 4DGS Assets & Videos ----
        ortho_local = [use_azimuths.index(a) for a in (0, 90, 180, 270)]
        final_ortho_imgs = curr_render["images"][:, ortho_local]
        coarse_ortho_imgs = coarse_render["images"][:, ortho_local]

        save_multiview_grid_png(final_ortho_imgs, os.path.join(ws, "stage3c_final_4dgs.png"))
        save_fixed_multiview_video(
            final_ortho_imgs, os.path.join(ws, "final_4dgs_ortho.mp4"), fps=int(round(fps))
        )
        self.renderer.render_turntable_video(
            gaussians_curr,
            os.path.join(ws, "final_4dgs_turntable.mp4"),
            fps=self.cfg.render_fps,
        )

        # Save packed 4DGS tensor
        torch.save(gaussians_curr.detach().cpu(), os.path.join(ws, "gaussians_4d.pt"))

        if self.cfg.save_plys:
            ply_dir = os.path.join(ws, "plys")
            os.makedirs(ply_dir, exist_ok=True)
            for t in range(gaussians_curr.shape[0]):
                self.renderer.save_ply(
                    gaussians_curr[t],
                    os.path.join(ply_dir, f"frame_{t:04d}.ply"),
                    opacity_threshold=self.cfg.coarse.opacity_prune_threshold,
                )

        # Self-consistency + front-view reconstruction metrics
        evaluator = Splat4DEvaluator(device=str(self.device))
        coarse_tc = evaluator.compute_temporal_consistency(coarse_ortho_imgs)
        final_tc = evaluator.compute_temporal_consistency(final_ortho_imgs)
        coarse_front = evaluator.evaluate_against_gt(
            coarse_ortho_imgs[:, 0:1], target_mv_imgs[:, front_idx : front_idx + 1], compute_fvd=False
        )
        final_front = evaluator.evaluate_against_gt(
            final_ortho_imgs[:, 0:1], target_mv_imgs[:, front_idx : front_idx + 1], compute_fvd=False
        )

        summary = {
            "total_time_s": round(time.time() - t_start, 2),
            "num_frames": int(gaussians_curr.shape[0]),
            "num_gaussians_per_frame": int(gaussians_curr.shape[1]),
            "coarse_front_metrics": coarse_front,
            "final_front_metrics": final_front,
            "coarse_temporal": coarse_tc,
            "final_temporal": final_tc,
            "refine_metrics": refine_metrics,
        }
        with open(os.path.join(ws, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\n[Splat4D] Finished in {summary['total_time_s']}s! Outputs saved to: {ws}")
        print(
            f"  Front-view PSNR: {coarse_front['PSNR']:.2f} dB (coarse) -> {final_front['PSNR']:.2f} dB (final)"
        )
        print(
            f"  Front-view LPIPS: {coarse_front['LPIPS']:.4f} (coarse) -> {final_front['LPIPS']:.4f} (final)"
        )
        print(
            f"  Temporal WarpErr: {coarse_tc['warp_error']:.5f} (coarse) -> {final_tc['warp_error']:.5f} (final)"
        )
        return {
            "gaussians": gaussians_curr,
            "coarse_render": coarse_render,
            "final_render": curr_render,
            "mv_sequence": mv_enh,
            "summary": summary,
        }
