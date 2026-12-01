#!/usr/bin/env python3
"""CLI runner for Splat4D: Video-to-4D, Image-to-4D, Text-to-4D, and Text-Guided 4D Editing."""

from __future__ import annotations

import argparse
import os
import sys

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from splat4d.applications import (
    edit_multiview_video_with_text,
    generate_video_from_image,
    generate_video_from_text,
)
from splat4d.config import Splat4DConfig
from splat4d.pipeline import Splat4DPipeline, save_fixed_multiview_video, save_multiview_grid_png
from splat4d.refine_4dgs import FourDGSRefiner


def main():
    parser = argparse.ArgumentParser(description="Splat4D: Diffusion-Enhanced 4D Gaussian Splatting")
    parser.add_argument("--mode", type=str, default="video", choices=["video", "image", "text", "edit"])
    parser.add_argument("--input", type=str, default=None, help="Input video/frame-dir/image path")
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt (for text or edit mode)")
    parser.add_argument("--workspace", type=str, default="outputs/splat4d_demo")
    parser.add_argument("--cached_mv", type=str, default=None, help="Optional cached stage1_mv_cache.npz")

    # Key architectural choices & ablation switches
    parser.add_argument("--backbone", type=str, default="l4gm", choices=["l4gm", "lgm"])
    parser.add_argument("--mv_mode", type=str, default="canonical_medoid", choices=["canonical_medoid", "per_frame"])
    parser.add_argument("--num_keyframes", type=int, default=5)
    parser.add_argument("--dynamic_mv", action="store_true", help="Feed per-frame MV-Adapter views into L4GM instead of canonical anchor")
    parser.add_argument("--inpaint_backend", type=str, default="wan_vace", choices=["wan_vace", "temporal_sdedit", "none"])
    parser.add_argument("--max_frames", type=int, default=17)
    parser.add_argument("--mv_steps", type=int, default=30)
    parser.add_argument("--inpaint_steps", type=int, default=25)
    parser.add_argument("--refine_iters", type=int, default=140)
    parser.add_argument("--refine_rounds", type=int, default=1)
    parser.add_argument("--no_enhancer", action="store_true")
    parser.add_argument("--no_uncertainty_mask", action="store_true")
    parser.add_argument("--no_refine", action="store_true")
    parser.add_argument("--no_extra_views", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = Splat4DConfig(workspace=args.workspace)
    cfg.preprocess.max_frames = args.max_frames
    cfg.multiview.generation_mode = args.mv_mode
    cfg.multiview.num_canonical_keyframes = args.num_keyframes
    cfg.multiview.num_inference_steps = args.mv_steps
    cfg.multiview.seed = args.seed
    cfg.enhancer.enabled = not args.no_enhancer
    cfg.coarse.backbone = args.backbone
    cfg.coarse.use_dynamic_mv_views = args.dynamic_mv
    if args.prompt and args.mode == "video":
        cfg.multiview.prompt = args.prompt
    cfg.uncertainty.enabled = not args.no_uncertainty_mask
    cfg.inpaint.backend = args.inpaint_backend
    cfg.inpaint.num_inference_steps = args.inpaint_steps
    cfg.inpaint.seed = args.seed
    cfg.refine.enabled = not args.no_refine
    cfg.refine.num_iters = args.refine_iters
    cfg.refine.num_rounds = args.refine_rounds
    cfg.refine.use_extra_views = not args.no_extra_views

    os.makedirs(args.workspace, exist_ok=True)
    pipe = Splat4DPipeline(cfg)

    if args.mode == "text":
        assert args.prompt, "--prompt is required in text mode"
        vid_path = generate_video_from_text(
            args.prompt,
            os.path.join(args.workspace, "input_t2v.mp4"),
            num_frames=args.max_frames,
            seed=args.seed,
        )
        pipe.run_video_to_4d(vid_path, workspace=args.workspace)
    elif args.mode == "image":
        assert args.input, "--input image is required in image mode"
        vid_path = generate_video_from_image(
            args.input,
            os.path.join(args.workspace, "input_i2v.mp4"),
            num_frames=args.max_frames,
            seed=args.seed,
        )
        pipe.run_video_to_4d(vid_path, workspace=args.workspace)
    elif args.mode == "video":
        assert args.input or args.cached_mv, "--input or --cached_mv is required in video mode"
        pipe.run_video_to_4d(args.input or "", workspace=args.workspace, cached_mv_npz=args.cached_mv)
    elif args.mode == "edit":
        assert args.input and args.prompt, "--input video and --prompt are required in edit mode"
        base_out = pipe.run_video_to_4d(args.input, workspace=args.workspace, cached_mv_npz=args.cached_mv)
        render = base_out["final_render"]
        edited_imgs = edit_multiview_video_with_text(
            render["images"], render["alphas"], edit_prompt=args.prompt, seed=args.seed
        )
        azis = base_out["mv_sequence"].azimuths if cfg.refine.use_extra_views else (0, 90, 180, 270)
        refiner = FourDGSRefiner(cfg.refine, pipe.renderer, device=str(pipe.device))
        edited_gs, _ = refiner.optimize(
            base_out["gaussians"], edited_imgs, render["alphas"], azimuths=azis, front_view_idx=0
        )
        edited_render = pipe.renderer.render_sequence(edited_gs, azimuths=(0, 90, 180, 270))
        save_multiview_grid_png(edited_render["images"], os.path.join(args.workspace, "edited_4dgs.png"))
        save_fixed_multiview_video(edited_render["images"], os.path.join(args.workspace, "edited_4dgs_ortho.mp4"))
        pipe.renderer.render_turntable_video(edited_gs, os.path.join(args.workspace, "edited_4dgs_turntable.mp4"))
        print(f"[Splat4D Edit] Saved edited 4D results to {args.workspace}")


if __name__ == "__main__":
    main()
