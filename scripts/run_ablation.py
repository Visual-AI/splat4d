#!/usr/bin/env python3
"""Run systematic ablation and benchmark evaluation for Splat4D.

Compares pipeline variants on the same cached Stage 1 multi-view sequence:
  1. full_wan_vace      : Full Splat4D (canonical-medoid L4GM + uncertainty mask + Wan2.1-VACE + 4DGS loop)
  2. coarse_l4gm        : Feed-forward L4GM only (no Stage 3 refinement)
  3. coarse_lgm         : Feed-forward LGM only (no temporal attention, no Stage 3)
  4. refine_wo_inpaint  : Stage 3 4DGS optimization without video inpainting
  5. refine_sdedit      : Stage 3 with optical-flow temporal restoration baseline
  6. wo_mask_wan_vace   : Wan2.1-VACE without uncertainty masking (full-foreground mask)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from splat4d.config import Splat4DConfig
from splat4d.eval_metrics import Splat4DEvaluator
from splat4d.pipeline import Splat4DPipeline


def load_consistent4d_gt(
    gt_dir: str, num_frames: int, target_size: int = 512
) -> Optional[np.ndarray]:
    """Load Consistent4D test_dataset multi-view GT if available.

    Consistent4D test_dataset stores eval_0..eval_3 (azimuths 0, 90, 180, 270 or 4 views)
    with RGBA PNGs per frame.
    """
    if not gt_dir or not os.path.isdir(gt_dir):
        return None
    view_dirs = sorted(glob.glob(os.path.join(gt_dir, "eval_*")))
    if not view_dirs:
        return None

    def _nat_key(p: str):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(p))]

    V = len(view_dirs)
    per_view = []
    for vd in view_dirs:
        imgs = sorted(glob.glob(os.path.join(vd, "*.png")), key=_nat_key)
        if not imgs:
            return None
        indices = np.linspace(0, len(imgs) - 1, num_frames).round().astype(int)
        frames = []
        for idx in indices:
            raw = cv2.imread(imgs[idx], cv2.IMREAD_UNCHANGED)
            if raw.ndim == 3 and raw.shape[2] == 4:
                rgb = cv2.cvtColor(raw[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                alp = raw[..., 3:4].astype(np.float32) / 255.0
                rgb = rgb * alp + 1.0 * (1.0 - alp)
            else:
                rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)
            frames.append(rgb)
        per_view.append(np.stack(frames, axis=0))  # [T, H, W, 3]

    return np.transpose(np.stack(per_view, axis=0), (1, 0, 2, 3, 4))  # [T, V, H, W, 3]


def main():
    parser = argparse.ArgumentParser(description="Splat4D Ablation & Benchmark Suite")
    parser.add_argument("--input", type=str, required=True, help="Input video or frame dir")
    parser.add_argument("--gt_dir", type=str, default=None, help="Optional Consistent4D GT dir")
    parser.add_argument("--cached_mv", type=str, default=None, help="Optional precomputed stage1_mv_cache.npz")
    parser.add_argument("--out_dir", type=str, default="outputs/ablation_run")
    parser.add_argument("--max_frames", type=int, default=17)
    parser.add_argument("--refine_iters", type=int, default=140)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    evaluator = Splat4DEvaluator(device="cuda")

    # Optional input-view front frame for zero-GT-leakage camera scale calibration on Consistent4D
    input_front0 = None
    if args.gt_dir and os.path.isdir(args.input):
        def _nk(p):
            return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(p))]
        in_imgs = sorted(glob.glob(os.path.join(args.input, "*.png")), key=_nk)
        if in_imgs:
            raw = cv2.imread(in_imgs[0], cv2.IMREAD_UNCHANGED)
            if raw.ndim == 3 and raw.shape[2] == 4:
                rgb = cv2.cvtColor(raw[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                a = raw[..., 3:4].astype(np.float32) / 255.0
                input_front0 = cv2.resize(rgb * a + (1.0 - a), (512, 512), interpolation=cv2.INTER_AREA)

    # Run full_wan_vace first to generate and cache the Stage 0 + Stage 1 multi-view sequence
    variants = [
        ("full_wan_vace", dict(backbone="l4gm", refine=True, inpaint="wan_vace", mask=True)),
        ("coarse_l4gm", dict(backbone="l4gm", refine=False, inpaint="none", mask=False)),
        ("coarse_lgm", dict(backbone="lgm", refine=False, inpaint="none", mask=False)),
        ("refine_wo_inpaint", dict(backbone="l4gm", refine=True, inpaint="none", mask=False)),
        ("refine_sdedit", dict(backbone="l4gm", refine=True, inpaint="temporal_sdedit", mask=True)),
        ("wo_mask_wan_vace", dict(backbone="l4gm", refine=True, inpaint="wan_vace", mask=False)),
    ]

    cached_mv_path = args.cached_mv or os.path.join(args.out_dir, "full_wan_vace", "stage1_mv_cache.npz")
    all_results: Dict[str, dict] = {}

    for name, opts in variants:
        ws = os.path.join(args.out_dir, name)
        cfg = Splat4DConfig(workspace=ws, save_plys=(name == "full_wan_vace"))
        cfg.preprocess.max_frames = args.max_frames
        cfg.coarse.backbone = opts["backbone"]
        cfg.refine.enabled = opts["refine"]
        cfg.refine.num_iters = args.refine_iters
        cfg.inpaint.backend = opts["inpaint"]
        cfg.inpaint.enabled = opts["inpaint"] != "none"
        cfg.uncertainty.enabled = opts["mask"]

        pipe = Splat4DPipeline(cfg)
        use_cache = cached_mv_path if os.path.exists(cached_mv_path) else None
        out = pipe.run_video_to_4d(args.input, workspace=ws, cached_mv_npz=use_cache)

        row = {
            "time_s": out["summary"]["total_time_s"],
            "front_PSNR": out["summary"]["final_front_metrics"]["PSNR"],
            "front_SSIM": out["summary"]["final_front_metrics"]["SSIM"],
            "front_LPIPS": out["summary"]["final_front_metrics"]["LPIPS"],
            "front_CLIP_S": out["summary"]["final_front_metrics"]["CLIP_S"],
            "tLPIPS": out["summary"]["final_temporal"]["tLPIPS"],
            "temporal_clip": out["summary"]["final_temporal"]["temporal_clip"],
            "warp_error": out["summary"]["final_temporal"]["warp_error"],
        }

        if args.gt_dir:
            gt_mv = load_consistent4d_gt(args.gt_dir, out["gaussians"].shape[0])
            if gt_mv is not None:
                # Consistent4D readme.txt: eval_0..eval_3 are at azimuths -75, 15, 105, 195 deg
                azis = [-75.0, 15.0, 105.0, 195.0] if gt_mv.shape[1] == 4 else np.linspace(0, 360, gt_mv.shape[1], endpoint=False).tolist()
                gs_eval = out["gaussians"].clone()
                orig_r = pipe.renderer.cam_radius
                if input_front0 is not None:
                    # Zero-GT-leakage camera scale alignment strictly on input front view (0 deg, frame 0)
                    best = (1e9, orig_r, 0.0)
                    for r in np.linspace(1.10, 1.55, 10):
                        for dy in np.linspace(-0.08, 0.08, 9):
                            g0 = gs_eval[0:1].clone()
                            g0[..., 1] += dy
                            pipe.renderer.cam_radius = float(r)
                            ren0 = pipe.renderer.render_sequence(g0, azimuths=[0.0])["images"][0, 0]
                            mse = float(np.mean((ren0 - input_front0) ** 2))
                            if mse < best[0]:
                                best = (mse, float(r), float(dy))
                    pipe.renderer.cam_radius = best[1]
                    gs_eval[..., 1] += best[2]
                pred_gt_views = pipe.renderer.render_sequence(gs_eval, azimuths=azis)["images"]
                pipe.renderer.cam_radius = orig_r
                gt_metrics = evaluator.evaluate_against_gt(pred_gt_views, gt_mv, compute_fvd=True)
                row.update({f"gt_{k}": v for k, v in gt_metrics.items()})

        all_results[name] = row

    out_json = os.path.join(args.out_dir, "ablation_results.json")
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n================ Splat4D Ablation Summary ================")
    if args.gt_dir:
        header = (
            f"{'Variant':<20} | {'FrontPSNR':>9} | {'GT PSNR':>7} | {'GT LPIPS':>8} | "
            f"{'GT CLIP':>7} | {'FVD-F':>6} | {'FVD-V':>6} | {'tLPIPS':>7} | {'Time(s)':>7}"
        )
        print(header)
        print("-" * len(header))
        for name, r in all_results.items():
            print(
                f"{name:<20} | {r['front_PSNR']:>9.2f} | {r.get('gt_PSNR', 0):>7.2f} | "
                f"{r.get('gt_LPIPS', 0):>8.4f} | {r.get('gt_CLIP_S', 0):>7.4f} | "
                f"{r.get('gt_FVD_F', 0):>6.2f} | {r.get('gt_FVD_V', 0):>6.2f} | "
                f"{r.get('gt_tLPIPS', r['tLPIPS']):>7.4f} | {r['time_s']:>7.1f}"
            )
    else:
        header = f"{'Variant':<20} | {'Front PSNR':>10} | {'Front LPIPS':>11} | {'tLPIPS':>8} | {'WarpErr':>9} | {'Time(s)':>7}"
        print(header)
        print("-" * len(header))
        for name, r in all_results.items():
            print(
                f"{name:<20} | {r['front_PSNR']:>10.2f} | {r['front_LPIPS']:>11.4f} | "
                f"{r['tLPIPS']:>8.4f} | {r['warp_error']:>9.5f} | {r['time_s']:>7.1f}"
            )
    print(f"Saved detailed results to {out_json}")


if __name__ == "__main__":
    main()
