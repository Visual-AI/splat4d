# Splat4D Demo Cases

This directory ships lightweight, ready-to-run inputs covering three distinct 4D motion categories plus a single-image input for Image-to-4D generation:

| Demo File | Mode | Frames | Motion Type | Suggested Command |
|---|---|---:|---|---|
| `character_dance.mp4` | Video-to-4D | 17 | Articulated human character dance | `bash scripts/run_demos.sh character` |
| `creature_walk.mp4` | Video-to-4D | 17 | Quadruped creature locomotion | `bash scripts/run_demos.sh creature` |
| `object_motion.mp4` | Video-to-4D | 17 | Rigid/articulated mechanical prop | `bash scripts/run_demos.sh object` |
| `creature_single.png` | Image-to-4D | 1 → 17 | Single-image to 4D animation (SVD-XT → Splat4D) | `python scripts/run_splat4d.py --mode image --input examples/creature_single.png --workspace outputs/demo_i24d` |

## Expected Outputs

Each run saves the following artifacts into its `--workspace` directory:

- `final_4dgs_turntable.mp4`: Smooth 360° dynamic turntable rendering of the final 4DGS sequence.
- `final_4dgs_ortho.mp4`: Synchronized 4-view (`0°`, `90°`, `180°`, `270°`) multi-view rendering video.
- `gaussians_4d.pt`: Packed 4D Gaussian tensor of shape `[T, N, 14]` (`xyz`, `opacity`, `scale`, `rotation`, `rgb`).
- `plys/frame_XXXX.ply`: Standard 3DGS `.ply` files per frame compatible with external Gaussian viewers.
- `stage1_mv_cache.npz`: Cached Stage 0+1 multi-view outputs for fast Stage 2/3 re-runs and ablations.
- `stage1b_mv_enhanced.png`, `stage2_coarse_4dgs.png`, `stage3a_uncertainty_r1.png`, `stage3b_inpainted_r1.png`, `stage3c_final_4dgs.png`: Visual diagnostic grids for every stage.
- `summary.json`: Runtime breakdown and quantitative reconstruction/temporal consistency metrics.
