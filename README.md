# Splat4D: Diffusion-Enhanced 4D Gaussian Splatting for Temporally and Spatially Consistent Content Creation

Minghao Yin, Yukang Cao, Songyou Peng, Kai Han

**SIGGRAPH 2025** | [Project Page](https://visual-ai.github.io/splat4d/) | [arXiv](https://arxiv.org/abs/2508.07557) | [PDF](https://arxiv.org/pdf/2508.07557)

A modular, end-to-end PyTorch framework for **temporally and spatially consistent 4D content generation** from monocular video, single images, or text prompts.

## Pipeline Overview

Splat4D couples multi-view image diffusion, feed-forward 4D Gaussian initialization, uncertainty-guided video inpainting, and differentiable 4D Gaussian Splatting optimization into four clean stages:

1. **Stage 0 — Temporally-Consistent Foreground Preprocessing (`splat4d/preprocess.py`)**
   - High-resolution foreground matting via **BiRefNet** (with `rembg` fallback).
   - Sequence-wide **global union bounding box** centering to eliminate scale pumping and 3D vertical jitter across frames.
2. **Stage 1 — Multi-View Synthesis & Enhancement (`splat4d/multiview.py`, `splat4d/enhancer.py`)**
   - **MV-Adapter SDXL** (`768×768`, 6 views at `0°, 45°, 90°, 180°, 270°, 315°`) with cross-frame shared latent noise and automatic foreground `(scale, center)` alignment against the input view.
   - **Canonical-Medoid Keyframe Selection** (default): evaluates `K` keyframes and automatically selects the consensus medoid frame, rejecting single-frame multi-view hallucinations while accelerating Stage 1 by ~3.5×.
   - Alpha-preserving **4x-UltraSharp ESRGAN** detail enhancement via `spandrel`.
3. **Stage 2 — Feed-Forward Coarse 4DGS Initialization (`splat4d/coarse_4dgs.py`, `splat4d/models/`)**
   - Weight-compatible Asymmetric U-Net supporting **L4GM** (single-pass temporal attention with canonical anchor for smooth 4D motion propagation) and **LGM** (per-frame baseline), backed by differentiable **`gsplat`** rendering (`RGB + Alpha + Expected Depth`).
4. **Stage 3 — Spatial-Temporal Consistency Refinement Loop (`splat4d/uncertainty.py`, `splat4d/video_inpaint.py`, `splat4d/refine_4dgs.py`)**
   - **Multi-Cue Uncertainty Masking (3a)**: combines DINOv2 + RGB perceptual residuals, bidirectional optical-flow warp errors, cross-view depth-reprojection consistency, and alpha boundary uncertainty into surgical foreground masks.
   - **Masked Video Inpainting (3b)**: powered by **Wan2.1-VACE-1.3B** (`WanVACEPipeline`) with canonical reference-image anchoring to repair occluded/inconsistent regions coherently across time (also supports a fast optical-flow baseline `temporal_sdedit`).
   - **Differentiable 4DGS Optimization (3c)**: optimizes 4D Gaussians over all frames and views with L1 + SSIM + LPIPS + Alpha MSE, first- and second-order temporal acceleration smoothness, and canonical albedo/scale consistency locking.
5. **Stage 4 — Asymmetric U-Net Fine-Tuning (`splat4d/train_unet.py`, `scripts/train_unet.py`)**
   - Full and PEFT **LoRA** fine-tuning with grid distortion and camera jitter augmentations.

---

## Requirements & Installation

### System Requirements
- Linux with an NVIDIA GPU (24 GB+ VRAM recommended for full `Wan2.1-VACE-1.3B` pipeline; 16 GB+ for `--inpaint_backend temporal_sdedit`).
- CUDA Toolkit (`nvcc`) matching your PyTorch wheel (required once for `gsplat` JIT compilation).
- Python 3.10+.

### 1. Environment Setup

Run the automated setup script (uses `uv` if installed, otherwise standard `venv` + `pip`):

```bash
git clone https://github.com/Visual-AI/splat4d.git
cd splat4d
bash setup.sh
source .venv/bin/activate
```

To customize the CUDA wheel tag or virtual environment location:

```bash
CUDA_TAG=cu124 VENV_DIR=.venv bash setup.sh
```

### 2. Model Preparation (Optional Pre-Download)

Pretrained checkpoints are automatically fetched from Hugging Face Hub on first run. To pre-download and cache all required models ahead of time:

```bash
# Optionally point Hugging Face cache to a fast local disk:
# export HF_HOME=/path/to/hf_cache
python scripts/prepare_models.py
```

Downloaded checkpoints:
- `ZhengPeng7/BiRefNet` (foreground matting)
- `stabilityai/stable-diffusion-xl-base-1.0`, `madebyollin/sdxl-vae-fp16-fix`, `huanngzh/mv-adapter` (Stage 1a)
- `philz1337x/upscaler` (`4x-UltraSharp.pth`, Stage 1b)
- `jiawei011/L4GM` (`recon.safetensors`, Stage 2; pass `--include_lgm` for `ashawkey/LGM`)
- `facebook/dinov2-small` (Stage 3a)
- `Wan-AI/Wan2.1-VACE-1.3B-diffusers` (Stage 3b)

---

## Quickstart & Demo Cases

Three lightweight 17-frame demo videos and a single-image demo are bundled in `examples/` (see [`examples/README.md`](examples/README.md)).

### Run a Bundled Demo

```bash
# Demo 1: Character dance (Video -> 4DGS, full pipeline with Wan2.1-VACE)
bash scripts/run_demos.sh character

# Demo 2: Quadruped creature walk
bash scripts/run_demos.sh creature

# Demo 3: Articulated object motion
bash scripts/run_demos.sh object

# Fast preview mode (~2 min, skips video diffusion inpainting)
bash scripts/run_demos.sh fast
```

### Run on Your Own Video or Frame Directory

```bash
python scripts/run_splat4d.py \
  --mode video \
  --input /path/to/your_video.mp4 \
  --workspace outputs/my_4d_scene \
  --prompt "detailed 3d object, clean studio lighting" \
  --max_frames 17 \
  --mv_mode canonical_medoid \
  --num_keyframes 5 \
  --backbone l4gm \
  --inpaint_backend wan_vace \
  --refine_iters 140
```

> **Tip for large self-rotations**: If the subject rotates 180°+ in the input video so completely new back-side geometry appears over time, pass `--mv_mode per_frame --dynamic_mv`.

> **Tip for fast iteration**: Stage 1 outputs are cached to `<workspace>/stage1_mv_cache.npz`. Reuse them via `--cached_mv outputs/demo_character/stage1_mv_cache.npz` to re-run Stage 2 & Stage 3 in ~2 minutes.

---

## Additional Generation Modes

### Image-to-4D (SVD-XT → Splat4D)

```bash
python scripts/run_splat4d.py \
  --mode image \
  --input examples/creature_single.png \
  --workspace outputs/demo_i24d \
  --max_frames 17
```

### Text-to-4D (Wan2.1-T2V → Splat4D)

```bash
python scripts/run_splat4d.py \
  --mode text \
  --prompt "a cute red fox jumping playfully on a clean white studio background" \
  --workspace outputs/demo_t24d \
  --max_frames 17
```

---

## Evaluation, Ablation & Training

### Benchmark & Ablation Suite

Compare `coarse_lgm`, `coarse_l4gm`, `refine_wo_inpaint`, `refine_sdedit`, `wo_mask_wan_vace`, and `full_wan_vace` on the same cached Stage 1 multi-view sequence (with optional Consistent4D multi-view ground-truth evaluation computing PSNR, SSIM, LPIPS, CLIP-S, FVD-F, FVD-V, tLPIPS, and optical-flow warp error):

```bash
python scripts/run_ablation.py \
  --input examples/character_dance.mp4 \
  --out_dir outputs/ablation_character \
  --cached_mv outputs/demo_character/stage1_mv_cache.npz
```

To evaluate against a Consistent4D ground-truth folder (`eval_0..eval_3`), add `--gt_dir /path/to/eval_gt/<scene>`.

### Stage 4: Fine-Tuning the Asymmetric U-Net

Prepare paired multi-view training folders (`<sample_dir>/{in,gt}_{000,090,180,270}.png`) and run full or LoRA fine-tuning:

```bash
# Memory-efficient LoRA fine-tuning
python scripts/train_unet.py \
  --data-root /path/to/multiview_train \
  --output-dir outputs/unet_lora \
  --backbone lgm \
  --use-lora \
  --epochs 10 \
  --lr 4e-4
```

---

## Repository Structure

```text
splat4d/
├── examples/                 # Bundled lightweight demo videos & single-image demo
├── scripts/
│   ├── prepare_models.py     # Optional checkpoint pre-download script
│   ├── run_ablation.py       # 6-variant ablation & multi-view GT benchmark runner
│   ├── run_demos.sh          # One-command launcher for bundled demo cases
│   ├── run_splat4d.py        # Unified CLI (video / image / text / edit -> 4D)
│   └── train_unet.py         # Stage 4 Asymmetric U-Net full/LoRA fine-tuning
├── splat4d/
│   ├── models/               # Asymmetric U-Net (L4GM/LGM), SDPA attention, gsplat renderer
│   ├── applications.py       # I24D, T24D, and text-guided 4D editing helpers
│   ├── camera.py             # Orbital & orthographic Plücker camera utilities
│   ├── coarse_4dgs.py        # Stage 2 feed-forward 4DGS initialization
│   ├── config.py             # Typed dataclass configuration
│   ├── enhancer.py           # Stage 1b alpha-preserving ESRGAN enhancer
│   ├── eval_metrics.py       # PSNR, SSIM, LPIPS, CLIP-S, FVD-F, FVD-V, tLPIPS, WarpErr
│   ├── multiview.py          # Stage 1a MV-Adapter SDXL + medoid keyframe selector
│   ├── pipeline.py           # End-to-end orchestrator & artifact exporter
│   ├── preprocess.py         # Stage 0 BiRefNet matting + global union bbox
│   ├── refine_4dgs.py        # Stage 3c differentiable 4DGS optimization loop
│   ├── train_unet.py         # Stage 4 U-Net / LoRA trainer
│   ├── uncertainty.py        # Stage 3a multi-cue spatial-temporal uncertainty masking
│   └── video_inpaint.py      # Stage 3b Wan2.1-VACE masked video inpainting
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── setup.sh
```

## Citation

```bibtex
@inproceedings{Yin2025Splat4D,
  author    = {Minghao Yin and Yukang Cao and Songyou Peng and Kai Han},
  title     = {Splat4D: Diffusion-Enhanced 4D Gaussian Splatting for Temporally and Spatially Consistent Content Creation},
  booktitle = {SIGGRAPH},
  year      = {2025},
}
```

## Acknowledgements

This codebase builds upon open-source components from [MV-Adapter](https://github.com/huanngzh/MV-Adapter), [L4GM](https://github.com/nv-tlabs/L4GM), [LGM](https://github.com/3DTopia/LGM), [Wan2.1-VACE](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers), [BiRefNet](https://github.com/ZhengPeng7/BiRefNet), [gsplat](https://github.com/nerfstudio-project/gsplat), and [spandrel](https://github.com/chaiNNer-org/spandrel).

## License

Released under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](LICENSE). Pretrained model weights retain their respective upstream licenses.
