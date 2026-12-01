#!/usr/bin/env python3
"""Pre-download and cache pretrained weights required by Splat4D from Hugging Face Hub.

All weights are also downloaded automatically on first run; executing this script upfront
verifies network connectivity and caches every checkpoint cleanly.
"""

from __future__ import annotations

import argparse
from huggingface_hub import hf_hub_download, snapshot_download


def main():
    parser = argparse.ArgumentParser(description="Pre-download Splat4D pretrained models")
    parser.add_argument(
        "--include_lgm",
        action="store_true",
        help="Also download LGM weights for per-frame ablation / fine-tuning",
    )
    parser.add_argument(
        "--skip_wan_vace",
        action="store_true",
        help="Skip Wan2.1-VACE-1.3B download (if only using coarse or optical-flow refinement)",
    )
    args = parser.parse_args()

    print("[1/6] Downloading BiRefNet (foreground matting)...")
    snapshot_download("ZhengPeng7/BiRefNet")

    print("[2/6] Downloading SDXL base + fp16-fix VAE + MV-Adapter weights...")
    snapshot_download("madebyollin/sdxl-vae-fp16-fix")
    hf_hub_download("huanngzh/mv-adapter", "mvadapter_i2mv_sdxl.safetensors")
    snapshot_download(
        "stabilityai/stable-diffusion-xl-base-1.0",
        ignore_patterns=["*.ckpt", "*.onnx*", "*flax*", "*openvino*", "*tf_*"],
    )

    print("[3/6] Downloading 4x-UltraSharp ESRGAN enhancer...")
    hf_hub_download("philz1337x/upscaler", "4x-UltraSharp.pth")

    print("[4/6] Downloading L4GM feed-forward 4DGS checkpoint...")
    hf_hub_download("jiawei011/L4GM", "recon.safetensors")
    if args.include_lgm:
        print("      Downloading LGM checkpoint...")
        hf_hub_download("ashawkey/LGM", "model_fp16_fixrot.safetensors")

    print("[5/6] Downloading DINOv2-small (semantic uncertainty estimation)...")
    snapshot_download("facebook/dinov2-small")

    if not args.skip_wan_vace:
        print("[6/6] Downloading Wan2.1-VACE-1.3B (masked video inpainting)...")
        snapshot_download("Wan-AI/Wan2.1-VACE-1.3B-diffusers")
    else:
        print("[6/6] Skipping Wan2.1-VACE-1.3B download.")

    print("\nAll requested Splat4D pretrained checkpoints are cached and ready.")


if __name__ == "__main__":
    main()
