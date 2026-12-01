"""Section 4 Applications: Image-to-4D, Text-to-4D, and Text-Guided 4D Content Editing.

Uses modern open-weight video/editing diffusion models:
- Text-to-Video front-end: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` (clean object on white background)
- Image-to-Video front-end: `stabilityai/stable-video-diffusion-img2vid-xt`
- Text-Guided 4D Editing: `timbrooks/instruct-pix2pix` per-view video editing -> 4DGS re-optimization
"""

from __future__ import annotations

import os
from typing import Optional

import cv2
import imageio
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


@torch.inference_mode()
def generate_video_from_text(
    prompt: str,
    output_mp4: str,
    model_repo: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    num_frames: int = 17,
    height: int = 480,
    width: int = 480,
    num_inference_steps: int = 30,
    guidance_scale: float = 5.0,
    seed: int = 42,
    device: str = "cuda",
) -> str:
    """Text-to-Video front-end for Text-to-4D generation (Sec 4 & 5.4)."""
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    vae = AutoencoderKLWan.from_pretrained(model_repo, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(model_repo, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
    pipe.to(dev)

    full_prompt = (
        f"{prompt}, centered single 3D subject in full view, smooth motion, "
        "pure solid white studio background, sharp details, static camera"
    )
    neg_prompt = "blurry, cropped, multiple objects, cluttered background, camera shake, low quality"
    gen = torch.Generator(device=dev).manual_seed(seed)

    frames = pipe(
        prompt=full_prompt,
        negative_prompt=neg_prompt,
        height=(height // 16) * 16,
        width=(width // 16) * 16,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=gen,
        output_type="np",
    ).frames[0]

    frames_u8 = (np.clip(frames, 0.0, 1.0) * 255.0).astype(np.uint8)
    os.makedirs(os.path.dirname(output_mp4) or ".", exist_ok=True)
    imageio.mimwrite(output_mp4, frames_u8, fps=12)

    del pipe, vae
    torch.cuda.empty_cache()
    print(f"[App:T2V] Generated monocular video -> {output_mp4}")
    return output_mp4


@torch.inference_mode()
def generate_video_from_image(
    image_path: str,
    output_mp4: str,
    model_repo: str = "stabilityai/stable-video-diffusion-img2vid-xt",
    num_frames: int = 17,
    motion_bucket_id: int = 100,
    seed: int = 42,
    device: str = "cuda",
) -> str:
    """Image-to-Video front-end for Image-to-4D generation (Sec 4 & 5.4)."""
    from diffusers import StableVideoDiffusionPipeline

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        model_repo, torch_dtype=torch.float16, variant="fp16"
    ).to(dev)

    img = Image.open(image_path).convert("RGB").resize((576, 576), Image.LANCZOS)
    gen = torch.Generator(device=dev).manual_seed(seed)
    frames = pipe(
        img,
        height=576,
        width=576,
        num_frames=num_frames,
        motion_bucket_id=motion_bucket_id,
        decode_chunk_size=4,
        generator=gen,
    ).frames[0]

    frames_u8 = [np.array(f) for f in frames]
    os.makedirs(os.path.dirname(output_mp4) or ".", exist_ok=True)
    imageio.mimwrite(output_mp4, frames_u8, fps=12)

    del pipe
    torch.cuda.empty_cache()
    print(f"[App:I2V] Generated monocular video -> {output_mp4}")
    return output_mp4


@torch.inference_mode()
def edit_multiview_video_with_text(
    rendered_images: np.ndarray,  # [T, V, H, W, 3] float32 in [0, 1]
    rendered_alphas: np.ndarray,  # [T, V, H, W] float32 in [0, 1]
    edit_prompt: str,
    model_repo: str = "timbrooks/instruct-pix2pix",
    num_inference_steps: int = 20,
    image_guidance_scale: float = 1.6,
    guidance_scale: float = 7.5,
    seed: int = 42,
    device: str = "cuda",
) -> np.ndarray:
    """Text-Guided 4D Content Editing via InstructPix2Pix (Sec 4 & 5.4).

    Applies consistent fixed-seed text-guided editing to every rendered view sequence while
    preserving clean white background via the object alpha mask. The edited multi-view videos
    are then fed back into `FourDGSRefiner` to update the 4D Gaussian field.
    """
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        model_repo, torch_dtype=torch.float16, safety_checker=None
    ).to(dev)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    T, V, H, W, _ = rendered_images.shape
    edited = np.empty_like(rendered_images)

    for v in range(V):
        for t in tqdm(range(T), desc=f"[App:Edit] Editing view {v + 1}/{V}"):
            pil = Image.fromarray((rendered_images[t, v] * 255.0).clip(0, 255).astype(np.uint8)).resize(
                (512, 512), Image.LANCZOS
            )
            # Fixed seed across frames improves temporal consistency of per-frame editing
            gen = torch.Generator(device=dev).manual_seed(seed + v * 1000)
            out = pipe(
                edit_prompt,
                image=pil,
                num_inference_steps=num_inference_steps,
                image_guidance_scale=image_guidance_scale,
                guidance_scale=guidance_scale,
                generator=gen,
            ).images[0]
            out_np = np.array(out.resize((W, H), Image.LANCZOS), dtype=np.float32) / 255.0
            a = rendered_alphas[t, v][..., None]
            edited[t, v] = np.clip(out_np * a + 1.0 * (1.0 - a), 0.0, 1.0)

    del pipe
    torch.cuda.empty_cache()
    return edited
