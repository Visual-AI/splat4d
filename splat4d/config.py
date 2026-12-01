"""Unified configuration for the Splat4D 4D content generation framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple


@dataclass
class PreprocessConfig:
    """Stage 0: Temporally-consistent foreground extraction & sequence centering."""

    segmenter: Literal["birefnet", "rembg", "alpha_only"] = "birefnet"
    birefnet_repo: str = "ZhengPeng7/BiRefNet"
    target_size: int = 512
    mv_input_size: int = 768
    border_ratio: float = 0.15
    alpha_threshold: float = 0.25
    # Global union bounding box keeps object scale and motion consistent across frames
    use_global_bbox: bool = True
    max_frames: int = 17  # 4k+1 frames aligns natively with Wan2.1-VACE (e.g., 9, 13, 17, 25, 33)
    target_fps: int = 12


@dataclass
class MultiViewConfig:
    """Stage 1a: Multi-view video generation via MV-Adapter SDXL."""

    backend: Literal["mv_adapter", "imagedream"] = "mv_adapter"
    base_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    vae_model: str = "madebyollin/sdxl-vae-fp16-fix"
    adapter_path: str = "huanngzh/mv-adapter"
    adapter_weight: str = "mvadapter_i2mv_sdxl.safetensors"
    # Six views (0, 45, 90, 180, 270, 315 deg); orthogonal views [0, 90, 180, 270] sit at indices [0, 2, 3, 4]
    azimuth_deg: Tuple[int, ...] = (0, 45, 90, 180, 270, 315)
    height: int = 768
    width: int = 768
    num_inference_steps: int = 30
    guidance_scale: float = 3.0
    reference_conditioning_scale: float = 1.0
    prompt: str = "high quality, detailed, 3d object, clean lighting"
    negative_prompt: str = "watermark, ugly, deformed, noisy, blurry, low contrast, shadow"
    seed: int = 42
    # 'canonical_medoid': run MV-Adapter on K keyframes and select the consensus medoid
    # 'per_frame': run MV-Adapter independently on every frame
    generation_mode: Literal["canonical_medoid", "per_frame"] = "canonical_medoid"
    num_canonical_keyframes: int = 5
    # Share initial latent noise across frames for temporal coherence
    share_noise_across_frames: bool = True
    # Re-segment novel views to remove MV-Adapter's neutral gray background onto white
    clean_novel_bg: bool = True
    # Replace view 0 (azimuth=0) with the preprocessed input foreground frame
    anchor_front_view: bool = True


@dataclass
class EnhancerConfig:
    """Stage 1b: Alpha-preserving multi-view image enhancer."""

    enabled: bool = True
    backend: Literal["realesrgan", "unsharp_lanczos", "none"] = "realesrgan"
    esrgan_repo: str = "philz1337x/upscaler"
    esrgan_filename: str = "4x-UltraSharp.pth"
    output_size: int = 512
    # Blend factor between enhanced and original (1.0 = full enhance, 0.7 = preserves color fidelity)
    blend_alpha: float = 0.75
    tile_size: int = 512


@dataclass
class Coarse4DGSConfig:
    """Stage 2: Feed-forward coarse 4D Gaussian prediction (L4GM / LGM asymmetric U-Net)."""

    backbone: Literal["l4gm", "lgm"] = "l4gm"
    # Auto-downloaded from HuggingFace if checkpoint_path is None
    checkpoint_path: Optional[str] = None
    l4gm_repo: str = "jiawei011/L4GM"
    l4gm_filename: str = "recon.safetensors"
    lgm_repo: str = "ashawkey/LGM"
    lgm_filename: str = "model_fp16_fixrot.safetensors"
    # LGM / L4GM 'big' architecture hyperparameters
    input_size: int = 256
    splat_size: int = 128
    output_size: int = 512
    down_channels: Tuple[int, ...] = (64, 128, 256, 512, 1024, 1024)
    down_attention: Tuple[bool, ...] = (False, False, False, True, True, True)
    mid_attention: bool = True
    up_channels: Tuple[int, ...] = (1024, 1024, 512, 256, 128)
    up_attention: Tuple[bool, ...] = (True, True, True, False, False)
    fovy: float = 49.1
    znear: float = 0.5
    zfar: float = 2.5
    cam_radius: float = 1.5
    num_input_views: int = 4
    # Temporal attention window size for L4GM
    temp_window_size: int = 24
    # Feed per-frame multi-view images (True) or canonical medoid anchor (False, native L4GM)
    use_dynamic_mv_views: bool = False
    opacity_prune_threshold: float = 0.005


@dataclass
class UncertaintyConfig:
    """Stage 3a: Multi-cue spatial-temporal inconsistency and uncertainty masking."""

    enabled: bool = True
    # Weights for the four inconsistency cues
    weight_perceptual: float = 0.40  # DINOv2 and multi-scale feature residual
    weight_temporal_flow: float = 0.30  # Bidirectional optical flow warp error
    weight_multiview_geom: float = 0.20  # Cross-view depth reprojection inconsistency
    weight_silhouette: float = 0.10  # Alpha silhouette mismatch and boundary fuzziness
    use_dinov2: bool = True
    dinov2_model: str = "facebook/dinov2-small"
    # Adaptive percentile threshold for foreground uncertainty masking
    mask_percentile: float = 82.0
    min_mask_threshold: float = 0.20
    max_mask_ratio: float = 0.22
    dilate_kernel: int = 7
    feather_sigma: float = 3.0
    # Keep front input view (azimuth=0) unmasked
    protect_front_view: bool = True


@dataclass
class VideoInpaintConfig:
    """Stage 3b: Uncertainty-guided video inpainting and consistency refinement."""

    enabled: bool = True
    # 'wan_vace': Wan2.1-VACE-1.3B masked video inpainting with reference anchoring
    # 'temporal_sdedit': Optical-flow temporal consistency restoration baseline
    # 'none': Disable video refinement
    backend: Literal["wan_vace", "temporal_sdedit", "none"] = "wan_vace"
    wan_vace_repo: str = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
    inpaint_height: int = 480
    inpaint_width: int = 480
    num_inference_steps: int = 25
    guidance_scale: float = 5.0
    conditioning_scale: float = 1.0
    # Anchor view-0 (front) is ground truth; refine novel views (left, right, back, diagonals)
    refine_views_only_novel: bool = True
    # Use crisp frame-0 view as VACE reference image to lock identity across time
    use_reference_anchor: bool = True
    # Blend inpainted pixels strictly inside soft uncertainty mask to preserve sharp regions
    soft_mask_composite: bool = True
    # Re-apply clean foreground alpha after inpainting so background stays pure white
    clean_bg_after_inpaint: bool = True
    prompt: str = (
        "clean 3d object rotating smoothly on a pure solid white background, "
        "sharp consistent textures, temporally smooth motion, studio lighting, high fidelity"
    )
    negative_prompt: str = (
        "blurry, flickering, ghosting, deformed, artifacts, gray background, shadows, noise, jitter"
    )
    seed: int = 42


@dataclass
class Refine4DGSConfig:
    """Stage 3c: Differentiable 4DGS optimization feedback loop."""

    enabled: bool = True
    num_rounds: int = 1
    num_iters: int = 140
    render_size: int = 512
    # Parameter-specific learning rates
    lr_pos: float = 2e-4
    lr_rgb: float = 1.5e-2
    lr_opacity: float = 1.5e-2
    lr_scale: float = 3e-3
    lr_rot: float = 2e-3
    # Loss weights
    weight_front_view: float = 4.0
    weight_novel_view: float = 1.0
    weight_ssim: float = 0.2
    weight_lpips: float = 0.15
    weight_alpha: float = 1.0
    weight_temporal_pos: float = 2.5
    weight_temporal_attr: float = 1.0
    weight_temporal_accel: float = 4.0
    weight_canonical_rgb: float = 1.5
    weight_canonical_geom: float = 0.5
    canonical_frame_boost: float = 1.5
    weight_init_anchor: float = 0.05
    # Use all generated views (including 45/315 deg) during refinement when available
    use_extra_views: bool = True


@dataclass
class Splat4DConfig:
    """Top-level configuration for the full Splat4D pipeline."""

    workspace: str = "outputs/splat4d_run"
    device: str = "cuda"
    dtype: Literal["bf16", "fp16", "fp32"] = "bf16"
    save_intermediate: bool = True
    save_plys: bool = True
    render_fps: int = 15

    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    multiview: MultiViewConfig = field(default_factory=MultiViewConfig)
    enhancer: EnhancerConfig = field(default_factory=EnhancerConfig)
    coarse: Coarse4DGSConfig = field(default_factory=Coarse4DGSConfig)
    uncertainty: UncertaintyConfig = field(default_factory=UncertaintyConfig)
    inpaint: VideoInpaintConfig = field(default_factory=VideoInpaintConfig)
    refine: Refine4DGSConfig = field(default_factory=Refine4DGSConfig)
