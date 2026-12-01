"""Stage 0: Temporally-consistent foreground extraction and sequence centering.

Extracts foreground alpha mattes with BiRefNet (with rembg fallback) and computes a
global sequence union bounding box across all frames to preserve object scale and
trajectory consistency over time.
"""

from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import imageio.v3 as iio
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from splat4d.config import PreprocessConfig


@dataclass
class PreprocessedVideo:
    """Temporally-consistent centered foreground sequence."""

    # RGB frames composited on pure white [1.0] background: [T, H, W, 3] float32 in [0, 1]
    rgb_white: np.ndarray
    # RGB frames composited on neutral gray [0.5] background (for MV-Adapter): [T, H_mv, W_mv, 3] uint8
    rgb_gray_mv: np.ndarray
    # Crisp foreground alpha mattes: [T, H, W] float32 in [0, 1]
    alpha: np.ndarray
    # Source FPS (after optional temporal subsampling)
    fps: float
    # Global union bbox [y0, y1, x0, x1] in original image coordinates
    global_bbox: Tuple[int, int, int, int]


class ForegroundSegmenter:
    """Unified high-precision foreground segmenter (BiRefNet primary, rembg fallback)."""

    def __init__(
        self,
        backend: str = "birefnet",
        birefnet_repo: str = "ZhengPeng7/BiRefNet",
        device: str = "cuda",
    ):
        self.backend = backend
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.net = None
        self.rembg_session = None
        self.transform = transforms.Compose(
            [
                transforms.Resize((1024, 1024)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

        if backend == "birefnet":
            try:
                from transformers import AutoModelForImageSegmentation

                self.net = AutoModelForImageSegmentation.from_pretrained(
                    birefnet_repo, trust_remote_code=True
                )
                self.net.to(self.device).eval()
                print(f"[Preprocess] Loaded BiRefNet from {birefnet_repo}")
            except Exception as e:
                print(f"[Preprocess] BiRefNet load failed ({e}), falling back to rembg.")
                self.backend = "rembg"

        if self.backend == "rembg":
            import rembg

            self.rembg_session = rembg.new_session()
            print("[Preprocess] Loaded rembg session")

    @torch.inference_mode()
    def predict_alpha(self, image: Image.Image) -> np.ndarray:
        """Predict float32 alpha matte in [0, 1] of shape [H, W]."""
        if image.mode == "RGBA":
            arr = np.array(image)
            alpha = arr[..., 3].astype(np.float32) / 255.0
            # Trust non-trivial alpha channels already present in RGBA inputs
            if alpha.min() < 0.05 and alpha.max() > 0.95 and (alpha < 0.5).mean() > 0.05:
                return alpha

        rgb = image.convert("RGB")
        w, h = rgb.size

        if self.backend == "alpha_only":
            # Heuristic white-background mask if image is already on solid white/gray bg
            arr = np.array(rgb, dtype=np.float32) / 255.0
            corner_color = np.median(
                np.concatenate(
                    [arr[:8, :8].reshape(-1, 3), arr[:8, -8:].reshape(-1, 3),
                     arr[-8:, :8].reshape(-1, 3), arr[-8:, -8:].reshape(-1, 3)],
                    axis=0,
                ),
                axis=0,
            )
            dist = np.linalg.norm(arr - corner_color[None, None, :], axis=-1)
            return np.clip((dist - 0.03) / 0.08, 0.0, 1.0).astype(np.float32)

        if self.backend == "birefnet" and self.net is not None:
            inp = self.transform(rgb).unsqueeze(0).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                preds = self.net(inp)[-1].sigmoid()
            pred = preds[0, 0].float().cpu().numpy()
            alpha = cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)
            return np.clip(alpha, 0.0, 1.0).astype(np.float32)

        import rembg

        out = rembg.remove(rgb, session=self.rembg_session)
        return np.array(out)[..., 3].astype(np.float32) / 255.0

    def offload(self):
        """Release GPU VRAM once segmentation is done."""
        if self.net is not None:
            self.net.to("cpu")
            torch.cuda.empty_cache()


def _natural_sort_key(path: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", os.path.basename(path))]


def load_video_or_frames(
    input_path: str, max_frames: int = 17, target_fps: int = 12
) -> Tuple[List[Image.Image], float]:
    """Load an MP4/GIF video or a directory of PNG/JPG frames, subsampling cleanly."""
    if os.path.isdir(input_path):
        exts = ("*.png", "*.jpg", "*.jpeg", "*.webp")
        paths: List[str] = []
        for ext in exts:
            paths.extend(glob.glob(os.path.join(input_path, ext)))
        paths = sorted(paths, key=_natural_sort_key)
        if not paths:
            raise FileNotFoundError(f"No image frames found in directory: {input_path}")
        raw_frames = [Image.open(p) for p in paths]
        src_fps = float(target_fps)
    else:
        meta = {}
        try:
            meta = iio.immeta(input_path)
        except Exception:
            pass
        src_fps = float(meta.get("fps", target_fps) or target_fps)
        arr = iio.imread(input_path)
        raw_frames = [Image.fromarray(f) for f in arr]

    total = len(raw_frames)
    if total == 0:
        raise ValueError(f"Loaded 0 frames from {input_path}")

    if total > max_frames:
        # Uniform temporal sampling preserving first and last frame
        indices = np.linspace(0, total - 1, max_frames).round().astype(int)
        # Ensure unique indices if possible
        frames = [raw_frames[i] for i in indices]
        eff_fps = src_fps * (max_frames / total)
    else:
        frames = raw_frames
        eff_fps = src_fps

    return frames, float(max(eff_fps, 4.0))


def _place_on_canvas(
    rgb: np.ndarray,
    alpha: np.ndarray,
    bbox: Tuple[int, int, int, int],
    canvas_size: int,
    border_ratio: float,
    bg_value: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Crop using a shared bbox, resize preserving aspect ratio, and composite onto a square canvas."""
    y0, y1, x0, x1 = bbox
    crop_rgb = rgb[y0:y1, x0:x1]
    crop_alpha = alpha[y0:y1, x0:x1]

    ch, cw = crop_rgb.shape[:2]
    max_inner = int(round(canvas_size * (1.0 - 2.0 * border_ratio)))
    scale = min(max_inner / max(ch, 1), max_inner / max(cw, 1))
    nh = max(1, int(round(ch * scale)))
    nw = max(1, int(round(cw * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    res_rgb = cv2.resize(crop_rgb, (nw, nh), interpolation=interp)
    res_alpha = cv2.resize(crop_alpha, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas_rgb = np.full((canvas_size, canvas_size, 3), bg_value, dtype=np.float32)
    canvas_alpha = np.zeros((canvas_size, canvas_size), dtype=np.float32)

    start_y = (canvas_size - nh) // 2
    start_x = (canvas_size - nw) // 2

    a3 = res_alpha[..., None]
    canvas_rgb[start_y : start_y + nh, start_x : start_x + nw] = (
        res_rgb * a3 + bg_value * (1.0 - a3)
    )
    canvas_alpha[start_y : start_y + nh, start_x : start_x + nw] = res_alpha
    return canvas_rgb, canvas_alpha


def preprocess_video(
    input_path: str,
    cfg: PreprocessConfig,
    device: str = "cuda",
    segmenter: Optional[ForegroundSegmenter] = None,
) -> PreprocessedVideo:
    """Extract foreground masks and produce temporally-consistent centered sequences."""
    frames, fps = load_video_or_frames(input_path, max_frames=cfg.max_frames, target_fps=cfg.target_fps)
    T = len(frames)
    print(f"[Preprocess] Loaded {T} frames from {input_path} (eff_fps={fps:.2f})")

    own_seg = segmenter is None
    if own_seg:
        segmenter = ForegroundSegmenter(
            backend=cfg.segmenter, birefnet_repo=cfg.birefnet_repo, device=device
        )

    rgbs: List[np.ndarray] = []
    alphas: List[np.ndarray] = []
    bboxes: List[Tuple[int, int, int, int]] = []

    for frame in frames:
        alpha = segmenter.predict_alpha(frame)
        rgb = np.array(frame.convert("RGB"), dtype=np.float32) / 255.0
        rgbs.append(rgb)
        alphas.append(alpha)

        H, W = alpha.shape
        ys, xs = np.where(alpha > cfg.alpha_threshold)
        if len(ys) > 10:
            bboxes.append((int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1))
        else:
            bboxes.append((0, H, 0, W))

    if own_seg:
        segmenter.offload()

    # Global union bbox preserves object scale and motion trajectory across time
    H0, W0 = alphas[0].shape
    if cfg.use_global_bbox:
        gy0 = max(0, min(b[0] for b in bboxes) - 2)
        gy1 = min(H0, max(b[1] for b in bboxes) + 2)
        gx0 = max(0, min(b[2] for b in bboxes) - 2)
        gx1 = min(W0, max(b[3] for b in bboxes) + 2)
        frame_bboxes = [(gy0, gy1, gx0, gx1)] * T
        global_bbox = (gy0, gy1, gx0, gx1)
    else:
        frame_bboxes = bboxes
        global_bbox = bboxes[0]

    rgb_white_list = []
    alpha_list = []
    rgb_gray_mv_list = []

    for rgb, alpha, bbox in zip(rgbs, alphas, frame_bboxes):
        c_white, c_alpha = _place_on_canvas(
            rgb, alpha, bbox, cfg.target_size, cfg.border_ratio, bg_value=1.0
        )
        # MV-Adapter expects subject sized to ~0.9 of frame on neutral 0.5 gray background
        c_gray, _ = _place_on_canvas(
            rgb, alpha, bbox, cfg.mv_input_size, border_ratio=0.05, bg_value=0.5
        )
        rgb_white_list.append(c_white)
        alpha_list.append(c_alpha)
        rgb_gray_mv_list.append((c_gray * 255.0).clip(0, 255).astype(np.uint8))

    return PreprocessedVideo(
        rgb_white=np.stack(rgb_white_list, axis=0),
        rgb_gray_mv=np.stack(rgb_gray_mv_list, axis=0),
        alpha=np.stack(alpha_list, axis=0),
        fps=fps,
        global_bbox=global_bbox,
    )
