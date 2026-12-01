"""Stage 1b: Alpha-preserving Multi-View Image Enhancer.

Uses spandrel with 4x-UltraSharp ESRGAN to sharpen novel-view textures while preserving
the foreground alpha matte and pure white background.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from splat4d.config import EnhancerConfig
from splat4d.multiview import MultiViewSequence


class MultiViewEnhancer:
    """Alpha-preserving ESRGAN / detail enhancer for multi-view image sequences."""

    def __init__(self, cfg: EnhancerConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = None

    def load(self):
        if self.model is not None or not self.cfg.enabled or self.cfg.backend != "realesrgan":
            return
        try:
            import spandrel

            ckpt_path = hf_hub_download(
                repo_id=self.cfg.esrgan_repo,
                filename=self.cfg.esrgan_filename,
            )
            desc = spandrel.ModelLoader(device=self.device).load_from_file(ckpt_path)
            self.model = desc.model.eval().to(self.device)
            if self.device.type == "cuda":
                self.model = self.model.half()
            print(f"[Enhancer] Loaded ESRGAN ({self.cfg.esrgan_filename}) via spandrel")
        except Exception as e:
            print(f"[Enhancer] Real-ESRGAN load failed ({e}), falling back to unsharp_lanczos")
            self.cfg.backend = "unsharp_lanczos"

    def offload(self):
        if self.model is not None:
            self.model.to("cpu")
            del self.model
            self.model = None
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def _enhance_single(self, img_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Enhance a single [H, W, 3] float32 image in [0, 1] while keeping pure white bg."""
        H, W = img_rgb.shape[:2]
        out_s = self.cfg.output_size

        if self.cfg.backend == "realesrgan" and self.model is not None:
            # Run 4x ESRGAN on 256->1024 (or 512->2048) then Lanczos downsample to output_size
            inp_s = min(H, self.cfg.tile_size)
            small = cv2.resize(img_rgb, (inp_s, inp_s), interpolation=cv2.INTER_AREA) if H != inp_s else img_rgb
            t = torch.from_numpy(small).permute(2, 0, 1).unsqueeze(0).to(self.device)
            if self.device.type == "cuda":
                t = t.half()
            sr = self.model(t)[0].float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
            enh = cv2.resize(sr, (out_s, out_s), interpolation=cv2.INTER_AREA)
        elif self.cfg.backend == "unsharp_lanczos":
            base = cv2.resize(img_rgb, (out_s, out_s), interpolation=cv2.INTER_LANCZOS4)
            blur = cv2.GaussianBlur(base, (0, 0), sigmaX=1.2)
            enh = np.clip(base * 1.45 - blur * 0.45, 0.0, 1.0)
        else:
            return cv2.resize(img_rgb, (out_s, out_s), interpolation=cv2.INTER_AREA)

        orig = cv2.resize(img_rgb, (out_s, out_s), interpolation=cv2.INTER_AREA)
        alp = cv2.resize(alpha, (out_s, out_s), interpolation=cv2.INTER_LINEAR)

        blended = self.cfg.blend_alpha * enh + (1.0 - self.cfg.blend_alpha) * orig
        a3 = alp[..., None]
        return np.clip(blended * a3 + 1.0 * (1.0 - a3), 0.0, 1.0).astype(np.float32)

    def enhance(self, mv: MultiViewSequence, skip_front_view: bool = True) -> MultiViewSequence:
        if not self.cfg.enabled or self.cfg.backend == "none":
            return mv

        self.load()
        T, V = mv.images.shape[:2]
        out_s = self.cfg.output_size
        out_images = np.ones((T, V, out_s, out_s, 3), dtype=np.float32)
        out_alphas = np.zeros((T, V, out_s, out_s), dtype=np.float32)
        front_idx = mv.ortho_indices[0]

        if mv.is_canonical_medoid:
            # Enhance each canonical novel view once and broadcast across frames
            c_idx = mv.canonical_idx
            canon_rgb = {}
            canon_alp = {}
            for v in tqdm(range(V), desc="[Stage 1b] Enhancing canonical multi-views"):
                if v == front_idx:
                    continue
                canon_alp[v] = cv2.resize(mv.alphas[c_idx, v], (out_s, out_s), interpolation=cv2.INTER_LINEAR)
                canon_rgb[v] = self._enhance_single(mv.images[c_idx, v], mv.alphas[c_idx, v])

            for t in range(T):
                out_alphas[t, front_idx] = cv2.resize(mv.alphas[t, front_idx], (out_s, out_s), interpolation=cv2.INTER_LINEAR)
                out_images[t, front_idx] = cv2.resize(mv.images[t, front_idx], (out_s, out_s), interpolation=cv2.INTER_AREA)
                for v in range(V):
                    if v == front_idx:
                        continue
                    out_images[t, v] = canon_rgb[v]
                    out_alphas[t, v] = canon_alp[v]
        else:
            for t in tqdm(range(T), desc="[Stage 1b] Multi-view image enhancement"):
                for v in range(V):
                    alp = cv2.resize(mv.alphas[t, v], (out_s, out_s), interpolation=cv2.INTER_LINEAR)
                    out_alphas[t, v] = alp
                    if skip_front_view and v == front_idx:
                        out_images[t, v] = cv2.resize(
                            mv.images[t, v], (out_s, out_s), interpolation=cv2.INTER_AREA
                        )
                    else:
                        out_images[t, v] = self._enhance_single(mv.images[t, v], mv.alphas[t, v])

        self.offload()
        return MultiViewSequence(
            images=out_images,
            alphas=out_alphas,
            azimuths=mv.azimuths,
            ortho_indices=mv.ortho_indices,
            canonical_idx=mv.canonical_idx,
            is_canonical_medoid=mv.is_canonical_medoid,
        )
