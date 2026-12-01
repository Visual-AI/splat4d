"""Pure-PyTorch/NumPy camera geometry utilities matching LGM/L4GM and MV-Adapter conventions."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def safe_normalize_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, eps)


def safe_normalize_pt(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / torch.clamp(torch.norm(x, dim=-1, keepdim=True), min=eps)


def look_at(campos: np.ndarray, target: np.ndarray, opengl: bool = True) -> np.ndarray:
    """Construct camera-to-world rotation matrix matching kiui.cam.look_at."""
    if not opengl:
        forward_vector = safe_normalize_np(target - campos)
        up_vector = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right_vector = safe_normalize_np(np.cross(forward_vector, up_vector))
        up_vector = safe_normalize_np(np.cross(right_vector, forward_vector))
    else:
        forward_vector = safe_normalize_np(campos - target)
        up_vector = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right_vector = safe_normalize_np(np.cross(up_vector, forward_vector))
        up_vector = safe_normalize_np(np.cross(forward_vector, right_vector))
    return np.stack([right_vector, up_vector, forward_vector], axis=1).astype(np.float32)


def orbit_camera(
    elevation: float,
    azimuth: float,
    radius: float = 1.5,
    is_degree: bool = True,
    target: np.ndarray | None = None,
    opengl: bool = True,
) -> np.ndarray:
    """Construct orbital camera-to-world matrix matching LGM/L4GM (kiui.cam.orbit_camera).

    Convention (Y-up, OpenGL):
      azimuth=0   -> (0, 0, +r) front
      azimuth=90  -> (+r, 0, 0) viewer-right side
      azimuth=180 -> (0, 0, -r) back
      azimuth=270 -> (-r, 0, 0) viewer-left side
    """
    if is_degree:
        elevation = np.deg2rad(elevation)
        azimuth = np.deg2rad(azimuth)
    x = radius * np.cos(elevation) * np.sin(azimuth)
    y = -radius * np.sin(elevation)
    z = radius * np.cos(elevation) * np.cos(azimuth)
    if target is None:
        target = np.zeros(3, dtype=np.float32)
    campos = np.array([x, y, z], dtype=np.float32) + target
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = look_at(campos, target, opengl=opengl)
    T[:3, 3] = campos
    return T


def get_rays(
    pose: torch.Tensor, h: int, w: int, fovy: float, opengl: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute ray origins and normalized directions for LGM/L4GM Plucker embeddings."""
    x, y = torch.meshgrid(
        torch.arange(w, device=pose.device, dtype=torch.float32),
        torch.arange(h, device=pose.device, dtype=torch.float32),
        indexing="xy",
    )
    x = x.flatten()
    y = y.flatten()

    cx = w * 0.5
    cy = h * 0.5
    focal = h * 0.5 / np.tan(0.5 * np.deg2rad(fovy))

    camera_dirs = F.pad(
        torch.stack(
            [
                (x - cx + 0.5) / focal,
                (y - cy + 0.5) / focal * (-1.0 if opengl else 1.0),
            ],
            dim=-1,
        ),
        (0, 1),
        value=(-1.0 if opengl else 1.0),
    )

    rays_d = camera_dirs @ pose[:3, :3].transpose(0, 1)
    rays_o = pose[:3, 3].unsqueeze(0).expand_as(rays_d)
    rays_o = rays_o.view(h, w, 3)
    rays_d = safe_normalize_pt(rays_d).view(h, w, 3)
    return rays_o, rays_d


def build_lgm_plucker_rays(
    azimuths: Sequence[float] = (0.0, 90.0, 180.0, 270.0),
    elevation: float = 0.0,
    radius: float = 1.5,
    image_size: int = 256,
    fovy: float = 49.1,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Build Plucker ray embeddings [V, 6, H, W] matching LGM / L4GM exact convention."""
    cam_poses = np.stack(
        [orbit_camera(elevation, azi, radius=radius, opengl=True) for azi in azimuths],
        axis=0,
    )
    cam_poses_t = torch.from_numpy(cam_poses).float()

    rays_list = []
    for i in range(cam_poses_t.shape[0]):
        rays_o, rays_d = get_rays(cam_poses_t[i], image_size, image_size, fovy, opengl=True)
        plucker = torch.cat([torch.cross(rays_o, rays_d, dim=-1), rays_d], dim=-1)
        rays_list.append(plucker)
    return torch.stack(rays_list, dim=0).permute(0, 3, 1, 2).contiguous().to(device)


def build_gsplat_cameras(
    azimuths: Sequence[float],
    elevations: Sequence[float] | float = 0.0,
    radius: float = 1.5,
    fovy: float = 49.1,
    image_size: int = 512,
    device: str | torch.device = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return gsplat-ready world-to-camera viewmats [V, 4, 4] and intrinsics Ks [V, 3, 3].

    Matches the exact OpenGL->OpenCV flip used in L4GM's GaussianRenderer:
      cam_poses[:, :3, 1:3] *= -1
      viewmat = inverse(cam_poses)
    """
    if isinstance(elevations, (int, float)):
        elevations = [float(elevations)] * len(azimuths)

    c2ws = np.stack(
        [
            orbit_camera(elev, azi, radius=radius, opengl=True)
            for elev, azi in zip(elevations, azimuths)
        ],
        axis=0,
    )
    c2ws_t = torch.from_numpy(c2ws).float().to(device)
    c2ws_t[:, :3, 1:3] *= -1.0  # OpenGL -> OpenCV camera axes for gsplat
    viewmats = torch.inverse(c2ws_t)  # [V, 4, 4]

    tan_half_fov = math.tan(0.5 * math.radians(fovy))
    f = image_size / (2.0 * tan_half_fov)
    K = torch.tensor(
        [[f, 0.0, image_size * 0.5], [0.0, f, image_size * 0.5], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    Ks = K.unsqueeze(0).expand(len(azimuths), -1, -1).contiguous()
    return viewmats, Ks


def build_mvadapter_plucker_ortho(
    azimuth_deg: Sequence[float],
    elevation_deg: Sequence[float] | float = 0.0,
    distance: float = 1.8,
    image_size: int = 768,
    device: str | torch.device = "cuda",
) -> torch.Tensor:
    """Pure-PyTorch MV-Adapter orthographic Plucker control images [V, 6, H, W] in [0, 1].

    Reproduces MV-Adapter's `get_orthogonal_camera` + `get_plucker_embeds_from_cameras_ortho`
    without requiring nvdiffrast.
    """
    num_views = len(azimuth_deg)
    if isinstance(elevation_deg, (int, float)):
        elevation_deg = [float(elevation_deg)] * num_views

    # MV-Adapter uses azimuth_deg = [x - 90 for x in azis] in Z-up Blender coordinates
    az = torch.tensor([x - 90.0 for x in azimuth_deg], dtype=torch.float32, device=device) * math.pi / 180.0
    el = torch.tensor(elevation_deg, dtype=torch.float32, device=device) * math.pi / 180.0
    dist = torch.full((num_views,), float(distance), dtype=torch.float32, device=device)

    cam_pos = torch.stack(
        [
            dist * torch.cos(el) * torch.cos(az),
            dist * torch.cos(el) * torch.sin(az),
            dist * torch.sin(el),
        ],
        dim=-1,
    )
    center = torch.zeros_like(cam_pos)
    up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=device).unsqueeze(0).repeat(num_views, 1)
    lookat = F.normalize(center - cam_pos, dim=-1)
    right = F.normalize(torch.cross(lookat, up, dim=-1), dim=-1)
    up = F.normalize(torch.cross(right, lookat, dim=-1), dim=-1)

    c2w3x4 = torch.cat([torch.stack([right, up, -lookat], dim=-1), cam_pos[:, :, None]], dim=-1)
    c2w = torch.cat([c2w3x4, torch.zeros_like(c2w3x4[:, :1])], dim=1)
    c2w[:, 3, 3] = 1.0

    plucker_list: List[torch.Tensor] = []
    z_vec = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=device)
    for cam_matrix in c2w:
        w2c = cam_matrix.inverse()
        w2c[1, :] *= -1.0
        w2c[2, :] *= -1.0
        R, T = w2c[:3, :3], w2c[:3, 3]
        c_pos = -R.T @ T
        v_dir = R.T @ z_vec
        c_pos = F.normalize(c_pos, dim=0)
        plucker = torch.cat([v_dir, c_pos], dim=0).view(6, 1, 1).expand(6, image_size, image_size).contiguous()
        plucker_list.append(plucker)

    plucker_embeds = torch.stack(plucker_list, dim=0)
    return ((plucker_embeds + 1.0) / 2.0).clamp(0.0, 1.0)
