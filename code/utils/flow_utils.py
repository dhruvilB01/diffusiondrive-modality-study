"""Residual / GT-dynamic optical-flow synthesis from CARLA agent poses.

Two flow sources were used in this study:

  raw_searaft  — SEA-RAFT optical flow estimated from RGB pairs. Known to
                 systematically under-estimate on CARLA synthetic imagery
                 (60-80 % of physics-predicted magnitude, quantified in the
                 paper's preprocessing notes).

  gt_dynamic   — Flow synthesised from ground-truth agent poses + depth.
                 Static pixels are exactly 0 by construction; moving-agent
                 pixels carry physically-correct rigid motion. No domain-shift
                 bias. This is what the production +Flow run uses.

The full GT-dynamic synthesiser is large (CARLA actor introspection, depth
back-projection, OBB rasterisation). The minimal interface is below; for the
production code see `code/agents/diffusiondrive_agent.py` and the offline
preprocessor referenced in the paper.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


FLOW_H, FLOW_W = 540, 960            # SEA-RAFT working resolution
IMG_H,  IMG_W  = 900, 1600           # source camera resolution
SCALE          = FLOW_W / IMG_W      # 0.6 — used to rescale intrinsics

NEAR_CLIP        = 0.5
RELIABLE_NEAR    = 0.5
RELIABLE_FAR     = 30.0
DEPTH_SATURATED  = 255
DEPTH_OBB_TOL    = 0.5

CAMERAS = ("front", "front_left", "front_right")
SKIP_CLASSES = {"ego_vehicle"}


def convert_carla_depth(bgra: np.ndarray) -> np.ndarray:
    """Bench2Drive's CARLA-depth decoder. BGRA-encoded depth -> fp16 meters in [0, 1000].

    CARLA encodes depth into the RGB channels:  d = R*65536 + G*256 + B,
    normalised by the 24-bit max, then scaled to 1000 m.
    """
    data = bgra.astype(np.float16)
    normalised = np.dot(data, [65536.0, 256.0, 1.0])
    normalised /= (256 * 256 * 256 - 1)
    return normalised * 1000


def build_pinhole_intrinsics(width: int, height: int, fov_deg: float) -> np.ndarray:
    """Standard pinhole intrinsic from horizontal FOV (degrees)."""
    fx = fy = (width / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0.0, cx],
                     [0.0, fy, cy],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def scale_intrinsics(K_orig: np.ndarray, scale: float = SCALE) -> np.ndarray:
    """Scale a pinhole K by the same ratio as the spatial resize."""
    K = K_orig.copy()
    K[0, 0] *= scale
    K[1, 1] *= scale
    K[0, 2] *= scale
    K[1, 2] *= scale
    return K


def cube_vertices(center: Tuple[float, float, float],
                  extent: Tuple[float, float, float]) -> List[Tuple[float, float, float]]:
    """Bench2Drive bounding-box vertex order. Bit 0 = sign(z), bit 1 = sign(y), bit 2 = sign(x)."""
    cx, cy, cz = center
    x, y, z = extent
    return [
        (cx + x, cy + y, cz + z), (cx + x, cy + y, cz - z),
        (cx + x, cy - y, cz + z), (cx + x, cy - y, cz - z),
        (cx - x, cy + y, cz + z), (cx - x, cy + y, cz - z),
        (cx - x, cy - y, cz + z), (cx - x, cy - y, cz - z),
    ]
