"""Three-camera panoramic stitch matching NAVSIM/DiffusionDrive's transfuser pipeline.

Source cameras (Bench2Drive layout):
  rgb_front_left, rgb_front, rgb_front_right     each 900 x 1600 x 3 uint8
  semantic_*  variants                            each 900 x 1600    uint8

Crop windows (verbatim from NAVSIM's transfuser_features.py):
  l0 = img[28:872, 416:1184]    ->  844 x  768
  f0 = img[28:872, :]           ->  844 x 1600
  r0 = img[28:872, 416:1184]    ->  844 x  768

Concat axis=1 -> 844 x 3136, resize to (256, 1024) bilinear (RGB) or nearest (seg).

The flow analogue scales every dimension by 0.6 because SEA-RAFT was run at
540 x 960 (a 0.6x downsample of the 900 x 1600 source). After spatial resize,
flow MAGNITUDES must be rescaled by the same ratio as the spatial dims, or
motion is quantitatively wrong relative to the new pixel grid.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F


# RGB / seg crop windows on the 900x1600 source.
CROP_ROW_LO, CROP_ROW_HI = 28, 872       # height 844
CROP_COL_LO, CROP_COL_HI = 416, 1184     # width 768 (l0/r0 only)

# Flow crop windows on the 540x960 source (0.6x both axes).
FLOW_CROP_ROW_LO, FLOW_CROP_ROW_HI = 17, 523     # height 506
FLOW_CROP_COL_LO, FLOW_CROP_COL_HI = 250, 710    # width 460

# Stitched dimensions before resize.
STITCH_H, STITCH_W = 844, 3136
STITCH_FLOW_H, STITCH_FLOW_W = 506, 1880

# Final model input.
TARGET_H, TARGET_W = 256, 1024


def stitch_cameras(l0: np.ndarray, f0: np.ndarray, r0: np.ndarray, *,
                   interp: str = "bilinear") -> np.ndarray:
    """Apply NAVSIM crop windows, concat axis=1, resize to 256x1024.

    Args:
        l0, f0, r0: uint8 arrays of shape (900, 1600, C) for RGB or
                    (900, 1600) for seg. Same source resolution and dtype.
        interp: 'bilinear' for RGB (cv2.INTER_LINEAR), 'nearest' for seg.
    """
    assert l0.shape[0] == 900 and l0.shape[1] == 1600, f"l0 source shape {l0.shape}"
    assert f0.shape[0] == 900 and f0.shape[1] == 1600, f"f0 source shape {f0.shape}"
    assert r0.shape[0] == 900 and r0.shape[1] == 1600, f"r0 source shape {r0.shape}"

    l0c = l0[CROP_ROW_LO:CROP_ROW_HI, CROP_COL_LO:CROP_COL_HI]
    f0c = f0[CROP_ROW_LO:CROP_ROW_HI, :]
    r0c = r0[CROP_ROW_LO:CROP_ROW_HI, CROP_COL_LO:CROP_COL_HI]
    stitched = np.concatenate([l0c, f0c, r0c], axis=1)
    assert stitched.shape[0] == STITCH_H and stitched.shape[1] == STITCH_W

    interp_code = cv2.INTER_NEAREST if interp == "nearest" else cv2.INTER_LINEAR
    return cv2.resize(stitched, (TARGET_W, TARGET_H), interpolation=interp_code)


def stitch_flow(fl: np.ndarray, ff: np.ndarray, fr: np.ndarray) -> torch.Tensor:
    """Three (2, 540, 960) flow arrays → (2, 256, 1024) float16, magnitudes rescaled.

    Flow vectors are pixels-per-frame. After spatial resize, magnitudes must be
    scaled by the same ratio as the spatial dims, or motion is quantitatively
    wrong on the new pixel grid.
    """
    assert fl.shape == ff.shape == fr.shape == (2, 540, 960)

    fl_c = fl[:, FLOW_CROP_ROW_LO:FLOW_CROP_ROW_HI, FLOW_CROP_COL_LO:FLOW_CROP_COL_HI]
    ff_c = ff[:, FLOW_CROP_ROW_LO:FLOW_CROP_ROW_HI, :]
    fr_c = fr[:, FLOW_CROP_ROW_LO:FLOW_CROP_ROW_HI, FLOW_CROP_COL_LO:FLOW_CROP_COL_HI]
    stitched = np.concatenate([fl_c, ff_c, fr_c], axis=2)         # (2, 506, 1880)
    assert stitched.shape == (2, STITCH_FLOW_H, STITCH_FLOW_W)

    # Multi-channel bilinear resize (cv2.resize doesn't natively handle (2,H,W))
    t = torch.from_numpy(stitched.astype(np.float32)).unsqueeze(0)
    t = F.interpolate(t, size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False)
    t = t.squeeze(0)

    # u (horizontal) by width ratio; v (vertical) by height ratio.
    t[0] = t[0] * (TARGET_W / STITCH_FLOW_W)   # 1024 / 1880
    t[1] = t[1] * (TARGET_H / STITCH_FLOW_H)   # 256 / 506
    return t.to(torch.float16)
