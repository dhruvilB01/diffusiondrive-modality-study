"""Live GT semantic segmentation pipeline for closed-loop inference.

CARLA's `sensor.camera.semantic_segmentation` returns a BGRA frame with the raw
0..28 CARLA class tag in the R channel (B and G are 0; A is 255). We unpack
that, stitch with NEAREST interpolation (categorical → no fractional pixels),
condense 28 → 7 classes via the same LUT used at training time, and emit a
(H=256, W=1024) torch.long class index map.

The model (SegFiLM / SegSPADE) takes this `seg` tensor directly — both classes
do their own one-hot / embedding lookup internally, so we do NOT one-hot here.

Bit-identity with training (`RGBSegDataset.__getitem__`) is critical:
  - same 28→7 LUT (`condense_seg`)
  - same crop windows + nearest resize (`stitch_cameras(..., interp="nearest")`)
  - same final shape and dtype (256, 1024) torch.long in [0, 6]
"""
from __future__ import annotations
import numpy as np
import torch

from code.utils.camera_stitching import stitch_cameras, TARGET_H, TARGET_W
from code.utils.seg_utils import condense_seg


def carla_seg_bgra_to_class_map(bgra: np.ndarray) -> np.ndarray:
    """CARLA semantic_segmentation BGRA frame → (H, W) uint8 class IDs in [0, 28].

    CARLA writes the class tag into the R channel of an unconverted seg frame.
    BGRA layout means R is index 2.
    """
    assert bgra.ndim == 3 and bgra.shape[-1] == 4, \
        f"expected (H, W, 4) BGRA, got {bgra.shape}"
    return bgra[:, :, 2].copy()       # R channel = CARLA class tag


def stitch_seg_triplet(left_28: np.ndarray, front_28: np.ndarray,
                       right_28: np.ndarray) -> np.ndarray:
    """Stitch three (900, 1600) uint8 class-ID maps using TRAINING-TIME stitch.

    Returns (256, 1024) uint8 still in 0..28 (condensation happens AFTER stitch
    in training; we mirror that order exactly).
    """
    return stitch_cameras(left_28, front_28, right_28, interp="nearest")


def seg_triplet_to_model_tensor(left_bgra: np.ndarray, front_bgra: np.ndarray,
                                right_bgra: np.ndarray, device: str = "cuda:0",
                                ) -> torch.Tensor:
    """End-to-end: 3 BGRA frames → (1, 256, 1024) long tensor on `device`.

    Mirrors RGBSegDataset.__getitem__:
      _load_seg_triplet (read R channel) → stitch (nearest) → condense (LUT) → torch.long
    """
    sl = carla_seg_bgra_to_class_map(left_bgra)
    sf = carla_seg_bgra_to_class_map(front_bgra)
    sr = carla_seg_bgra_to_class_map(right_bgra)
    stitched_28 = stitch_seg_triplet(sl, sf, sr)            # (256, 1024) uint8, 0..28
    seg_7       = condense_seg(stitched_28)                  # (256, 1024) uint8, 0..6
    assert seg_7.shape == (TARGET_H, TARGET_W)
    assert seg_7.max() <= 6 and seg_7.min() >= 0, \
        f"unexpected 7-class range [{seg_7.min()}, {seg_7.max()}] from input tags " \
        f"{np.unique(stitched_28)[:10]}..."
    return torch.from_numpy(seg_7).long().unsqueeze(0).to(device, non_blocking=True)
