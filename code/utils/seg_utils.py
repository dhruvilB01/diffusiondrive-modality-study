"""28-class CARLA semantic-tag → 7 condensed-class condensation.

Authoritative LUT used at training time. The 7 condensed classes were chosen
to retain road / sidewalk / vehicle / pedestrian / lane-mark / vegetation / sky
groupings while collapsing rarely-distinguishing fine categories.
"""
from __future__ import annotations

import numpy as np


# CARLA tag (0..28) → condensed class (0..6).
SEG_28_TO_7 = {
    0: 0, 1: 1, 2: 0, 3: 5, 4: 5, 5: 5, 6: 5, 7: 5, 8: 5, 9: 0,
    10: 0, 11: 6, 12: 4, 13: 3, 14: 3, 15: 3, 16: 3, 17: 3, 18: 3, 19: 3,
    20: 5, 21: 5, 22: 0, 23: 0, 24: 2, 25: 0, 26: 5, 27: 0, 28: 5,
}
NUM_CONDENSED_CLASSES = 7
_MAX_CARLA_TAG = 28

_LUT = np.zeros(_MAX_CARLA_TAG + 1, dtype=np.uint8)
for k, v in SEG_28_TO_7.items():
    _LUT[k] = v


def condense_seg(seg28: np.ndarray) -> np.ndarray:
    """28-class CARLA tags → 7 condensed classes via LUT lookup."""
    s = np.clip(seg28, 0, _MAX_CARLA_TAG).astype(np.uint8)
    return _LUT[s]
