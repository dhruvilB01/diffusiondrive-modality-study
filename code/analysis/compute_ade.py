"""ADE / FDE computation.

ADE (Average Displacement Error): mean over the prediction horizon of the
per-waypoint Euclidean distance between predicted (x, y) and ground-truth (x, y).

FDE (Final Displacement Error): the same distance at the last waypoint.

Per-frame ADE values are pre-computed by `code/eval_open_loop.py` and stored
in `data/modality_rollup.csv`. This module is the reusable kernel — call
`per_waypoint_l2()` if you have raw (8, 3) prediction + ground-truth tensors.
"""
from __future__ import annotations

import numpy as np


def per_waypoint_l2(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """(8, 3) pred + (8, 3) gt -> (8,) per-waypoint xy L2 distance.

    Only the (x, y) components are scored — theta is part of the pose tuple
    but not penalised in the ADE convention used by NAVSIM.
    """
    diff = pred[:, :2] - gt[:, :2]
    return np.linalg.norm(diff, axis=1)


def compute_ade_fde(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Returns ADE, FDE, per-waypoint L2 at wp1/wp4/wp8, and a valid count.

    Rows in `gt` with NaN in either x or y are treated as missing (incomplete
    horizon at the end of a route) and excluded from the ADE mean.
    """
    valid = ~np.isnan(gt[:, :2]).any(axis=1)
    if not valid.any():
        return {"ADE": float("nan"), "FDE": float("nan"),
                "L2_wp1": float("nan"), "L2_wp4": float("nan"),
                "L2_wp8": float("nan"), "n_valid_wp": 0}
    l2 = per_waypoint_l2(pred, gt)
    l2_v = l2[valid]
    return {
        "ADE": float(l2_v.mean()),
        "FDE": float(l2_v[-1]) if valid[-1] else float("nan"),
        "L2_wp1": float(l2[0]) if valid[0] else float("nan"),
        "L2_wp4": float(l2[3]) if valid[3] else float("nan"),
        "L2_wp8": float(l2[7]) if valid[7] else float("nan"),
        "n_valid_wp": int(valid.sum()),
    }
