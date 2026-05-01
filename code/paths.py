"""Centralised path resolution.

In production these were hardcoded SCC paths. They are read from environment
variables so the code runs in any environment. Only the analysis scripts run
without them — training and evaluation need real data.
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_path(var: str, default: str | None = None) -> Path:
    v = os.environ.get(var, default)
    if v is None:
        raise RuntimeError(
            f"environment variable {var} is not set. "
            f"Set it to point at the corresponding asset on your machine."
        )
    return Path(v)


REPO_ROOT = Path(__file__).resolve().parent.parent

# Path to the third-party DiffusionDrive checkpoint repo (with `diffusiondrive_navsim_88p1_PDMS`
# and `kmeans_navsim_traj_20.npy` inside). See README "Reproducing training and evaluation".
DIFFUSIONDRIVE_DIR = lambda: _env_path("DIFFUSIONDRIVE_DIR")

# Path to the cloned navsim/DiffusionDrive python source tree (for `import navsim.*`).
DIFFUSIONDRIVE_SRC = lambda: _env_path("DIFFUSIONDRIVE_SRC")

# Bench2Drive `Extracted/` corpus root (see README).
BENCH2DRIVE_EXTRACTED = lambda: _env_path("BENCH2DRIVE_EXTRACTED")

# Pre-computed flow corpus root (raw_searaft / gt_dynamic).
FLOW_ROOT_RAW = lambda: _env_path("FLOW_ROOT_RAW")
FLOW_ROOT_GT  = lambda: _env_path("FLOW_ROOT_GT")

# Output checkpoint root.
CKPT_ROOT = lambda: _env_path("CKPT_ROOT", str(REPO_ROOT / "checkpoints"))

# Eval expert-data corpus root (per-tick NPZ frames + GT trajectories).
EXPERT_DATA_ROOT = lambda: _env_path("EXPERT_DATA_ROOT")
