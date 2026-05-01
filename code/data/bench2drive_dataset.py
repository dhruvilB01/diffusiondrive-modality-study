"""Bench2Drive dataset classes for the three ablation conditions.

Preprocessing spec (matches NAVSIM/DiffusionDrive training):

RGB
  Three Bench2Drive cameras (rgb_front_left, rgb_front, rgb_front_right),
  each 900x1600x3 uint8. Crop+stitch+resize via `code/utils/camera_stitching.py`.
  Output: (3, 256, 1024) float32 in [0, 1]. NO ImageNet mean/std (NAVSIM doesn't apply any).

SEG
  Three semantic-camera variants. CARLA writes the 28-class tag (0..28) into
  the R channel directly. Same crop+stitch (nearest interp), then 28->7 condensation
  via `code/utils/seg_utils.condense_seg`. Output: (256, 1024) torch.long in {0..6}.

FLOW
  Three SEA-RAFT NPZs at (2, 540, 960) fp16. Cropped at 0.6x indices,
  stitched, resized to (2, 256, 1024) and magnitude-rescaled.
  Source selectable via flow_source: "raw_searaft" (Stage 1) or "gt_dynamic"
  (production +Flow run uses gt_dynamic).

TRAJECTORY GT
  Future 8 poses at frames [t+5, t+10, ..., t+40] (Bench2Drive 10 Hz, stride
  5 = 0.5 s per step). Converted to ego-relative coords. Output (8, 3) =
  (x_rel, y_rel, theta_rel). Skip samples where (t+40) >= clip_length.

STATUS
  8-dim vector = [cmd one-hot (4), vx_body, vy_body, ax_body, ay_body],
  matching DiffusionDrive's 4+2+2 status encoding.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..paths import BENCH2DRIVE_EXTRACTED, FLOW_ROOT_RAW, FLOW_ROOT_GT
from ..utils.camera_stitching import (
    stitch_cameras, stitch_flow,
    TARGET_H, TARGET_W,
)
from ..utils.seg_utils import condense_seg


def _flow_root(flow_source: str) -> Path:
    if flow_source == "raw_searaft":
        return FLOW_ROOT_RAW()
    if flow_source == "gt_dynamic":
        return FLOW_ROOT_GT()
    raise ValueError(f"unknown flow_source {flow_source!r}; valid: raw_searaft, gt_dynamic")


DEFAULT_FLOW_SOURCE = "raw_searaft"

# Trajectory: 8 future poses at 0.5 s strides on 10 Hz data.
TRAJ_NUM_POSES      = 8
TRAJ_STRIDE_FRAMES  = 5
TRAJ_HORIZON_FRAMES = TRAJ_NUM_POSES * TRAJ_STRIDE_FRAMES   # 40

# DiffusionDrive expects a (1, 256, 256) lidar tensor; we feed zeros (decision
# documented in the paper's preprocessing notes).
LIDAR_H, LIDAR_W = 256, 256


def load_anno(path: Path) -> Dict:
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


def status_from_anno(anno: Dict) -> np.ndarray:
    """8-dim status: [cmd one-hot (4), speed, 0, ax, ay].

    Bench2Drive doesn't expose body-frame velocity directly; we feed `speed`
    (scalar forward magnitude) for vx_body and 0 for vy_body. The frozen
    status linear layer learns to interpret it.
    """
    cmd = int(anno.get("next_command", 4))
    cmd_one_hot = np.zeros(4, dtype=np.float32)
    if cmd == 1:    cmd_one_hot[0] = 1.0   # LEFT
    elif cmd == 2:  cmd_one_hot[1] = 1.0   # RIGHT
    elif cmd == 3:  cmd_one_hot[2] = 1.0   # STRAIGHT
    else:           cmd_one_hot[3] = 1.0   # LANEFOLLOW (4) or lane-change (5/6)
    speed = float(anno.get("speed", 0.0))
    acc = anno.get("acceleration", [0.0, 0.0, 0.0])
    return np.concatenate([cmd_one_hot,
                           np.array([speed, 0.0, float(acc[0]), float(acc[1])],
                                    dtype=np.float32)])


def ego_relative_trajectory(strided_annos: List[Dict]) -> np.ndarray:
    """List of TRAJ_NUM_POSES+1 strided annos -> (8, 3) ego-relative trajectory.

    Bench2Drive uses CARLA's left-handed world frame (+X east, +Y south, yaw
    measured clockwise from above). DiffusionDrive/NAVSIM use a right-handed ego
    frame (+x forward, +y left, CCW positive). The conversion needs:
      (1) th_eff = th0 - pi/2  to align forward motion with ego +x
      (2) sign flip on lateral y_rel (CARLA +Y south = NAVSIM -y when facing world +X)
      (3) sign flip on rotation delta (CARLA yaw CW vs NAVSIM CCW)
    """
    assert len(strided_annos) == TRAJ_NUM_POSES + 1
    ref = strided_annos[0]
    x0, y0, th0 = float(ref["x"]), float(ref["y"]), float(ref["theta"])
    th_eff = th0 - math.pi / 2.0
    cos_t, sin_t = math.cos(th_eff), math.sin(th_eff)
    traj = np.zeros((TRAJ_NUM_POSES, 3), dtype=np.float32)
    for k in range(TRAJ_NUM_POSES):
        fut = strided_annos[k + 1]
        dx = float(fut["x"]) - x0
        dy = float(fut["y"]) - y0
        x_rel =  cos_t * dx + sin_t * dy
        y_rel =  sin_t * dx - cos_t * dy
        dth = float(fut["theta"]) - th0
        dth = (dth + math.pi) % (2 * math.pi) - math.pi
        dth = -dth
        traj[k, 0] = x_rel
        traj[k, 1] = y_rel
        traj[k, 2] = dth
    return traj


class Bench2DriveBase(Dataset):
    """Frame-level indexing over a list of clip stems.

    The valid-index pool excludes:
      - clips with fewer than (TRAJ_HORIZON_FRAMES + 1) RGB frames
      - frame indices idx where idx + TRAJ_HORIZON_FRAMES >= n_frames
      - flow datasets: frame index 0 (no incoming flow)
      - frames whose anno carries NaN/None x/y/theta (rare CARLA artefact)
    """
    def __init__(self, clip_stems: List[str], *, require_flow: bool = False,
                 require_seg: bool = False, flow_source: str = DEFAULT_FLOW_SOURCE):
        super().__init__()
        self.clip_stems = list(clip_stems)
        self.require_flow = require_flow
        self.require_seg  = require_seg
        self.flow_source  = flow_source
        self.flow_root    = _flow_root(flow_source) if require_flow else None
        self._build_index()

    def _build_index(self):
        self.index: List[Tuple[str, int]] = []
        self._nan_frames_dropped = 0
        extracted_root = BENCH2DRIVE_EXTRACTED()
        for stem in self.clip_stems:
            clip_root = extracted_root / stem
            rgb_dirs = [clip_root / "camera" / c
                        for c in ("rgb_front_left", "rgb_front", "rgb_front_right")]
            if not all(d.is_dir() for d in rgb_dirs):
                continue
            if self.require_seg:
                seg_dirs = [clip_root / "camera" / c
                            for c in ("semantic_front_left", "semantic_front",
                                      "semantic_front_right")]
                if not all(d.is_dir() for d in seg_dirs):
                    continue
            if self.require_flow:
                flow_dirs = [self.flow_root / stem / sub
                             for sub in ("front_left", "front", "front_right")]
                if not all(d.is_dir() for d in flow_dirs):
                    continue

            n_frames = len(list(rgb_dirs[1].glob("*.jpg")))
            if n_frames < TRAJ_HORIZON_FRAMES + 1:
                continue

            anno_dir = clip_root / "anno"
            bad_frames = set()
            for f in anno_dir.glob("*.json.gz"):
                try:
                    with gzip.open(f, "rt") as fh:
                        a = json.load(fh)
                except Exception:
                    bad_frames.add(int(f.stem.split(".")[0]))
                    continue
                x, y, th = a.get("x"), a.get("y"), a.get("theta")
                if (x is None or y is None or th is None
                    or not math.isfinite(x) or not math.isfinite(y)
                    or not math.isfinite(th)):
                    bad_frames.add(int(f.stem.split(".")[0]))

            start = 1 if self.require_flow else 0
            end = n_frames - TRAJ_HORIZON_FRAMES
            for i in range(start, end):
                strided_frames = {i + k * TRAJ_STRIDE_FRAMES
                                  for k in range(TRAJ_NUM_POSES + 1)}
                if strided_frames & bad_frames:
                    self._nan_frames_dropped += 1
                    continue
                self.index.append((stem, i))

    def __len__(self):
        return len(self.index)

    def _load_rgb_triplet(self, stem: str, idx: int):
        clip_root = BENCH2DRIVE_EXTRACTED() / stem
        out = []
        for cam in ("rgb_front_left", "rgb_front", "rgb_front_right"):
            p = clip_root / "camera" / cam / f"{idx:05d}.jpg"
            img = cv2.imread(str(p))
            if img is None:
                raise RuntimeError(f"cv2 failed to read {p}")
            out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return tuple(out)

    def _load_seg_triplet(self, stem: str, idx: int):
        clip_root = BENCH2DRIVE_EXTRACTED() / stem
        out = []
        for cam in ("semantic_front_left", "semantic_front", "semantic_front_right"):
            p = clip_root / "camera" / cam / f"{idx:05d}.png"
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise RuntimeError(f"cv2 failed to read {p}")
            if img.ndim == 3:
                img = img[..., 2]   # CARLA seg: class tag in R, BGR -> index 2
            out.append(img)
        return tuple(out)

    def _load_flow_triplet(self, stem: str, idx: int):
        clip_flow = self.flow_root / stem
        fn = f"flow_{idx - 1:05d}.npz"
        out = []
        for sub in ("front_left", "front", "front_right"):
            p = clip_flow / sub / fn
            if not p.exists():
                raise FileNotFoundError(
                    f"Flow file missing: {p}  (flow_source={self.flow_source!r})."
                )
            with np.load(p) as npz:
                out.append(npz["flow"].astype(np.float32))
        return tuple(out)

    def _common(self, stem: str, idx: int) -> Dict:
        l0, f0, r0 = self._load_rgb_triplet(stem, idx)
        stitched = stitch_cameras(l0, f0, r0, interp="bilinear")
        rgb = torch.from_numpy(stitched).permute(2, 0, 1).float() / 255.0

        anno_dir = BENCH2DRIVE_EXTRACTED() / stem / "anno"
        annos = [load_anno(anno_dir / f"{idx + k * TRAJ_STRIDE_FRAMES:05d}.json.gz")
                 for k in range(TRAJ_NUM_POSES + 1)]
        gt_traj = ego_relative_trajectory(annos)
        status  = status_from_anno(annos[0])

        assert rgb.shape == (3, TARGET_H, TARGET_W)
        return {
            "rgb": rgb,
            "lidar": torch.zeros(1, LIDAR_H, LIDAR_W, dtype=torch.float32),
            "status": torch.from_numpy(status),
            "gt_traj": torch.from_numpy(gt_traj),
            "meta": {"clip": stem, "frame_idx": idx},
        }


class RGBOnlyDataset(Bench2DriveBase):
    def __init__(self, clip_stems):
        super().__init__(clip_stems, require_flow=False, require_seg=False)

    def __getitem__(self, i):
        stem, idx = self.index[i]
        return self._common(stem, idx)


class RGBSegDataset(Bench2DriveBase):
    def __init__(self, clip_stems):
        super().__init__(clip_stems, require_flow=False, require_seg=True)

    def __getitem__(self, i):
        stem, idx = self.index[i]
        out = self._common(stem, idx)
        sl, sf, sr = self._load_seg_triplet(stem, idx)
        stitched_seg28 = stitch_cameras(sl, sf, sr, interp="nearest")
        stitched_seg7  = condense_seg(stitched_seg28)
        out["seg"] = torch.from_numpy(stitched_seg7).long()
        assert out["seg"].shape == (TARGET_H, TARGET_W)
        assert out["seg"].max() <= 6 and out["seg"].min() >= 0
        return out


class RGBFlowDataset(Bench2DriveBase):
    def __init__(self, clip_stems, flow_source: str = DEFAULT_FLOW_SOURCE):
        super().__init__(clip_stems, require_flow=True, require_seg=False,
                         flow_source=flow_source)

    def __getitem__(self, i):
        stem, idx = self.index[i]
        out = self._common(stem, idx)
        fl, ff, fr = self._load_flow_triplet(stem, idx)
        out["flow"] = stitch_flow(fl, ff, fr)
        assert out["flow"].shape == (2, TARGET_H, TARGET_W)
        return out


def build_datasets(condition: str, splits_json: str,
                   subset_train: int = 0, subset_val: int = 0,
                   flow_source: str = DEFAULT_FLOW_SOURCE):
    with open(splits_json) as fh:
        splits = json.load(fh)
    train_clips = splits["train"]
    val_clips   = splits["val"]
    if subset_train: train_clips = train_clips[:subset_train]
    if subset_val:   val_clips   = val_clips[:subset_val]
    cls_map = {"rgb": RGBOnlyDataset,
               "seg": RGBSegDataset,        "segspade": RGBSegDataset,
               "flow": RGBFlowDataset,      "flowspade": RGBFlowDataset}
    cls = cls_map[condition]
    if cls is RGBFlowDataset:
        return (cls(train_clips, flow_source=flow_source),
                cls(val_clips,   flow_source=flow_source))
    return cls(train_clips), cls(val_clips)
