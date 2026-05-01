"""Eval-side dataset over pre-collected per-tick NPZs.

For open-loop evaluation we run each model on already-rendered frames from
PDM-Lite expert rollouts on 32 CARLA routes (12 bench2drive + 12 fail2drive +
8 leaderboard 2.0). The expert collector saves one NPZ per tick:

    expert_data_root/<route>/frames/<tick:05d>.npz
        rgb_stitched   (256, 1024, 3) uint8
        seg_stitched   (256, 1024)    uint8 in [0, 6]
        flow_stitched  (2, 256, 1024) fp16
        speed_mps      ()             fp32
        sim_time_s     ()             fp32

    expert_data_root/<route>/gt_trajectories.npz
        gt_traj_ego           (N, 8, 3) fp32   PDM-Lite achieved future poses
        incomplete_horizon    (N,) bool
        stationary            (N,) bool
        has_walker            (N,) bool
        has_close_vehicle     (N,) bool
        motion_magnitude      (N,) fp32
        flow_nz_pct           (N,) fp32
        pose_speed            (N,) fp32
        sim_time_s            (N,) fp32
        scenario_phase        (N,) str
        expert_throttle/brake/steer  (N,) fp32

This module provides a thin iterator. The full eval driver is
`code/eval_open_loop.py`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import numpy as np


class CarlaRouteFrames:
    """Iterate per-tick NPZs in one route directory.

    Yields dicts shaped for `code/eval_open_loop.py`:
      tick, rgb_np (256, 1024, 3) uint8, seg_np / flow_np (optional),
      speed_mps, sim_time_s.
    """

    def __init__(self, route_dir: Path, *, want_seg: bool = False,
                 want_flow: bool = False):
        self.route_dir = Path(route_dir)
        self.want_seg = want_seg
        self.want_flow = want_flow
        self._frame_paths = sorted((self.route_dir / "frames").glob("*.npz"))

    def __len__(self) -> int:
        return len(self._frame_paths)

    def gt(self) -> dict:
        gt_path = self.route_dir / "gt_trajectories.npz"
        if not gt_path.exists():
            raise FileNotFoundError(gt_path)
        return dict(np.load(gt_path))

    def __iter__(self) -> Iterator[dict]:
        for tick, p in enumerate(self._frame_paths):
            d = np.load(p)
            out = {
                "tick": tick,
                "rgb_np": d["rgb_stitched"],
                "speed_mps": float(d["speed_mps"]),
                "sim_time_s": float(d["sim_time_s"]) if "sim_time_s" in d.files else float("nan"),
            }
            if self.want_seg:
                out["seg_np"] = d["seg_stitched"]
            if self.want_flow:
                out["flow_np"] = d["flow_stitched"]
            yield out
