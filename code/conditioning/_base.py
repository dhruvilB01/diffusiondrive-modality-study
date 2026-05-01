"""Frozen-backbone wrapper shared by every conditioning variant.

DiffusionDrive's V2TransfuserModel is loaded with its 88.1-PDMS pretrained
weights. Every parameter is frozen except the trajectory head, which dispatches
on `self.training`:
  - train mode -> forward_train (noise-prediction + LossComputer)
  - eval  mode -> forward_test  (DDIM inference)

Conditioning variants register a forward hook on `image_encoder.layer2` (the
128-channel, 1/8-resolution ResNet-34 stage) and modulate that feature map
based on the auxiliary signal supplied per batch.
"""
from __future__ import annotations

import sys
from typing import Dict, Optional

import torch
import torch.nn as nn

from ..paths import DIFFUSIONDRIVE_DIR, DIFFUSIONDRIVE_SRC


# Target for fusion hook: ResNet-34 image_encoder stage that outputs 128 channels
# at roughly 1/8 spatial resolution. For 256x1024 input this is (B, 128, 32, 128).
FUSION_CHANNELS = 128
LAYER2_HW = (32, 128)
CKPT_PREFIX = "agent._transfuser_model."


def _import_diffusiondrive():
    """Import navsim's V2TransfuserModel + TransfuserConfig from the cloned src tree."""
    src = str(DIFFUSIONDRIVE_SRC())
    if src not in sys.path:
        sys.path.insert(0, src)
    from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig  # type: ignore
    from navsim.agents.diffusiondrive.transfuser_model_v2 import V2TransfuserModel  # type: ignore
    return TransfuserConfig, V2TransfuserModel


def load_frozen_diffusiondrive():
    """Instantiate V2TransfuserModel and load pretrained weights.

    All parameters frozen, model in eval mode. Caller unfreezes the trajectory head.
    """
    TransfuserConfig, V2TransfuserModel = _import_diffusiondrive()
    cfg = TransfuserConfig()
    ckpt_dir = DIFFUSIONDRIVE_DIR()
    cfg.plan_anchor_path = str(ckpt_dir / "kmeans_navsim_traj_20.npy")
    cfg.bkb_path = ""
    model = V2TransfuserModel(cfg)
    sd = torch.load(str(ckpt_dir / "diffusiondrive_navsim_88p1_PDMS"),
                    map_location="cpu", weights_only=False)["state_dict"]
    sd = {k[len(CKPT_PREFIX):]: v for k, v in sd.items() if k.startswith(CKPT_PREFIX)}
    res = model.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys, \
        f"unexpected load state: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}"
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    # The trajectory head dispatches on self.training. Put ONLY it in train mode
    # so backbone BN/dropout stays frozen.
    model._trajectory_head.train()
    return model


def _unfreeze_trajectory_head(model) -> int:
    n = 0
    for p in model._trajectory_head.parameters():
        p.requires_grad = True
        n += p.numel()
    return n


class _DDWrapper(nn.Module):
    """Holds the frozen diffdrive model plus any fusion modules.

    Subclasses register a forward hook on `image_encoder.layer2` and use
    `self._fusion_batch` to pass the per-batch auxiliary signal through.
    """

    def __init__(self):
        super().__init__()
        self.diffdrive = load_frozen_diffusiondrive()
        _unfreeze_trajectory_head(self.diffdrive)
        self._fusion_batch: Optional[Dict[str, torch.Tensor]] = None

    def _target_module(self) -> nn.Module:
        return self.diffdrive._backbone.image_encoder.layer2

    def _run(self, rgb, lidar, status, targets=None):
        """Returns the full output dict from V2TransfuserModel.

        With targets supplied AND the head in train mode the dict includes
        'trajectory_loss'. With targets=None and the head in eval mode the dict
        includes 'trajectory' produced via forward_test (DDIM sampling).
        """
        feats = {"camera_feature": rgb, "lidar_feature": lidar, "status_feature": status}
        return self.diffdrive(feats, targets=targets)

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class RGBOnlyModel(_DDWrapper):
    """Baseline. No fusion module. Only the trajectory head trains."""

    def forward(self, rgb, lidar, status, targets=None, **_):
        return self._run(rgb, lidar, status, targets=targets)
