"""Flow-conditioned modulation modules.

FlowSPADE     — production +Flow run. Spatially-adaptive (gamma, beta) on
                ResNet-34 layer2, conditioned on 2-channel optical flow.
FlowAttnModel — Stage 1 sigmoid-attention variant (kept for completeness;
                not the production representative).

The FlowSPADE design uses Park et al.'s SPADE (CVPR 2019) but omits the
preceding normalisation step, since the target features are a frozen backbone
and we don't want to re-normalise them.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._base import _DDWrapper, FUSION_CHANNELS


class SPADEModulator(nn.Module):
    """Spatially-adaptive (gamma, beta) modulator from a spatial conditioning signal.

    Produces `features * (1 + gamma) + beta` where gamma and beta are
    (B, C_feat, H, W). Zero-initialised heads make the forward an exact identity
    at step 0; any nonzero init perturbs training start and can destabilise.
    """
    def __init__(self, cond_channels: int, feature_channels: int = 128, hidden: int = 64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(cond_channels, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.gamma_head = nn.Conv2d(hidden, feature_channels, kernel_size=3, padding=1)
        self.beta_head  = nn.Conv2d(hidden, feature_channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.gamma_head.weight); nn.init.zeros_(self.gamma_head.bias)
        nn.init.zeros_(self.beta_head.weight);  nn.init.zeros_(self.beta_head.bias)

    def forward(self, features: torch.Tensor, cond: torch.Tensor,
                interp_mode: str = "bilinear") -> torch.Tensor:
        align = False if interp_mode == "bilinear" else None
        cond_ds = F.interpolate(cond, size=features.shape[-2:], mode=interp_mode,
                                 align_corners=align)
        h = self.trunk(cond_ds)
        gamma = self.gamma_head(h)
        beta  = self.beta_head(h)
        return features * (1.0 + gamma) + beta


class FlowSPADE(_DDWrapper):
    """Flow-conditioned SPADE at ResNet-34 layer2 (C=128, 32x128 spatial).

    Condition: 2-channel (u, v) flow. Bilinear downsample (continuous signal).
    Production +Flow run uses gt_dynamic flow (see code/utils/flow_utils.py).
    """
    FEAT_CHANNELS = FUSION_CHANNELS
    HIDDEN = 64

    def __init__(self):
        super().__init__()
        self.spade = SPADEModulator(cond_channels=2,
                                    feature_channels=self.FEAT_CHANNELS,
                                    hidden=self.HIDDEN)
        self._target_module().register_forward_hook(self._spade_hook)

    def _spade_hook(self, module, inputs, output):
        if self._fusion_batch is None or "flow" not in self._fusion_batch:
            return output
        # Flow is stored fp16 on disk; cast to fp32 to match Conv2d weight dtype.
        flow = self._fusion_batch["flow"].float()
        return self.spade(output, flow, interp_mode="bilinear")

    def forward(self, rgb, lidar, status, flow, targets=None, **_):
        self._fusion_batch = {"flow": flow}
        try:
            return self._run(rgb, lidar, status, targets=targets)
        finally:
            self._fusion_batch = None


class FlowAttnModel(_DDWrapper):
    """Stage 1 flow-conditioned sigmoid attention (kept for completeness).

    flow -> 2-layer 3x3-conv MLP -> sigmoid attn map. features *= (1 + alpha * attn)
    with alpha a learned scalar initialised to 0 (identity at init).

    Earlier diagnostic showed this scalar-gate design has a parametric
    bottleneck (median per-pixel modulation ~3.7 % vs SPADE's ~44 %), which is
    why FlowSPADE is the production representative.
    """
    HIDDEN = 32

    def __init__(self):
        super().__init__()
        self.flow_mlp = nn.Sequential(
            nn.Conv2d(2, self.HIDDEN, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.HIDDEN, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        for m in self.flow_mlp.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                nn.init.zeros_(m.bias)
        self.alpha = nn.Parameter(torch.zeros(1))
        self._target_module().register_forward_hook(self._attn_hook)

    def _attn_hook(self, module, inputs, output):
        if self._fusion_batch is None or "flow" not in self._fusion_batch:
            return output
        flow = self._fusion_batch["flow"].float()
        B, C, H, W = output.shape
        flow_ds = F.interpolate(flow, size=(H, W), mode="bilinear", align_corners=False)
        attn = self.flow_mlp(flow_ds)
        return output * (1.0 + self.alpha * attn)

    def forward(self, rgb, lidar, status, flow, targets=None, **_):
        self._fusion_batch = {"flow": flow}
        try:
            return self._run(rgb, lidar, status, targets=targets)
        finally:
            self._fusion_batch = None
