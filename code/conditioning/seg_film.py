"""Segmentation-conditioned modulation modules.

SegFiLMModel — class-conditioned FiLM (Perez et al. 2018) at ResNet-34 layer2.
SegSPADE     — spatially-adaptive normalisation (Park et al. 2019) at the same
               site, kept as a sensitivity check (the production +Seg run uses
               SegFiLM).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._base import _DDWrapper, FUSION_CHANNELS, LAYER2_HW
from .flow_spade import SPADEModulator


class SegFiLMModel(_DDWrapper):
    """FiLM modulation conditioned on the stitched 7-class seg panorama.

    Pipeline at hook time (layer2 output = (B, 128, 32, 128)):
      1. seg (B, 256, 1024) long in {0..6}
         -> class_embedding lookup -> (B, 256, 1024, 64)
      2. permute -> (B, 64, 256, 1024)
      3. adaptive_avg_pool2d to (32, 128) -> (B, 64, 32, 128)
      4. film_conv1 (1x1 Conv2d 64->128) + ReLU -> (B, 128, 32, 128)
      5. film_conv2 (1x1 Conv2d 128->2C) -> (B, 2C, 32, 128)
      6. split into gamma (first C channels) and beta (last C channels)
      7. modulated = gamma * features + beta

    Init: gamma starts near 1, beta near 0 -> near-identity at step 0.
    """
    NUM_CLASSES = 7
    EMB_DIM = 64
    LAYER2_C = FUSION_CHANNELS

    def __init__(self):
        super().__init__()
        self.class_embedding = nn.Embedding(self.NUM_CLASSES, self.EMB_DIM)
        nn.init.normal_(self.class_embedding.weight, mean=0.0, std=0.02)

        self.film_conv1 = nn.Conv2d(self.EMB_DIM, 128, kernel_size=1)
        self.film_conv2 = nn.Conv2d(128, 2 * self.LAYER2_C, kernel_size=1)

        nn.init.normal_(self.film_conv1.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.film_conv1.bias)
        nn.init.normal_(self.film_conv2.weight, mean=0.0, std=0.01)
        # Bias layout (split dim=1): first C -> gamma (bias=1), last C -> beta (bias=0).
        with torch.no_grad():
            self.film_conv2.bias[: self.LAYER2_C] = 1.0
            self.film_conv2.bias[self.LAYER2_C :] = 0.0

        self._target_module().register_forward_hook(self._film_hook)

    def _compute_gamma_beta(self, seg_long: torch.Tensor):
        emb = self.class_embedding(seg_long)                      # (B, 256, 1024, 64)
        emb = emb.permute(0, 3, 1, 2).contiguous()                 # (B, 64, 256, 1024)
        emb = F.adaptive_avg_pool2d(emb, LAYER2_HW)                # (B, 64, 32, 128)
        h   = F.relu(self.film_conv1(emb))                         # (B, 128, 32, 128)
        gb  = self.film_conv2(h)                                   # (B, 2C, 32, 128)
        gamma, beta = gb.split(self.LAYER2_C, dim=1)
        return gamma, beta

    def _film_hook(self, module, inputs, output):
        if self._fusion_batch is None or "seg" not in self._fusion_batch:
            return output
        gamma, beta = self._compute_gamma_beta(self._fusion_batch["seg"])
        return gamma * output + beta

    def forward(self, rgb, lidar, status, seg, targets=None, **_):
        self._fusion_batch = {"seg": seg}
        try:
            return self._run(rgb, lidar, status, targets=targets)
        finally:
            self._fusion_batch = None


class SegSPADE(_DDWrapper):
    """Seg-conditioned SPADE at ResNet-34 layer2 (sensitivity-check variant).

    7-class IDs are one-hot encoded on-the-fly and SPADE produces per-pixel
    per-channel (gamma, beta) maps. Nearest-neighbour downsample (bilinear on
    a categorical signal would produce invalid fractional class indices like
    2.3 between "road" and "vehicle").
    """
    NUM_CLASSES = 7
    FEAT_CHANNELS = FUSION_CHANNELS
    HIDDEN = 64

    def __init__(self):
        super().__init__()
        self.spade = SPADEModulator(cond_channels=self.NUM_CLASSES,
                                    feature_channels=self.FEAT_CHANNELS,
                                    hidden=self.HIDDEN)
        self._target_module().register_forward_hook(self._spade_hook)

    def _spade_hook(self, module, inputs, output):
        if self._fusion_batch is None or "seg" not in self._fusion_batch:
            return output
        seg_long = self._fusion_batch["seg"]
        seg_onehot = F.one_hot(seg_long, num_classes=self.NUM_CLASSES) \
                      .permute(0, 3, 1, 2).float().contiguous()
        return self.spade(output, seg_onehot, interp_mode="nearest")

    def forward(self, rgb, lidar, status, seg, targets=None, **_):
        self._fusion_batch = {"seg": seg}
        try:
            return self._run(rgb, lidar, status, targets=targets)
        finally:
            self._fusion_batch = None
