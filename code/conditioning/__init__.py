"""Conditioning modules for the DiffusionDrive ablation.

Three production model classes:

  RGBOnlyModel  — frozen DiffusionDrive backbone + trainable trajectory head.
                   No fusion. Baseline.
  SegFiLMModel  — class-conditioned FiLM modulation on ResNet-34 layer2.
                   Auxiliary input: 7-class condensed semantic segmentation.
  FlowSPADE     — spatially-adaptive (gamma, beta) modulation on ResNet-34 layer2.
                   Auxiliary input: 2-channel (u, v) optical flow.

The factory `build_model(condition)` returns the right wrapper for the
configured production run.
"""
from __future__ import annotations

from ._base import RGBOnlyModel, _DDWrapper, load_frozen_diffusiondrive
from .seg_film import SegFiLMModel, SegSPADE
from .flow_spade import FlowAttnModel, FlowSPADE, SPADEModulator


def build_model(condition: str) -> _DDWrapper:
    cls = {
        "rgb":        RGBOnlyModel,
        "seg":        SegFiLMModel,
        "segspade":   SegSPADE,
        "flow":       FlowAttnModel,
        "flowspade":  FlowSPADE,
    }[condition]
    return cls()


__all__ = [
    "RGBOnlyModel",
    "SegFiLMModel",
    "SegSPADE",
    "FlowAttnModel",
    "FlowSPADE",
    "SPADEModulator",
    "load_frozen_diffusiondrive",
    "build_model",
]
