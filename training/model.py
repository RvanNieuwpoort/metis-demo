"""Model, loss and checkpoint helpers shared by train/evaluate/export.

From ``mobilenet_v2_trainer.py`` / ``mobilenet_v2_onnx_export.py`` in the thesis code.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import _env  # noqa: F401,I001  (clear message when PyTorch is missing)
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


def build_model(pretrained: bool = True) -> nn.Module:
    """U-Net with a MobileNetV2 encoder, 1 input channel, 1 output logit per pixel."""
    return smp.Unet(encoder_name="mobilenet_v2", in_channels=1, classes=1,
                    encoder_weights="imagenet" if pretrained else None)


class ComboLoss(nn.Module):
    """0.6 * weighted BCE (pos_weight 9: RFI is the minority class) + 0.4 * soft Dice."""

    def __init__(self, pos_weight: float = 9.0, alpha: float = 0.6, beta: float = 0.4):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(pos_weight))
        self.alpha, self.beta = alpha, beta

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        t = targets.float()
        bce = nn.functional.binary_cross_entropy_with_logits(logits, t, pos_weight=self.pos_weight)
        probs = torch.sigmoid(logits.float())
        inter = (probs * t).sum()
        dice = (2.0 * inter + 1e-6) / (probs.sum() + t.sum() + 1e-6)
        return self.alpha * bce + self.beta * (1.0 - dice)


def clean_state_dict(sd: dict) -> OrderedDict:
    """Strip ``module.`` (DataParallel) and ``_orig_mod.`` (torch.compile) prefixes."""
    return OrderedDict((k.replace("module.", "").replace("_orig_mod.", ""), v) for k, v in sd.items())


def load_checkpoint(path: Path, map_location="cpu") -> nn.Module:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(clean_state_dict(ckpt["model_state_dict"]))
    return model.eval()
