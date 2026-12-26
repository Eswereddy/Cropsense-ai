"""MobileNetV3-Small four-class model, optimizer, and LR scheduler builders."""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


def build_mobilenet_v3_small(
    num_classes: int = 4,
    use_pretrained: bool = False,
) -> Tuple[nn.Module, str, bool]:
    """Construct MobileNetV3-Small with a 4-class head without auto-downloading weights by default."""
    weight_id = "NONE (random initialization — dry-run / weights not downloaded)"
    pretrained_loaded = False

    if use_pretrained:
        weights_enum = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        backbone = mobilenet_v3_small(weights=weights_enum)
        weight_id = f"MobileNet_V3_Small_Weights.IMAGENET1K_V1 ({weights_enum.url})"
        pretrained_loaded = True
    else:
        backbone = mobilenet_v3_small(weights=None)

    last_layer = backbone.classifier[-1]
    if not isinstance(last_layer, nn.Linear):
        raise TypeError(f"Expected Linear final classifier layer, got {type(last_layer)}")

    backbone.classifier[-1] = nn.Linear(last_layer.in_features, int(num_classes))
    return backbone, weight_id, pretrained_loaded


def build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: Dict[str, object],
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau]:
    """Build differential-LR AdamW optimizer and ReduceLROnPlateau monitoring val_macro_f1."""
    tr = cfg["training_proposed"]
    opt_cfg = tr["optimizer"]
    sched_cfg = tr["scheduler"]

    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params = [p for p in model.classifier.parameters() if p.requires_grad]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(opt_cfg["backbone_lr"]), "name": "backbone"},
            {"params": head_params, "lr": float(opt_cfg["classifier_lr"]), "name": "classifier"},
        ],
        weight_decay=float(opt_cfg["weight_decay"]),
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=str(sched_cfg["mode"]),
        factor=float(sched_cfg["factor"]),
        patience=int(sched_cfg["patience"]),
        min_lr=float(sched_cfg["min_lr"]),
    )
    return optimizer, scheduler


def get_gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Return final spatial Conv2dNormActivation block before global average pooling."""
    return model.features[-1]


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_parameters, trainable_parameters)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
