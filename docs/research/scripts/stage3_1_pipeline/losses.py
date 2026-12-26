"""Class-imbalance weight computation and weighted CrossEntropyLoss builder."""
from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import torch
import torch.nn as nn


def compute_inverse_frequency_weights(
    train_counts: Mapping[str, int],
    class_names: Sequence[str],
    decimals: int = 4,
) -> Dict[str, float]:
    """Compute balanced inverse-frequency weights: total_train / (num_classes * class_count)."""
    num_classes = len(class_names)
    if num_classes == 0:
        raise ValueError("class_names must be non-empty")

    total_train = sum(int(train_counts[c]) for c in class_names)
    if total_train <= 0:
        raise ValueError("total_train must be positive")

    weights: Dict[str, float] = {}
    for cls in class_names:
        cnt = int(train_counts[cls])
        if cnt <= 0:
            raise ValueError(f"Training count for class {cls!r} must be positive")
        weights[cls] = round(total_train / float(num_classes * cnt), decimals)
    return weights


def verify_weights_against_config(
    computed_weights: Mapping[str, float],
    cfg: dict,
    tolerance: float = 1e-4,
) -> List[float]:
    """Verify computed weights match Stage 3.0 YAML weights in exact canonical class order."""
    class_names = cfg["dataset"]["class_mapping"]["class_names"]
    expected_list = [float(x) for x in cfg["training_proposed"]["loss"]["computed_train_weights_order"]]
    if len(expected_list) != len(class_names):
        raise ValueError("Length mismatch between computed_train_weights_order and class_names")

    ordered_weights: List[float] = []
    for cls_name, exp_val in zip(class_names, expected_list):
        got = float(computed_weights[cls_name])
        if abs(got - exp_val) > tolerance:
            raise AssertionError(
                f"Class weight mismatch for {cls_name!r}: computed={got}, config={exp_val}"
            )
        ordered_weights.append(got)
    return ordered_weights


def build_weighted_cross_entropy_loss(
    ordered_weights: Sequence[float],
    device: torch.device,
) -> nn.CrossEntropyLoss:
    """Create CrossEntropyLoss with class weights placed on the target device."""
    weight_tensor = torch.tensor([float(w) for w in ordered_weights], dtype=torch.float32, device=device)
    return nn.CrossEntropyLoss(weight=weight_tensor)
