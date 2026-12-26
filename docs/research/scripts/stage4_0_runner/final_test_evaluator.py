"""Strict single-pass test-set evaluator enforcing isolation until final model selection."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

STAGE3_1_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage3_1_Pipeline_Implementation")
if str(STAGE3_1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_1_DIR))

from evaluate import evaluate_loader  # noqa: E402
from best_epoch_memory_manager import BestEpochMemoryManager  # noqa: E402


def compute_weighted_metrics(metrics: Dict[str, Any], class_names: Sequence[str]) -> Dict[str, float]:
    """Compute weighted-average precision, recall, and F1 from per-class support and scores."""
    per_cls = metrics["per_class"]
    total_support = sum(int(per_cls[c]["support"]) for c in class_names)
    if total_support <= 0:
        raise ValueError("Total support must be positive to compute weighted metrics.")

    w_prec = sum(float(per_cls[c]["precision"]) * int(per_cls[c]["support"]) for c in class_names) / total_support
    w_rec = sum(float(per_cls[c]["recall"]) * int(per_cls[c]["support"]) for c in class_names) / total_support
    w_f1 = sum(float(per_cls[c]["f1_score"]) * int(per_cls[c]["support"]) for c in class_names) / total_support
    return {
        "weighted_precision": round(w_prec, 5),
        "weighted_recall": round(w_rec, 5),
        "weighted_f1": round(w_f1, 5),
    }


class SinglePassTestEvaluator:
    """Guarantees test data is evaluated at most once after best-epoch restoration."""

    def __init__(self) -> None:
        self.has_evaluated: bool = False

    def evaluate_once(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        device: torch.device,
        class_names: Sequence[str],
        memory_manager: BestEpochMemoryManager,
        criterion: Optional[nn.Module] = None,
    ) -> Dict[str, Any]:
        """Run one deterministic test pass strictly after best validation state restoration."""
        if self.has_evaluated:
            raise RuntimeError(
                "Test-set isolation violation: final test evaluation may execute only once per run."
            )
        if not memory_manager.has_restored:
            raise RuntimeError(
                "Best validation model state must be restored into RAM before evaluating the test split."
            )

        self.has_evaluated = True
        result = evaluate_loader(
            model=model,
            loader=test_loader,
            device=device,
            class_names=class_names,
            criterion=criterion,
        )
        weighted = compute_weighted_metrics(result["metrics"], class_names)
        result["metrics"].update(weighted)
        return result
