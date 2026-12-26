"""Validation and test classification metrics plus best validation macro-F1 checkpoint tracker."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from sklearn.metrics import (
        accuracy_score as _sk_accuracy_score,
        confusion_matrix as _sk_confusion_matrix,
        precision_recall_fscore_support as _sk_prf,
        roc_auc_score as _sk_roc_auc_score,
    )

    SKLEARN_METRICS_AVAILABLE = True
    SKLEARN_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # Handles Windows Application Control DLL blocks cleanly
    SKLEARN_METRICS_AVAILABLE = False
    SKLEARN_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with exact tie handling (for Mann-Whitney ROC-AUC)."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    n = len(values)
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _numpy_roc_auc_binary(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    """Exact binary ROC-AUC via Mann-Whitney U statistic with average tie ranks."""
    pos_mask = y_true_bin == 1
    n_pos = int(pos_mask.sum())
    n_neg = int(len(y_true_bin) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires both positive and negative samples.")
    ranks = _average_ranks(y_score)
    sum_pos_ranks = float(ranks[pos_mask].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _numpy_prf_and_cm(
    yt: np.ndarray,
    yp: np.ndarray,
    num_classes: int,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact confusion matrix, accuracy, and per-class precision/recall/F1 matching zero_division=0."""
    cm = np.bincount(yt * num_classes + yp, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    acc = float((yt == yp).mean())
    tp = np.diag(cm).astype(np.float64)
    pred_sum = cm.sum(axis=0).astype(np.float64)
    true_sum = cm.sum(axis=1).astype(np.float64)

    p_cls = np.divide(tp, pred_sum, out=np.zeros_like(tp), where=pred_sum > 0)
    r_cls = np.divide(tp, true_sum, out=np.zeros_like(tp), where=true_sum > 0)
    denom = p_cls + r_cls
    f1_cls = np.divide(2.0 * p_cls * r_cls, denom, out=np.zeros_like(tp), where=denom > 0)
    return acc, cm, p_cls, r_cls, f1_cls, true_sum.astype(np.int64)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probs: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, object]:
    """Compute accuracy, macro/per-class PRF1, 4x4 confusion matrix, and OvR ROC-AUC."""
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot compute metrics on empty prediction sequence")

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    probs_arr = np.asarray(probs, dtype=np.float64)
    num_classes = len(class_names)
    if probs_arr.shape != (n, num_classes):
        raise ValueError(f"Expected probability matrix shape {(n, num_classes)}, got {probs_arr.shape}")

    labels = list(range(num_classes))
    if SKLEARN_METRICS_AVAILABLE:
        acc = float(_sk_accuracy_score(yt, yp))
        p_mac, r_mac, f1_mac, _ = _sk_prf(yt, yp, labels=labels, average="macro", zero_division=0)
        p_cls, r_cls, f1_cls, sup_cls = _sk_prf(yt, yp, labels=labels, average=None, zero_division=0)
        cm = _sk_confusion_matrix(yt, yp, labels=labels)
        metrics_backend = "sklearn.metrics"
    else:
        acc, cm, p_cls, r_cls, f1_cls, sup_cls = _numpy_prf_and_cm(yt, yp, num_classes)
        p_mac = float(np.mean(p_cls))
        r_mac = float(np.mean(r_cls))
        f1_mac = float(np.mean(f1_cls))
        metrics_backend = "numpy_fallback"

    per_class: Dict[str, Dict[str, object]] = {}
    roc_values: List[float] = []
    for idx, cname in enumerate(class_names):
        y_bin = (yt == idx).astype(int)
        if len(np.unique(y_bin)) == 2:
            raw_auc = (
                float(_sk_roc_auc_score(y_bin, probs_arr[:, idx]))
                if SKLEARN_METRICS_AVAILABLE
                else _numpy_roc_auc_binary(y_bin, probs_arr[:, idx])
            )
            auc_val: object = round(raw_auc, 5)
            roc_values.append(float(auc_val))
        else:
            auc_val = "not_calculable"
        mask = yt == idx
        cls_acc: object = round(float((yp[mask] == idx).mean()), 5) if mask.sum() > 0 else "not_calculable"
        per_class[str(cname)] = {
            "support": int(sup_cls[idx]),
            "accuracy": cls_acc,
            "precision": round(float(p_cls[idx]), 5),
            "recall": round(float(r_cls[idx]), 5),
            "f1_score": round(float(f1_cls[idx]), 5),
            "roc_auc_ovr": auc_val,
        }

    macro_auc: object = (
        round(float(np.mean(roc_values)), 5)
        if len(roc_values) == num_classes
        else "partial_or_not_calculable"
    )

    return {
        "n": int(n),
        "metrics_backend": metrics_backend,
        "accuracy": round(acc, 5),
        "macro_precision": round(float(p_mac), 5),
        "macro_recall": round(float(r_mac), 5),
        "macro_f1": round(float(f1_mac), 5),
        "macro_roc_auc_ovr": macro_auc,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


@dataclass
class CheckpointDecision:
    epoch: int
    val_macro_f1: float
    val_loss: float
    is_best: bool
    should_stop: bool
    best_epoch: int
    best_macro_f1: float
    best_val_loss: float
    epochs_without_improvement: int


class CheckpointSelectionTracker:
    """Track highest validation macro F1 with lowest validation loss as tie-breaker."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_epoch: Optional[int] = None
        self.best_macro_f1: float = float("-inf")
        self.best_val_loss: float = float("inf")
        self.epochs_without_improvement: int = 0

    def step(self, epoch: int, val_macro_f1: float, val_loss: float) -> CheckpointDecision:
        score = float(val_macro_f1)
        loss = float(val_loss)

        improved = (score > self.best_macro_f1 + self.min_delta) or (
            abs(score - self.best_macro_f1) <= self.min_delta and loss < self.best_val_loss - 1e-9
        )

        if self.best_epoch is None or improved:
            self.best_epoch = int(epoch)
            self.best_macro_f1 = score
            self.best_val_loss = loss
            self.epochs_without_improvement = 0
            is_best = True
        else:
            self.epochs_without_improvement += 1
            is_best = False

        should_stop = self.epochs_without_improvement >= self.patience
        return CheckpointDecision(
            epoch=int(epoch),
            val_macro_f1=score,
            val_loss=loss,
            is_best=is_best,
            should_stop=should_stop,
            best_epoch=int(self.best_epoch),
            best_macro_f1=self.best_macro_f1,
            best_val_loss=self.best_val_loss,
            epochs_without_improvement=self.epochs_without_improvement,
        )
