"""Single-pass test evaluation, error ledger, subgroup breakdown, and Grad-CAM hooks."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from gradcam import GradCAMExtractor
from metrics import compute_classification_metrics
from model import get_gradcam_target_layer


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: Sequence[str],
    criterion: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Run deterministic inference on an untouched split DataLoader."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    probs_batches: List[np.ndarray] = []
    records: List[Dict[str, Any]] = []

    for batch in loader:
        inputs = batch[0].to(device)
        targets = batch[1].to(device)
        meta_batch = batch[2]

        logits = model(inputs)
        if criterion is not None:
            loss = criterion(logits, targets)
            running_loss += float(loss.item()) * inputs.size(0)
        total_samples += inputs.size(0)

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        probs_np = probs.cpu().numpy()
        targets_list = targets.cpu().tolist()
        preds_list = preds.cpu().tolist()

        y_true.extend(targets_list)
        y_pred.extend(preds_list)
        probs_batches.append(probs_np)

        for i in range(len(targets_list)):
            t_idx = targets_list[i]
            p_idx = preds_list[i]
            row_record: Dict[str, Any] = {
                "image_id": meta_batch["image_id"][i],
                "reconstructed_family_id": meta_batch["reconstructed_family_id"][i],
                "variety": meta_batch["variety"][i],
                "age": meta_batch["age"][i],
                "qa_flags": meta_batch["qa_flags"][i],
                "true_idx": t_idx,
                "pred_idx": p_idx,
                "true_label": str(class_names[t_idx]),
                "pred_label": str(class_names[p_idx]),
                "correct": bool(t_idx == p_idx),
                "pred_confidence": round(float(probs_np[i, p_idx]), 6),
                "probs": [round(float(x), 6) for x in probs_np[i].tolist()],
            }
            records.append(row_record)

    probs_all = np.concatenate(probs_batches, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred, probs_all, class_names)
    if criterion is not None:
        metrics["loss"] = round(running_loss / max(1, total_samples), 6)

    misclassified = [r for r in records if not r["correct"]]
    return {
        "metrics": metrics,
        "records": records,
        "misclassified": misclassified,
        "variety_summary": summarize_by_group(records, "variety"),
        "qa_flag_summary": summarize_by_group(records, "qa_flags"),
    }


def summarize_by_group(records: Sequence[Dict[str, Any]], group_key: str) -> Dict[str, Dict[str, Any]]:
    """Summarize exact accuracy and sample counts across metadata subgroups."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[str(rec.get(group_key, "UNKNOWN"))].append(rec)

    summary: Dict[str, Dict[str, Any]] = {}
    for gname in sorted(grouped):
        items = grouped[gname]
        n = len(items)
        correct = sum(1 for it in items if it["correct"])
        summary[gname] = {
            "n": n,
            "correct": correct,
            "accuracy": round(correct / float(n), 5) if n > 0 else "not_calculable",
        }
    return summary


def run_gradcam_sample_audit(
    model: nn.Module,
    tensors: Sequence[torch.Tensor],
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Generate normalized Grad-CAM heatmaps on model.features[-1] for sampled inputs."""
    target_layer = get_gradcam_target_layer(model)
    results: List[Dict[str, Any]] = []
    with GradCAMExtractor(model, target_layer=target_layer) as extractor:
        for tensor in tensors:
            single = tensor.unsqueeze(0).to(device) if tensor.ndim == 3 else tensor.to(device)
            heatmap, pred_cls, probs = extractor.generate(single)
            results.append(
                {
                    "pred_idx": pred_cls,
                    "probs": probs.tolist(),
                    "heatmap_shape": list(heatmap.shape),
                    "heatmap_dtype": str(heatmap.dtype),
                    "heatmap_min": float(heatmap.min()),
                    "heatmap_max": float(heatmap.max()),
                }
            )
    return results
