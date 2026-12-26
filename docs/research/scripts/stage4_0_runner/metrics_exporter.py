"""Metrics, classification report, confusion matrix, and training-curve exporter."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STAGE3_1_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage3_1_Pipeline_Implementation")
if str(STAGE3_1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_1_DIR))

from metrics import SKLEARN_IMPORT_ERROR, SKLEARN_METRICS_AVAILABLE  # noqa: E402


def export_all_reports(
    history: Sequence[Dict[str, Any]],
    best_epoch: int,
    best_val_macro_f1: float,
    best_val_loss: float,
    test_eval_result: Dict[str, Any],
    gradcam_summary: Dict[str, Any],
    class_names: Sequence[str],
    out_dir: str | Path,
) -> Dict[str, str]:
    """Export training history, test classification metrics, confusion matrix, and plots."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    metrics = test_eval_result["metrics"]

    # 1. Epoch-by-epoch training history CSV
    history_csv = out_root / "training_history.csv"
    if history:
        with open(history_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

    # 2. Training & validation loss / macro-F1 curves
    curves_png = out_root / "training_curves.png"
    if history:
        epochs = [int(h["epoch"]) for h in history]
        tr_loss = [float(h["train_loss"]) for h in history]
        va_loss = [float(h["val_loss"]) for h in history]
        va_f1 = [float(h["val_macro_f1"]) for h in history]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
        ax1.plot(epochs, tr_loss, marker="o", label="Train Loss")
        ax1.plot(epochs, va_loss, marker="s", label="Val Loss")
        ax1.axvline(best_epoch, linestyle="--", color="green", label=f"Best Epoch ({best_epoch})")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Weighted CE Loss")
        ax1.set_title("Training vs Validation Loss")
        ax1.legend()

        ax2.plot(epochs, va_f1, marker="o", color="darkorange", label="Val Macro F1")
        ax2.axvline(best_epoch, linestyle="--", color="green", label=f"Best Epoch ({best_epoch})")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Macro F1")
        ax2.set_title("Validation Macro-F1 Selection")
        ax2.legend()

        fig.tight_layout()
        fig.savefig(curves_png, dpi=150)
        plt.close(fig)

    # 3. Per-class + macro + weighted classification report CSV
    report_csv = out_root / "classification_report.csv"
    per_cls = metrics["per_class"]
    total_support = sum(int(per_cls[c]["support"]) for c in class_names)
    report_rows: List[Dict[str, Any]] = []
    for cname in class_names:
        cinfo = per_cls[cname]
        report_rows.append(
            {
                "class_or_average": cname,
                "support": cinfo["support"],
                "accuracy": cinfo["accuracy"],
                "precision": cinfo["precision"],
                "recall": cinfo["recall"],
                "f1_score": cinfo["f1_score"],
                "roc_auc_ovr": cinfo["roc_auc_ovr"],
            }
        )
    report_rows.append(
        {
            "class_or_average": "macro_avg",
            "support": total_support,
            "accuracy": metrics["accuracy"],
            "precision": metrics["macro_precision"],
            "recall": metrics["macro_recall"],
            "f1_score": metrics["macro_f1"],
            "roc_auc_ovr": metrics["macro_roc_auc_ovr"],
        }
    )
    report_rows.append(
        {
            "class_or_average": "weighted_avg",
            "support": total_support,
            "accuracy": metrics["accuracy"],
            "precision": metrics["weighted_precision"],
            "recall": metrics["weighted_recall"],
            "f1_score": metrics["weighted_f1"],
            "roc_auc_ovr": "N/A",
        }
    )
    with open(report_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)

    # 4. Confusion matrix CSV & PNG
    cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
    cm_csv = out_root / "confusion_matrix.csv"
    with open(cm_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *class_names])
        for cname, row_vals in zip(class_names, cm.tolist()):
            writer.writerow([cname, *row_vals])

    cm_png = out_root / "confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title(f"Test Confusion Matrix (n={int(cm.sum())})")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(cm_png, dpi=150)
    plt.close(fig)

    # 5. Per-sample test predictions CSV
    preds_csv = out_root / "test_predictions.csv"
    records = test_eval_result["records"]
    if records:
        pred_rows = []
        for rec in records:
            row_dict = {
                "image_id": rec["image_id"],
                "reconstructed_family_id": rec["reconstructed_family_id"],
                "variety": rec["variety"],
                "age": rec["age"],
                "qa_flags": rec["qa_flags"],
                "true_label": rec["true_label"],
                "pred_label": rec["pred_label"],
                "correct": rec["correct"],
                "pred_confidence": rec["pred_confidence"],
            }
            for cname, pval in zip(class_names, rec["probs"]):
                row_dict[f"prob_{cname}"] = pval
            pred_rows.append(row_dict)
        with open(preds_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pred_rows)

    # 6. Summary JSON
    summary_json = out_root / "training_summary.json"
    summary_payload = {
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_macro_f1),
        "best_val_loss": float(best_val_loss),
        "final_test_metrics": metrics,
        "variety_summary": test_eval_result.get("variety_summary", {}),
        "qa_flag_summary": test_eval_result.get("qa_flag_summary", {}),
        "gradcam_summary": gradcam_summary,
        "metrics_backend": metrics.get("metrics_backend"),
        "sklearn_metrics_available": SKLEARN_METRICS_AVAILABLE,
        "sklearn_import_error": SKLEARN_IMPORT_ERROR,
        "weight_files_created": 0,
        "ephemeral_ram_policy": (
            "Best-epoch model state was held strictly in CPU RAM, evaluated once on test, "
            "and discarded cleanly on exit without writing persistent weight files."
        ),
    }
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return {
        "training_history_csv": str(history_csv),
        "training_curves_png": str(curves_png),
        "classification_report_csv": str(report_csv),
        "confusion_matrix_csv": str(cm_csv),
        "confusion_matrix_png": str(cm_png),
        "test_predictions_csv": str(preds_csv),
        "training_summary_json": str(summary_json),
    }
