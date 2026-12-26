"""Post-selection Grad-CAM heatmap, overlay, and metadata exporter (no weights saved)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn

STAGE3_1_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage3_1_Pipeline_Implementation")
if str(STAGE3_1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_1_DIR))

from gradcam import GradCAMExtractor  # noqa: E402
from model import get_gradcam_target_layer  # noqa: E402

CAUSAL_DISCLAIMER = (
    "Grad-CAM highlights spatial regions correlated with model logits; "
    "it does NOT establish causal reasoning or agronomic validity."
)


def select_gradcam_cases(
    records: Sequence[Dict[str, Any]],
    max_per_group: int = 2,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Select high-confidence correct, low-confidence correct, and misclassified cases."""
    correct_sorted = sorted(
        [r for r in records if r["correct"]],
        key=lambda r: float(r["pred_confidence"]),
        reverse=True,
    )
    wrong_sorted = sorted(
        [r for r in records if not r["correct"]],
        key=lambda r: float(r["pred_confidence"]),
        reverse=True,
    )

    selected: List[Tuple[str, Dict[str, Any]]] = []
    seen_ids = set()

    for rec in correct_sorted[:max_per_group]:
        if rec["image_id"] not in seen_ids:
            selected.append(("high_conf_correct", rec))
            seen_ids.add(rec["image_id"])

    for rec in reversed(correct_sorted):
        if sum(1 for g, _ in selected if g == "low_conf_correct") >= max_per_group:
            break
        if rec["image_id"] not in seen_ids:
            selected.append(("low_conf_correct", rec))
            seen_ids.add(rec["image_id"])

    for rec in wrong_sorted[:max_per_group]:
        if rec["image_id"] not in seen_ids:
            selected.append(("misclassified", rec))
            seen_ids.add(rec["image_id"])

    return selected


def denormalize_to_rgb_uint8(
    tensor_chw: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """Invert ImageNet normalization back to HWC uint8 [0, 255] without altering originals."""
    arr = tensor_chw.detach().cpu().numpy().astype(np.float32)
    m = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    rgb = np.clip((arr * s + m) * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.transpose(rgb, (1, 2, 0))


def heatmap_to_jet_rgb(cam_hw: np.ndarray) -> np.ndarray:
    """Convert normalized [H, W] float32 Grad-CAM map in [0, 1] into an RGB uint8 jet map."""
    x = np.clip(cam_hw.astype(np.float32), 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def export_gradcam_artifacts(
    model: nn.Module,
    dataset: Any,
    test_records: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
    device: torch.device,
    out_dir: str | Path,
    max_per_group: int = 2,
) -> Dict[str, Any]:
    """Generate Grad-CAM heatmaps, overlays, triptychs, and metadata without saving weights."""
    out_root = Path(out_dir)
    vis_dir = out_root / "gradcam_visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    record_idx_by_id = {str(r["image_id"]): idx for idx, r in enumerate(test_records)}
    chosen = select_gradcam_cases(test_records, max_per_group=max_per_group)
    norm_cfg = cfg["preprocessing"]["normalization"]
    mean = norm_cfg["mean"]
    std = norm_cfg["std"]
    class_names = cfg["dataset"]["class_mapping"]["class_names"]
    target_layer = get_gradcam_target_layer(model)
    target_layer_name = f"features.{len(model.features) - 1}"

    metadata_rows: List[Dict[str, Any]] = []
    with GradCAMExtractor(model, target_layer=target_layer) as extractor:
        for group_name, rec in chosen:
            img_id = str(rec["image_id"])
            ds_idx = record_idx_by_id[img_id]
            tensor_chw, _, _ = dataset[ds_idx]
            heatmap, pred_cls, probs = extractor.generate(tensor_chw.unsqueeze(0).to(device))

            orig_rgb = denormalize_to_rgb_uint8(tensor_chw, mean=mean, std=std)
            jet_rgb = heatmap_to_jet_rgb(heatmap)
            overlay_rgb = np.clip(0.55 * orig_rgb.astype(np.float32) + 0.45 * jet_rgb.astype(np.float32), 0, 255).astype(
                np.uint8
            )

            # Save preserved preprocessed image + overlay triptych (Original | Heatmap | Overlay)
            stem = Path(img_id).stem
            orig_path = vis_dir / f"{stem}_original_224.png"
            overlay_path = vis_dir / f"{stem}_overlay_224.png"
            triptych_path = vis_dir / f"{stem}_triptych.png"

            Image.fromarray(orig_rgb, mode="RGB").save(orig_path)
            Image.fromarray(overlay_rgb, mode="RGB").save(overlay_path)

            triptych = Image.new("RGB", (224 * 3 + 16, 252), (245, 245, 245))
            triptych.paste(Image.fromarray(orig_rgb, mode="RGB"), (0, 28))
            triptych.paste(Image.fromarray(jet_rgb, mode="RGB"), (224 + 8, 28))
            triptych.paste(Image.fromarray(overlay_rgb, mode="RGB"), (448 + 16, 28))
            draw = ImageDraw.Draw(triptych)
            header = f"{group_name} | {img_id} | True:{rec['true_label']} | Pred:{class_names[pred_cls]} ({probs[pred_cls]:.3f})"
            draw.text((6, 6), header[:108], fill=(20, 20, 20))
            triptych.save(triptych_path)

            metadata_rows.append(
                {
                    "image_id": img_id,
                    "selection_group": group_name,
                    "true_label": rec["true_label"],
                    "pred_label": str(class_names[pred_cls]),
                    "pred_confidence": round(float(probs[pred_cls]), 6),
                    "target_layer": target_layer_name,
                    "heatmap_shape": f"{heatmap.shape[0]}x{heatmap.shape[1]}",
                    "heatmap_min": round(float(heatmap.min()), 6),
                    "heatmap_max": round(float(heatmap.max()), 6),
                    "original_png": orig_path.name,
                    "overlay_png": overlay_path.name,
                    "triptych_png": triptych_path.name,
                    "causal_disclaimer": CAUSAL_DISCLAIMER,
                }
            )

    csv_path = out_root / "gradcam_metadata.csv"
    if metadata_rows:
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(metadata_rows[0].keys()))
            writer.writeheader()
            writer.writerows(metadata_rows)

    json_path = out_root / "gradcam_metadata.json"
    json_path.write_text(
        json.dumps({"disclaimer": CAUSAL_DISCLAIMER, "samples": metadata_rows}, indent=2),
        encoding="utf-8",
    )

    return {
        "samples_exported": len(metadata_rows),
        "metadata_csv": str(csv_path),
        "metadata_json": str(json_path),
        "visualizations_dir": str(vis_dir),
    }
