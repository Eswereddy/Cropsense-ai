"""Read-only Stage 5.2B empirical failure, confidence, and image-domain preprocessing audit.

Strict safeguards:
- Zero model training, zero checkpoints written, zero downloads.
- Zero access to the 756-image Paddy Doctor test split (train + val only).
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

OUT_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2B_External_Failure_Analysis")
S52A_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2A_Model_Recovery")
S48_MANIFEST = Path(
    r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_8_External_Dataset_Preparation\frozen_external_manifest.csv"
)
PD_MANIFEST = Path(
    r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_7_Final_Dataset_Freeze\frozen_clean_baseline_4883_manifest.csv"
)
PD_RAW_ROOT = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_PaddyDoctor_Audit\extracted_4class_raw")
TRACK_A_ROOT = Path(
    r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit\official_extracted\Rice Leaf Disease Images"
)
TRACK_B_ROOT = Path(
    r"C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\audit_workspace\Rice_V1_Mendeley_Stage3"
)

CLASSES = ["bacterial_leaf_blight", "blast", "brown_spot", "normal"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def load_csv(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def analyze_prediction_file(rows: List[dict], id_col: str) -> Dict[str, Any]:
    y_true = np.array([CLASS_TO_IDX[r["true_label"]] for r in rows], dtype=np.int64)
    y_pred = np.array([CLASS_TO_IDX[r["predicted_label"]] for r in rows], dtype=np.int64)
    probs = np.array([[float(r[f"prob_{c}"]) for c in CLASSES] for r in rows], dtype=np.float64)
    confs = np.array([float(r["confidence"]) for r in rows], dtype=np.float64)
    margins = np.array([float(r["margin"]) for r in rows], dtype=np.float64)
    correct = y_true == y_pred

    # Calibration & scoring metrics (ECE, NLL, Brier)
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(rows)), y_true], 1e-12, 1.0))))
    one_hot = np.eye(len(CLASSES))[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    # 10-bin ECE
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    conf_bins: List[Dict[str, Any]] = []
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b1 == 1.0:
            mask = (confs >= b0) & (confs <= b1)
        else:
            mask = (confs >= b0) & (confs < b1)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_bin = float(correct[mask].mean())
            conf_bin = float(confs[mask].mean())
            ece += (cnt / len(rows)) * abs(acc_bin - conf_bin)
            conf_bins.append(
                {
                    "range": f"[{b0:.1f},{b1:.1f}]",
                    "count": cnt,
                    "accuracy": round(acc_bin, 4),
                    "mean_confidence": round(conf_bin, 4),
                    "gap_conf_minus_acc": round(conf_bin - acc_bin, 4),
                }
            )

    # Pairwise confusion breakdown + mean probability vectors grouped by true class
    per_true_class: Dict[str, Any] = {}
    top_confusions: List[Dict[str, Any]] = []
    for ti, tname in enumerate(CLASSES):
        tmask = y_true == ti
        sup = int(tmask.sum())
        if sup == 0:
            continue
        pred_counts = {CLASSES[pi]: int(((y_true == ti) & (y_pred == pi)).sum()) for pi in range(len(CLASSES))}
        mean_probs = {CLASSES[pi]: round(float(probs[tmask, pi].mean()), 5) for pi in range(len(CLASSES))}
        err_mask = tmask & (~correct)
        cor_mask = tmask & correct
        per_true_class[tname] = {
            "support": sup,
            "correct": int(cor_mask.sum()),
            "errors": int(err_mask.sum()),
            "recall": round(float(cor_mask.sum() / sup), 5),
            "predicted_distribution": pred_counts,
            "mean_predicted_prob_vector": mean_probs,
            "mean_confidence_all": round(float(confs[tmask].mean()), 5),
            "mean_confidence_correct": round(float(confs[cor_mask].mean()), 5) if cor_mask.any() else None,
            "mean_confidence_errors": round(float(confs[err_mask].mean()), 5) if err_mask.any() else None,
            "high_conf_errors_ge_0_80": int(((err_mask) & (confs >= 0.80)).sum()),
        }
        for pi, pname in enumerate(CLASSES):
            if pi != ti and pred_counts[pname] > 0:
                sub = probs[tmask & (y_pred == pi), pi]
                top_confusions.append(
                    {
                        "true_class": tname,
                        "predicted_class": pname,
                        "count": pred_counts[pname],
                        "rate_of_true_class": round(pred_counts[pname] / sup, 5),
                        "mean_assigned_prob": round(float(sub.mean()), 5),
                        "max_assigned_prob": round(float(sub.max()), 5),
                    }
                )
    top_confusions.sort(key=lambda x: x["count"], reverse=True)

    return {
        "n": int(len(rows)),
        "accuracy": round(float(correct.mean()), 5),
        "nll": round(nll, 5),
        "multiclass_brier": round(brier, 5),
        "ece_10bin": round(float(ece), 5),
        "mean_confidence_all": round(float(confs.mean()), 5),
        "mean_confidence_correct": round(float(confs[correct].mean()), 5) if correct.any() else None,
        "mean_confidence_errors": round(float(confs[~correct].mean()), 5) if (~correct).any() else None,
        "mean_margin_all": round(float(margins.mean()), 5),
        "high_conf_errors_ge_0_75": int((~correct & (confs >= 0.75)).sum()),
        "high_conf_errors_ge_0_90": int((~correct & (confs >= 0.90)).sum()),
        "predicted_class_totals": {CLASSES[i]: int((y_pred == i).sum()) for i in range(len(CLASSES))},
        "confidence_bins": conf_bins,
        "per_true_class": per_true_class,
        "top_confusion_pairs": top_confusions,
    }


def extract_sethy_series(rel_path: str) -> str:
    fname = Path(rel_path).stem.upper()
    m = re.match(r"^(BACTERAILBLIGHT|BLAST|BROWNSPOT)(\d+)", fname)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return fname.split("_")[0]


def inspect_domain_images(
    items: Sequence[Tuple[Path, str]],
    domain_name: str,
) -> Dict[str, Any]:
    """Compute exact read-only resolution, format, color, brightness, border, and letterbox stats."""
    formats = Counter()
    modes = Counter()
    dims = Counter()
    orientations = Counter()
    exif_transposed_diff = 0
    rgba_non255_alpha = 0
    rgba_min_alpha = 255

    pad_fracs: List[float] = []
    rgb_means: List[List[float]] = []
    rgb_stds: List[List[float]] = []
    hsv_v_means: List[float] = []
    hsv_s_means: List[float] = []
    green_fracs: List[float] = []
    border_white_fracs: List[float] = []
    border_brightness: List[float] = []
    lap_vars: List[float] = []

    for path, _cls in items:
        with Image.open(path) as img:
            formats[str(img.format)] += 1
            modes[str(img.mode)] += 1
            raw_w, raw_h = img.size
            if img.mode == "RGBA":
                alpha = np.asarray(img.getchannel("A"))
                min_a = int(alpha.min())
                if min_a < 255:
                    rgba_non255_alpha += 1
                    rgba_min_alpha = min(rgba_min_alpha, min_a)
            transposed = ImageOps.exif_transpose(img).convert("RGB")
            w, h = transposed.size
            if (w, h) != (raw_w, raw_h):
                exif_transposed_diff += 1
            dims[f"{w}x{h}"] += 1
            if w > h:
                orientations["landscape"] += 1
            elif h > w:
                orientations["portrait"] += 1
            else:
                orientations["square"] += 1

            # Letterbox fraction under exact Stage 4.4 / 5.2A 224x224 logic
            scale = 224.0 / float(max(w, h))
            nw = max(1, min(224, int(round(w * scale))))
            nh = max(1, min(224, int(round(h * scale))))
            pad_frac = 1.0 - ((nw * nh) / float(224 * 224))
            pad_fracs.append(pad_frac)

            # Resize down for fast uniform visual/illumination statistics
            small = transposed.resize((128, 128), Image.Resampling.BILINEAR)
            arr = np.asarray(small, dtype=np.uint8)
            arr_f = arr.astype(np.float32) / 255.0
            rgb_means.append(arr_f.mean(axis=(0, 1)).tolist())
            rgb_stds.append(arr_f.std(axis=(0, 1)).tolist())

            hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
            hsv_s_means.append(float(hsv[:, :, 1].mean()))
            hsv_v_means.append(float(hsv[:, :, 2].mean()))
            # Green vegetation proxy: OpenCV Hue 25..95, Sat>=30, Val>=30
            green = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 30) & (hsv[:, :, 2] >= 30)
            green_fracs.append(float(green.mean()))

            # 8px border strip metrics (background/backdrop vs leaf framing)
            border_mask = np.zeros((128, 128), dtype=bool)
            border_mask[:8, :] = True
            border_mask[-8:, :] = True
            border_mask[:, :8] = True
            border_mask[:, -8:] = True
            b_pix = arr[border_mask]
            border_brightness.append(float(b_pix.mean()))
            near_white = (b_pix[:, 0] > 210) & (b_pix[:, 1] > 210) & (b_pix[:, 2] > 210)
            border_white_fracs.append(float(near_white.mean()))

            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            lap_vars.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

    rgb_m = np.asarray(rgb_means)
    rgb_s = np.asarray(rgb_stds)
    return {
        "domain": domain_name,
        "count": len(items),
        "file_formats": dict(formats),
        "pil_modes": dict(modes),
        "top_dimensions": dict(dims.most_common(10)),
        "orientations": dict(orientations),
        "exif_orientation_adjusted_count": exif_transposed_diff,
        "rgba_non255_alpha_count": rgba_non255_alpha,
        "rgba_min_alpha_observed": rgba_min_alpha,
        "letterbox_pad_fraction_224": {
            "mean": round(float(np.mean(pad_fracs)), 5),
            "min": round(float(np.min(pad_fracs)), 5),
            "max": round(float(np.max(pad_fracs)), 5),
        },
        "rgb_mean_0_1": [round(float(x), 4) for x in rgb_m.mean(axis=0)],
        "rgb_std_0_1": [round(float(x), 4) for x in rgb_s.mean(axis=0)],
        "hsv_saturation_mean_0_255": round(float(np.mean(hsv_s_means)), 2),
        "hsv_value_brightness_mean_0_255": round(float(np.mean(hsv_v_means)), 2),
        "green_canopy_fraction_mean": round(float(np.mean(green_fracs)), 4),
        "border_mean_brightness_0_255": round(float(np.mean(border_brightness)), 2),
        "border_near_white_fraction_mean": round(float(np.mean(border_white_fracs)), 4),
        "laplacian_sharpness_median": round(float(np.median(lap_vars)), 2),
        "laplacian_sharpness_mean": round(float(np.mean(lap_vars)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd_val_preds = load_csv(S52A_DIR / "validation_predictions.csv")
    ta_preds = load_csv(S52A_DIR / "track_a_predictions.csv")
    tb_preds = load_csv(S52A_DIR / "track_b_predictions.csv")
    ext_manifest = load_csv(S48_MANIFEST)
    pd_manifest = load_csv(PD_MANIFEST)

    ext_by_id = {r["ext_eval_id"]: r for r in ext_manifest}
    pd_train_rows = [r for r in pd_manifest if r["new_split"] == "train"]
    pd_val_rows = [r for r in pd_manifest if r["new_split"] == "validation"]
    # Verify NEVER reading test rows paths
    pd_val_meta_by_id = {r["image_id"]: r for r in pd_val_rows}

    # 1. Prediction & calibration audits
    val_audit = analyze_prediction_file(pd_val_preds, "image_id")
    ta_audit = analyze_prediction_file(ta_preds, "ext_eval_id")
    tb_audit = analyze_prediction_file(tb_preds, "ext_eval_id")

    # 2. Subgroup audits
    # PD Validation by variety
    val_by_variety: Dict[str, List[int]] = defaultdict(list)
    for r in pd_val_preds:
        val_by_variety[r["variety"]].append(int(r["is_correct"]))
    val_variety_acc = {
        v: {"count": len(vals), "correct": sum(vals), "accuracy": round(sum(vals) / len(vals), 5)}
        for v, vals in sorted(val_by_variety.items(), key=lambda x: len(x[1]), reverse=True)
    }

    # Track A by prefix series & RGBA vs RGB
    ta_by_series: Dict[str, List[dict]] = defaultdict(list)
    ta_by_mode: Dict[str, List[int]] = defaultdict(list)
    for r in ta_preds:
        ta_by_series[extract_sethy_series(r["rel_path"])].append(r)
        # Check PIL mode via actual file quickly or note PNG-in-jpg
        with Image.open(TRACK_A_ROOT / r["rel_path"]) as im:
            ta_by_mode[f"{im.format}_{im.mode}"].append(int(r["is_correct"]))

    ta_series_summary = {}
    for ser, srows in sorted(ta_by_series.items()):
        pred_dist = Counter(r["predicted_label"] for r in srows)
        ta_series_summary[ser] = {
            "true_class": srows[0]["true_label"],
            "count": len(srows),
            "correct": sum(int(r["is_correct"]) for r in srows),
            "accuracy": round(sum(int(r["is_correct"]) for r in srows) / len(srows), 4),
            "pred_distribution": dict(pred_dist),
        }

    ta_format_acc = {
        k: {"count": len(vals), "correct": sum(vals), "accuracy": round(sum(vals) / len(vals), 4)}
        for k, vals in sorted(ta_by_mode.items())
    }

    # Track B by provenance subgroup (GPS Sirajganj/Rajshahi vs Xiaomi co-campaign) & family
    tb_by_region: Dict[str, List[dict]] = defaultdict(list)
    tb_healthy_by_region: Dict[str, List[int]] = defaultdict(list)
    for r in tb_preds:
        reg = r["provenance_region"]
        tb_by_region[reg].append(r)
        if r["true_label"] == "normal":
            tb_healthy_by_region[reg].append(int(r["is_correct"]))

    tb_region_summary = {
        reg: {
            "count": len(srows),
            "correct": sum(int(r["is_correct"]) for r in srows),
            "accuracy": round(sum(int(r["is_correct"]) for r in srows) / len(srows), 4),
            "pred_distribution": dict(Counter(r["predicted_label"] for r in srows)),
            "healthy_count": len(tb_healthy_by_region[reg]),
            "healthy_specificity": round(
                sum(tb_healthy_by_region[reg]) / len(tb_healthy_by_region[reg]), 4
            )
            if tb_healthy_by_region[reg]
            else None,
        }
        for reg, srows in sorted(tb_by_region.items())
    }

    # 3. Domain pixel/geometry audits (PD train+val, Track A, Track B) - 0 PD test files touched
    dom_pd_train = inspect_domain_images(
        [(PD_RAW_ROOT / r["rel_path"], r["label"]) for r in pd_train_rows],
        "PaddyDoctor_Train_3379",
    )
    dom_pd_val = inspect_domain_images(
        [(PD_RAW_ROOT / r["rel_path"], r["label"]) for r in pd_val_rows],
        "PaddyDoctor_Val_748",
    )
    dom_track_a = inspect_domain_images(
        [(TRACK_A_ROOT / r["rel_path"], r["true_label"]) for r in ta_preds],
        "TrackA_Sethy_Odisha_683",
    )
    dom_track_b = inspect_domain_images(
        [(TRACK_B_ROOT / r["rel_path"], r["true_label"]) for r in tb_preds],
        "TrackB_Mendeley6A_Bangladesh_118",
    )

    # Also check class-conditional pixel stats on PD train vs Track A
    pd_train_class_stats = {}
    for cname in CLASSES:
        sub = [(PD_RAW_ROOT / r["rel_path"], r["label"]) for r in pd_train_rows if r["label"] == cname]
        st = inspect_domain_images(sub, f"PD_Train_{cname}")
        pd_train_class_stats[cname] = {
            "count": st["count"],
            "rgb_mean_0_1": st["rgb_mean_0_1"],
            "hsv_v": st["hsv_value_brightness_mean_0_255"],
            "green_frac": st["green_canopy_fraction_mean"],
            "border_white_frac": st["border_near_white_fraction_mean"],
        }

    ta_class_stats = {}
    for cname in ["bacterial_leaf_blight", "blast", "brown_spot"]:
        sub = [(TRACK_A_ROOT / r["rel_path"], r["true_label"]) for r in ta_preds if r["true_label"] == cname]
        st = inspect_domain_images(sub, f"TrackA_{cname}")
        ta_class_stats[cname] = {
            "count": st["count"],
            "pil_modes": st["pil_modes"],
            "rgb_mean_0_1": st["rgb_mean_0_1"],
            "hsv_v": st["hsv_value_brightness_mean_0_255"],
            "green_frac": st["green_canopy_fraction_mean"],
            "border_white_frac": st["border_near_white_fraction_mean"],
        }

    # Verify stage4.8 original_class -> canonical_class mapping check
    ext_label_map_check = sorted({(r["eval_track"], r["original_class"], r["canonical_class"]) for r in ext_manifest})

    out = {
        "stage": "Stage 5.2B External Failure & Preprocessing Audit",
        "pd_test_images_accessed": 0,
        "prediction_audits": {
            "paddy_doctor_validation_748": val_audit,
            "track_a_sethy_odisha_683": ta_audit,
            "track_b_mendeley6a_bangladesh_118": tb_audit,
        },
        "subgroup_audits": {
            "pd_val_by_variety": val_variety_acc,
            "track_a_by_series": ta_series_summary,
            "track_a_by_format_mode": ta_format_acc,
            "track_b_by_provenance_region": tb_region_summary,
        },
        "domain_geometry_and_pixel_audits": {
            "paddy_doctor_train": dom_pd_train,
            "paddy_doctor_val": dom_pd_val,
            "track_a_odisha": dom_track_a,
            "track_b_bangladesh": dom_track_b,
            "pd_train_per_class": pd_train_class_stats,
            "track_a_per_class": ta_class_stats,
        },
        "external_label_mapping_pairs_verified": [
            {"eval_track": a, "original_class": b, "canonical_class": c} for a, b, c in ext_label_map_check
        ],
    }

    with open(OUT_DIR / "stage5_2B_confusion_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("Saved stage5_2B_confusion_analysis.json cleanly.", flush=True)
    print(json.dumps({
        "val_ece": val_audit["ece_10bin"],
        "ta_ece": ta_audit["ece_10bin"],
        "tb_ece": tb_audit["ece_10bin"],
        "ta_format_acc": ta_format_acc,
        "pd_pad_mean": dom_pd_train["letterbox_pad_fraction_224"]["mean"],
        "ta_pad_mean": dom_track_a["letterbox_pad_fraction_224"]["mean"],
        "tb_pad_mean": dom_track_b["letterbox_pad_fraction_224"]["mean"],
        "ta_rgba_non255": dom_track_a["rgba_non255_alpha_count"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
