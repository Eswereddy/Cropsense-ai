"""Stage 5.2D empirical source/class confounding analysis across RiceLeafBD (956) and RiceLeafDiseaseBD (5,022)."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image, ImageOps

S52C_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2C_Dataset_Acquisition")
OUT_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2D_Indian_Anchor")


def load_clean_pools():
    rlbd_rows = list(csv.DictReader(open(S52C_DIR / "riceleafbd_manifest.csv", encoding="utf-8")))
    rldbd_all = list(csv.DictReader(open(S52C_DIR / "riceleafdiseasebd_manifest.csv", encoding="utf-8")))
    fams = defaultdict(list)
    for r in rldbd_all:
        fams[r["family_id"]].append(r)
    cc_fams = {fid for fid, grp in fams.items() if len({x["canonical_class"] for x in grp}) > 1}
    rldbd_clean = [r for r in rldbd_all if r["family_id"] not in cc_fams]
    assert len(rlbd_rows) == 956
    assert len(rldbd_clean) == 5022
    return rlbd_rows, rldbd_clean


def compute_cell_stats(items: List[tuple]) -> Dict[str, Any]:
    dims = Counter()
    aspects = []
    pad_fracs = []
    file_kb = []
    bytes_per_px = []
    exif_cam_cnt = 0
    messenger_name_cnt = 0
    rgb_means = []
    hsv_s = []
    hsv_v = []
    green_fracs = []
    lap_vars = []

    for path, row in items:
        fsize = path.stat().st_size
        file_kb.append(fsize / 1024.0)
        if "_n." in path.name.lower():
            messenger_name_cnt += 1
        if row.get("camera", ""):
            exif_cam_cnt += 1
        with Image.open(path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            w, h = rgb.size
            dims[f"{w}x{h}"] += 1
            aspects.append(round(w / float(h), 4))
            bytes_per_px.append(fsize / float(w * h))

            sc = 224.0 / float(max(w, h))
            nw = max(1, min(224, int(round(w * sc))))
            nh = max(1, min(224, int(round(h * sc))))
            pad_fracs.append(1.0 - (nw * nh) / float(224 * 224))

            small = rgb.resize((128, 128), Image.Resampling.BILINEAR)
            arr = np.asarray(small, dtype=np.uint8)
            rgb_means.append((arr.astype(np.float32) / 255.0).mean(axis=(0, 1)).tolist())
            hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
            hsv_s.append(float(hsv[:, :, 1].mean()))
            hsv_v.append(float(hsv[:, :, 2].mean()))
            green = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 30) & (hsv[:, :, 2] >= 30)
            green_fracs.append(float(green.mean()))
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            lap_vars.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

    rgb_m = np.asarray(rgb_means)
    return {
        "n_unique": len(items),
        "n_families": len({r["family_id"] for _, r in items}),
        "camera_exif_pct": round(100.0 * exif_cam_cnt / len(items), 2),
        "messenger_filename_pct": round(100.0 * messenger_name_cnt / len(items), 2),
        "top_dims": "; ".join(f"{k}({v})" for k, v in dims.most_common(3)),
        "mean_aspect_ratio": round(float(np.mean(aspects)), 4),
        "mean_224_letterbox_pad_pct": round(100.0 * float(np.mean(pad_fracs)), 2),
        "median_filesize_kb": round(float(np.median(file_kb)), 2),
        "median_bytes_per_pixel": round(float(np.median(bytes_per_px)), 4),
        "rgb_mean_r": round(float(rgb_m[:, 0].mean()), 4),
        "rgb_mean_g": round(float(rgb_m[:, 1].mean()), 4),
        "rgb_mean_b": round(float(rgb_m[:, 2].mean()), 4),
        "hsv_sat_mean": round(float(np.mean(hsv_s)), 2),
        "hsv_val_mean": round(float(np.mean(hsv_v)), 2),
        "green_canopy_frac_mean": round(float(np.mean(green_fracs)), 4),
        "laplacian_sharpness_median": round(float(np.median(lap_vars)), 2),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rlbd_rows, rldbd_clean = load_clean_pools()

    groups: Dict[tuple, List[tuple]] = defaultdict(list)
    for r in rlbd_rows:
        groups[("RiceLeafBD", r["canonical_class"])].append((S52C_DIR / "extracted_riceleafbd" / r["rel_path"], r))
    for r in rldbd_clean:
        groups[("RiceLeafDiseaseBD", r["canonical_class"])].append((S52C_DIR / "extracted_riceleafdiseasebd" / r["rel_path"], r))

    rows_out = []
    for (src, cls), items in sorted(groups.items()):
        st = compute_cell_stats(items)
        st["source_dataset"] = src
        st["canonical_class"] = cls
        rows_out.append(st)

    # Also compute Pool-level marginal shares per class so CSV shows exact 100% source exclusivity
    cls_totals = Counter()
    for ro in rows_out:
        cls_totals[ro["canonical_class"]] += ro["n_unique"]
    for ro in rows_out:
        ro["share_of_open_class_pct"] = round(100.0 * ro["n_unique"] / cls_totals[ro["canonical_class"]], 2)

    fieldnames = [
        "source_dataset",
        "canonical_class",
        "n_unique",
        "n_families",
        "share_of_open_class_pct",
        "camera_exif_pct",
        "messenger_filename_pct",
        "top_dims",
        "mean_aspect_ratio",
        "mean_224_letterbox_pad_pct",
        "median_filesize_kb",
        "median_bytes_per_pixel",
        "rgb_mean_r",
        "rgb_mean_g",
        "rgb_mean_b",
        "hsv_sat_mean",
        "hsv_val_mean",
        "green_canopy_frac_mean",
        "laplacian_sharpness_median",
    ]
    csv_path = OUT_DIR / "stage5_2D_source_class_confounding.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    # Compute exact mutual information I(Source; Class) across the 5,978 combined pool
    total = sum(ro["n_unique"] for ro in rows_out)
    p_src = Counter()
    p_cls = Counter()
    for ro in rows_out:
        p_src[ro["source_dataset"]] += ro["n_unique"]
        p_cls[ro["canonical_class"]] += ro["n_unique"]
    mi = 0.0
    h_cls = 0.0
    for c, n_c in p_cls.items():
        pc = n_c / total
        h_cls -= pc * math.log2(pc)
    for ro in rows_out:
        pxy = ro["n_unique"] / total
        px = p_src[ro["source_dataset"]] / total
        py = p_cls[ro["canonical_class"]] / total
        mi += pxy * math.log2(pxy / (px * py))

    # Also compute trivial heuristic accuracy: predict class=BLB if EXIF stripped & not 1024x1024 etc.
    summary = {
        "total_clean_unique": total,
        "entropy_class_bits": round(h_cls, 4),
        "mutual_info_source_class_bits": round(mi, 4),
        "nmi_source_class": round(mi / h_cls, 4),
        "cells": rows_out,
    }
    (OUT_DIR / "confounding_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"total": total, "H(Class)_bits": round(h_cls, 4), "I(Source;Class)_bits": round(mi, 4), "NMI": round(mi / h_cls, 4)}, indent=2))


if __name__ == "__main__":
    main()
