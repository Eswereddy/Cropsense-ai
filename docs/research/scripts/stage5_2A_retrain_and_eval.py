"""CropSense-XAI Stage 5.2A: Controlled RAM-Only EXP-4.3-P1 Retrain & Two-Track External Evaluation.

Strict compliance:
- Local CPU only (no cloud uploads).
- Authoritative Stage 2.7 manifest: train=3,379, val=748, test=756 STRICTLY SEALED (0 test images opened).
- Exact EXP-4.3-P1 hyperparameters from Stage 4.3/4.4.
- Transient IMAGENET1K_V1 TORCH_HOME deleted immediately after RAM load.
- Zero persistent .pth / .pt / .onnx / .ckpt / .safetensors model weights written to disk
  (Kaggle Paddy Doctor Section 7(B) / Stage 3.2B unresolved retention gate).
- Separate Track A (683 Odisha 3-class disease) and Track B (118 Bangladesh outdoor) evaluation
  from Stage 4.8 frozen_external_manifest.csv (pooled_4class_eligible = False).
"""
from __future__ import annotations

import copy
import csv
import gc
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

STAGE3_1_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage3_1_Pipeline_Implementation")
if str(STAGE3_1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_1_DIR))

from metrics import compute_classification_metrics  # noqa: E402
from preprocessing import letterbox_rgb_224  # noqa: E402

OUT_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2A_Model_Recovery")

PD_MANIFEST = Path(
    r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_7_Final_Dataset_Freeze\frozen_clean_baseline_4883_manifest.csv"
)
PD_MANIFEST_SHA256 = "D29BF9E8A2107B794A3209378593744732CA175DA03968ECD33D6218E03589C5"
PD_RAW_ROOT = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_PaddyDoctor_Audit\extracted_4class_raw")

EXP_YAML = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_3_Experiment_Design\proposed_experiment_configuration.yaml")
EXP_YAML_SHA256 = "F94B747A456A786DD396B57B7F64B7E8E0D09594544671D50F28C2C7EF79BB56"
STAGE4_4_YAML = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_4_EXP_4_3_P1_Training\experiment_configuration.yaml")
STAGE4_4_YAML_SHA256 = "07845BDED93C6E86D4949A8C5A79A40D0ADA6BF49FF51357764302B27A057949"

EXT_MANIFEST = Path(
    r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_8_External_Dataset_Preparation\frozen_external_manifest.csv"
)
EXT_MANIFEST_SHA256 = "B7D287209AB61320FCC42533E5E9C0A32BD30C5CAD0C67BF4FB2A746E49433EB"
TRACK_A_ROOT = Path(
    r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit\official_extracted\Rice Leaf Disease Images"
)
TRACK_B_ROOT = Path(
    r"C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\audit_workspace\Rice_V1_Mendeley_Stage3"
)

CANONICAL_CLASSES: Tuple[str, ...] = (
    "bacterial_leaf_blight",
    "blast",
    "brown_spot",
    "normal",
)
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
WEIGHT_EXTENSIONS = {".pth", ".pt", ".onnx", ".safetensors", ".ckpt", ".bin"}

SEED = 42
BATCH_SIZE = 16
MAX_EPOCHS = 30
PATIENCE = 6
MIN_DELTA = 0.0001
CLASS_WEIGHTS = [1.4698, 0.7633, 1.0149, 0.7520]
LABEL_SMOOTHING = 0.05
DROPOUT_P = 0.35
BACKBONE_LR = 5e-5
CLASSIFIER_LR = 5e-4
WEIGHT_DECAY = 0.01
PRETRAINED_URL = "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"
EXPECTED_PRETRAINED_SHA256 = "047DCFF4ADDEF86EA5BC2EFF13C9614DC11F47AB1160D0A71A25E7DB994F4E1F"

MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
PAD_RGB = (124, 116, 104)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def apply_reproducibility() -> None:
    os.environ["PYTHONHASHSEED"] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class Exp43P1Augment:
    """EXP-4.3-P1 train-only conservative augmentation (no vertical flip, no hue jitter)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < 0.50:
            img = ImageOps.mirror(img)
        if random.random() < 0.50:
            angle = random.uniform(-15.0, 15.0)
            img = img.rotate(
                angle,
                resample=Image.Resampling.BILINEAR,
                expand=False,
                fillcolor=PAD_RGB,
            )
        if random.random() < 0.50:
            w, h = img.size
            frac = random.uniform(0.80, 1.00)
            cw = max(16, int(round(w * frac)))
            ch = max(16, int(round(h * frac)))
            x0 = random.randint(0, max(0, w - cw))
            y0 = random.randint(0, max(0, h - ch))
            img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.BILINEAR)
        if random.random() < 0.50:
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.50:
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.15))
        if random.random() < 0.30:
            img = ImageEnhance.Color(img).enhance(random.uniform(0.90, 1.10))
        return img


def preprocess_pil_to_tensor(img: Image.Image, augmentor: Optional[Exp43P1Augment] = None) -> torch.Tensor:
    processed = letterbox_rgb_224(img, target_size=224, pad_rgb=PAD_RGB)
    if augmentor is not None:
        processed = augmentor(processed)
    arr = np.asarray(processed, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    norm = (chw - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(norm, dtype=np.float32))


class RiceImageListDataset(Dataset):
    """Manifest-backed read-only dataset returning (tensor, target_idx, record_idx)."""

    def __init__(self, items: Sequence[Tuple[Path, int]], is_train: bool) -> None:
        self.items = list(items)
        self.augmentor = Exp43P1Augment() if is_train else None

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, int]:
        path, label_idx = self.items[idx]
        with Image.open(path) as img:
            tensor = preprocess_pil_to_tensor(img, self.augmentor)
        return tensor, label_idx, idx


def find_weight_files(root: Path) -> List[str]:
    found: List[str] = []
    if not root.exists():
        return found
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in WEIGHT_EXTENSIONS:
            found.append(str(p))
    return sorted(found)


def verify_and_load_inputs() -> Tuple[List[dict], List[dict], List[dict], List[dict]]:
    if sha256_file(PD_MANIFEST) != PD_MANIFEST_SHA256:
        raise AssertionError("Stage 2.7 manifest SHA-256 mismatch.")
    if sha256_file(EXP_YAML) != EXP_YAML_SHA256:
        raise AssertionError("Stage 4.4 experiment YAML SHA-256 mismatch.")
    if sha256_file(EXT_MANIFEST) != EXT_MANIFEST_SHA256:
        raise AssertionError("Stage 4.8 external manifest SHA-256 mismatch.")

    with open(PD_MANIFEST, "r", encoding="utf-8", newline="") as f:
        pd_rows = list(csv.DictReader(f))
    if len(pd_rows) != 4883:
        raise AssertionError(f"Expected 4883 PD rows, got {len(pd_rows)}")

    train_rows = [r for r in pd_rows if r["new_split"] == "train"]
    val_rows = [r for r in pd_rows if r["new_split"] == "validation"]
    test_rows = [r for r in pd_rows if r["new_split"] == "test"]
    if (len(train_rows), len(val_rows), len(test_rows)) != (3379, 748, 756):
        raise AssertionError(f"Unexpected split counts: {(len(train_rows), len(val_rows), len(test_rows))}")

    train_fams = {r["reconstructed_family_id"] for r in train_rows}
    val_fams = {r["reconstructed_family_id"] for r in val_rows}
    if train_fams & val_fams:
        raise AssertionError("Cross-split family overlap between train and validation.")

    for r in train_rows + val_rows:
        p = PD_RAW_ROOT / r["rel_path"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing PD train/val image: {p}")

    # Deliberately DO NOT open any test_rows image files — keep 756 test split sealed!
    with open(EXT_MANIFEST, "r", encoding="utf-8", newline="") as f:
        ext_rows = list(csv.DictReader(f))
    if len(ext_rows) != 801:
        raise AssertionError(f"Expected 801 external rows, got {len(ext_rows)}")

    track_a_rows = [r for r in ext_rows if r["eval_track"] == "Track_A_Sethy_Odisha_Disease_3Class"]
    track_b_rows = [r for r in ext_rows if r["eval_track"] == "Track_B_Mendeley6A_Bangladesh_Outdoor"]
    if (len(track_a_rows), len(track_b_rows)) != (683, 118):
        raise AssertionError(f"Unexpected external track counts: {(len(track_a_rows), len(track_b_rows))}")

    for r in track_a_rows:
        p = TRACK_A_ROOT / r["rel_path"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing Track A image: {p}")
    for r in track_b_rows:
        p = TRACK_B_ROOT / r["rel_path"]
        if not p.is_file():
            raise FileNotFoundError(f"Missing Track B image: {p}")

    return train_rows, val_rows, track_a_rows, track_b_rows


def load_pretrained_mobilenet_in_isolated_temp() -> Tuple[nn.Module, Dict[str, Any]]:
    temp_hub = Path(tempfile.mkdtemp(prefix="cropsense_stage5_2a_torch_"))
    prev_torch_home = os.environ.get("TORCH_HOME")
    os.environ["TORCH_HOME"] = str(temp_hub)
    t0 = time.perf_counter()
    try:
        weights_enum = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model = mobilenet_v3_small(weights=weights_enum)
        dl_sec = time.perf_counter() - t0
        pth_files = list(temp_hub.rglob("*.pth"))
        if len(pth_files) != 1:
            raise RuntimeError(f"Expected 1 cached .pth in isolated TORCH_HOME, found {len(pth_files)}")
        pth_sha = sha256_file(pth_files[0])
        pth_size = pth_files[0].stat().st_size
        if pth_sha != EXPECTED_PRETRAINED_SHA256:
            raise AssertionError(f"Pretrained SHA mismatch: {pth_sha} != {EXPECTED_PRETRAINED_SHA256}")
    finally:
        if prev_torch_home is None:
            os.environ.pop("TORCH_HOME", None)
        else:
            os.environ["TORCH_HOME"] = prev_torch_home
        shutil.rmtree(temp_hub, ignore_errors=True)

    # Replace dropout p=0.35 and 4-class head
    if not isinstance(model.classifier[2], nn.Dropout):
        raise TypeError(f"Expected Dropout at classifier[2], got {type(model.classifier[2])}")
    model.classifier[2].p = DROPOUT_P
    last = model.classifier[-1]
    if not isinstance(last, nn.Linear):
        raise TypeError(f"Expected Linear at classifier[-1], got {type(last)}")
    model.classifier[-1] = nn.Linear(last.in_features, len(CANONICAL_CLASSES))

    meta = {
        "weights_enum": "MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        "url": PRETRAINED_URL,
        "sha256": pth_sha,
        "size_bytes": pth_size,
        "download_sec": round(dl_sec, 3),
        "temp_cache_removed": not temp_hub.exists(),
        "classifier_dropout_p": float(model.classifier[2].p),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    return model, meta


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []
    for inputs, targets, _ in loader:
        inputs = inputs.to(device)
        logits = model(inputs)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        all_targets.extend(targets.tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.append(probs.cpu().numpy())
    return (
        np.asarray(all_targets, dtype=np.int64),
        np.asarray(all_preds, dtype=np.int64),
        np.concatenate(all_probs, axis=0),
    )


def save_predictions_csv(
    path: Path,
    rows: Sequence[dict],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    id_key: str,
    true_key: str,
    extra_keys: Sequence[str],
) -> None:
    fieldnames = (
        [id_key, *extra_keys, "true_label", "predicted_label", "is_correct", "confidence", "margin"]
        + [f"prob_{c}" for c in CANONICAL_CLASSES]
    )
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r, yt, yp, pr in zip(rows, y_true.tolist(), y_pred.tolist(), probs):
            sorted_p = np.sort(pr)
            margin = float(sorted_p[-1] - sorted_p[-2])
            rec = {
                id_key: r[id_key],
                "true_label": CANONICAL_CLASSES[yt],
                "predicted_label": CANONICAL_CLASSES[yp],
                "is_correct": int(yt == yp),
                "confidence": f"{float(pr[yp]):.6f}",
                "margin": f"{margin:.6f}",
            }
            for k in extra_keys:
                rec[k] = r.get(k, "")
            for ci, cname in enumerate(CANONICAL_CLASSES):
                rec[f"prob_{cname}"] = f"{float(pr[ci]):.6f}"
            w.writerow(rec)


def summarize_track(
    track_name: str,
    rows: Sequence[dict],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
) -> Dict[str, Any]:
    num_classes = len(CANONICAL_CLASSES)
    cm = np.bincount(y_true * num_classes + y_pred, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    present_indices = [i for i in range(num_classes) if int((y_true == i).sum()) > 0]
    acc = float((y_true == y_pred).mean())

    per_class: Dict[str, Dict[str, Any]] = {}
    f1s_present: List[float] = []
    prec_present: List[float] = []
    rec_present: List[float] = []

    for i, cname in enumerate(CANONICAL_CLASSES):
        sup = int(cm[i, :].sum())
        pred_cnt = int(cm[:, i].sum())
        tp = int(cm[i, i])
        prec = float(tp / pred_cnt) if pred_cnt > 0 else None
        rec = float(tp / sup) if sup > 0 else None
        f1 = (
            float(2 * prec * rec / (prec + rec))
            if (prec is not None and rec is not None and (prec + rec) > 0)
            else (0.0 if sup > 0 else None)
        )
        per_class[cname] = {
            "support": sup,
            "predicted_count": pred_cnt,
            "tp": tp,
            "precision": round(prec, 5) if prec is not None else None,
            "recall": round(rec, 5) if rec is not None else None,
            "f1": round(f1, 5) if f1 is not None else None,
        }
        if sup > 0:
            prec_present.append(prec if prec is not None else 0.0)
            rec_present.append(rec if rec is not None else 0.0)
            f1s_present.append(f1 if f1 is not None else 0.0)

    max_probs = probs.max(axis=1)
    sorted_probs = np.sort(probs, axis=1)
    margins = sorted_probs[:, -1] - sorted_probs[:, -2]

    # Family-level clustering stats
    fam_groups: Dict[str, List[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        fam_groups[r["family_id"]].append(int(y_true[idx] == y_pred[idx]))
    fam_all_correct = sum(1 for vals in fam_groups.values() if all(v == 1 for v in vals))
    fam_majority_correct = sum(1 for vals in fam_groups.values() if sum(vals) >= len(vals) / 2.0)

    normal_idx = CLASS_TO_IDX["normal"]
    diseased_mask = y_true != normal_idx
    false_normal_on_diseased = (
        int((y_pred[diseased_mask] == normal_idx).sum()) if int(diseased_mask.sum()) > 0 else 0
    )

    out: Dict[str, Any] = {
        "track": track_name,
        "n_samples": int(len(rows)),
        "n_correct": int((y_true == y_pred).sum()),
        "n_errors": int((y_true != y_pred).sum()),
        "n_families": int(len(fam_groups)),
        "families_all_correct": int(fam_all_correct),
        "families_majority_correct": int(fam_majority_correct),
        "overall_accuracy_4class_head": round(acc, 5),
        "present_classes": [CANONICAL_CLASSES[i] for i in present_indices],
        "macro_precision_present_classes": round(float(np.mean(prec_present)), 5),
        "macro_recall_present_classes": round(float(np.mean(rec_present)), 5),
        "macro_f1_present_classes": round(float(np.mean(f1s_present)), 5),
        "confusion_matrix_4x4": cm.tolist(),
        "predicted_class_counts": {CANONICAL_CLASSES[i]: int(cm[:, i].sum()) for i in range(num_classes)},
        "false_normal_on_diseased_count": false_normal_on_diseased,
        "diseased_support": int(diseased_mask.sum()),
        "mean_confidence": round(float(max_probs.mean()), 5),
        "mean_confidence_correct": round(float(max_probs[y_true == y_pred].mean()), 5)
        if int((y_true == y_pred).sum()) > 0
        else None,
        "mean_confidence_error": round(float(max_probs[y_true != y_pred].mean()), 5)
        if int((y_true != y_pred).sum()) > 0
        else None,
        "mean_margin": round(float(margins.mean()), 5),
        "per_class": per_class,
    }

    # Additional track-specific conditional metric for Track A (non-normal disease prediction restricted to 3 disease classes)
    if track_name.startswith("Track_A"):
        non_norm_mask = y_pred != normal_idx
        cond_acc = float((y_true[non_norm_mask] == y_pred[non_norm_mask]).mean()) if non_norm_mask.any() else 0.0
        # Also argmax restricted over disease logits [0, 1, 2]
        dis_pred = np.argmax(probs[:, :3], axis=1)
        cm3 = np.bincount(y_true * 3 + dis_pred, minlength=9).reshape(3, 3)
        tp3 = np.diag(cm3).astype(np.float64)
        p3 = np.divide(tp3, cm3.sum(axis=0), out=np.zeros_like(tp3), where=cm3.sum(axis=0) > 0)
        r3 = np.divide(tp3, cm3.sum(axis=1), out=np.zeros_like(tp3), where=cm3.sum(axis=1) > 0)
        f13 = np.divide(2 * p3 * r3, p3 + r3, out=np.zeros_like(tp3), where=(p3 + r3) > 0)
        out["track_a_disease_only_diagnostics"] = {
            "non_normal_predictions_count": int(non_norm_mask.sum()),
            "conditional_accuracy_when_non_normal_predicted": round(cond_acc, 5),
            "argmax_over_3_disease_classes_accuracy": round(float((y_true == dis_pred).mean()), 5),
            "argmax_over_3_disease_classes_macro_f1": round(float(f13.mean()), 5),
            "argmax_over_3_disease_classes_cm3x3": cm3.tolist(),
        }

    # Track B breakdown by variety/device/GPS if present
    if track_name.startswith("Track_B"):
        norm_mask = y_true == normal_idx
        out["track_b_specificity_diagnostics"] = {
            "healthy_support": int(norm_mask.sum()),
            "healthy_correct_specificity": round(float((y_pred[norm_mask] == normal_idx).mean()), 5),
            "healthy_false_disease_alarms": int((y_pred[norm_mask] != normal_idx).sum()),
            "healthy_false_alarm_breakdown": dict(
                Counter(CANONICAL_CLASSES[p] for p in y_pred[norm_mask].tolist() if p != normal_idx)
            ),
        }

    return out


def save_track_reports(prefix: str, summary: Dict[str, Any]) -> None:
    cm = np.asarray(summary["confusion_matrix_4x4"], dtype=np.int64)
    cm_path = OUT_DIR / f"{prefix}_confusion_matrix.csv"
    with open(cm_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", *CANONICAL_CLASSES])
        for i, cname in enumerate(CANONICAL_CLASSES):
            w.writerow([cname, *cm[i].tolist()])

    cr_path = OUT_DIR / f"{prefix}_classification_report.csv"
    with open(cr_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "support", "predicted_count", "tp", "precision", "recall", "f1"])
        for cname in CANONICAL_CLASSES:
            d = summary["per_class"][cname]
            w.writerow(
                [
                    cname,
                    d["support"],
                    d["predicted_count"],
                    d["tp"],
                    d["precision"] if d["precision"] is not None else "N/A",
                    d["recall"] if d["recall"] is not None else "N/A",
                    d["f1"] if d["f1"] is not None else "N/A",
                ]
            )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_start = time.perf_counter()
    apply_reproducibility()
    device = torch.device("cpu")

    print("Stage 5.2A: Verifying sealed manifests and inputs...", flush=True)
    train_rows, val_rows, track_a_rows, track_b_rows = verify_and_load_inputs()
    print(
        f"Verified PD train={len(train_rows)}, val={len(val_rows)} (test=756 SEALED), "
        f"Track A={len(track_a_rows)}, Track B={len(track_b_rows)}",
        flush=True,
    )

    model, pretrained_meta = load_pretrained_mobilenet_in_isolated_temp()
    model.to(device)
    print(
        f"Loaded IMAGENET1K_V1 into RAM (sha256={pretrained_meta['sha256'][:12]}..., "
        f"temp_cache_removed={pretrained_meta['temp_cache_removed']})",
        flush=True,
    )

    train_items = [(PD_RAW_ROOT / r["rel_path"], CLASS_TO_IDX[r["label"]]) for r in train_rows]
    val_items = [(PD_RAW_ROOT / r["rel_path"], CLASS_TO_IDX[r["label"]]) for r in val_rows]
    track_a_items = [(TRACK_A_ROOT / r["rel_path"], CLASS_TO_IDX[r["canonical_class"]]) for r in track_a_rows]
    track_b_items = [(TRACK_B_ROOT / r["rel_path"], CLASS_TO_IDX[r["canonical_class"]]) for r in track_b_rows]

    train_gen = torch.Generator()
    train_gen.manual_seed(SEED)
    train_loader = DataLoader(
        RiceImageListDataset(train_items, is_train=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        generator=train_gen,
    )
    val_loader = DataLoader(
        RiceImageListDataset(val_items, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    track_a_loader = DataLoader(
        RiceImageListDataset(track_a_items, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    track_b_loader = DataLoader(
        RiceImageListDataset(track_b_items, is_train=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    weight_tensor = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in model.features.parameters() if p.requires_grad], "lr": BACKBONE_LR},
            {"params": [p for p in model.classifier.parameters() if p.requires_grad], "lr": CLASSIFIER_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6
    )

    best_val_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state_ram: Optional[Dict[str, torch.Tensor]] = None
    no_improve_epochs = 0
    history: List[Dict[str, Any]] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        tr_y: List[int] = []
        tr_p: List[int] = []
        tr_probs_list: List[np.ndarray] = []

        for inputs, targets, _ in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            bs = inputs.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
            with torch.no_grad():
                pr = torch.softmax(logits, dim=1)
                pd = torch.argmax(pr, dim=1)
                tr_y.extend(targets.cpu().tolist())
                tr_p.extend(pd.cpu().tolist())
                tr_probs_list.append(pr.cpu().numpy())

        tr_metrics = compute_classification_metrics(tr_y, tr_p, np.concatenate(tr_probs_list, axis=0), CANONICAL_CLASSES)
        tr_loss = tr_loss_sum / max(1, tr_n)

        # Validation epoch
        model.eval()
        va_loss_sum = 0.0
        va_n = 0
        va_y: List[int] = []
        va_p: List[int] = []
        va_probs_list: List[np.ndarray] = []
        with torch.no_grad():
            for inputs, targets, _ in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs)
                loss = criterion(logits, targets)
                bs = inputs.size(0)
                va_loss_sum += float(loss.item()) * bs
                va_n += bs
                pr = torch.softmax(logits, dim=1)
                pd = torch.argmax(pr, dim=1)
                va_y.extend(targets.cpu().tolist())
                va_p.extend(pd.cpu().tolist())
                va_probs_list.append(pr.cpu().numpy())

        va_metrics = compute_classification_metrics(va_y, va_p, np.concatenate(va_probs_list, axis=0), CANONICAL_CLASSES)
        va_loss = va_loss_sum / max(1, va_n)
        va_f1 = float(va_metrics["macro_f1"])
        va_acc = float(va_metrics["accuracy"])

        scheduler.step(va_f1)
        is_best = False
        if va_f1 > best_val_macro_f1 + MIN_DELTA:
            best_val_macro_f1 = va_f1
            best_val_loss = va_loss
            best_epoch = epoch
            best_state_ram = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
            is_best = True
        else:
            no_improve_epochs += 1

        ep_sec = time.perf_counter() - ep_t0
        rec = {
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            "train_macro_f1": round(float(tr_metrics["macro_f1"]), 5),
            "val_loss": round(va_loss, 6),
            "val_macro_f1": round(va_f1, 5),
            "val_accuracy": round(va_acc, 5),
            "is_best": is_best,
            "backbone_lr": optimizer.param_groups[0]["lr"],
            "classifier_lr": optimizer.param_groups[1]["lr"],
            "epoch_wall_sec": round(ep_sec, 2),
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS}: tr_loss={rec['train_loss']:.4f} "
            f"val_loss={rec['val_loss']:.4f} val_f1={rec['val_macro_f1']:.5f} "
            f"val_acc={rec['val_accuracy']:.5f} best={is_best} ({ep_sec:.1f}s)",
            flush=True,
        )
        if no_improve_epochs >= PATIENCE:
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}).", flush=True)
            break

    if best_state_ram is None:
        raise RuntimeError("No best RAM state captured.")

    ram_bytes = sum(t.numel() * t.element_size() for t in best_state_ram.values())
    model.load_state_dict(best_state_ram)
    best_state_ram.clear()
    best_state_ram = None

    print(f"Restored best Epoch {best_epoch} RAM state ({ram_bytes / (1024*1024):.4f} MB). Running validation check & External Tracks A/B...", flush=True)

    # Same-session validation check (no test split access!)
    val_y, val_p, val_probs = run_inference(model, val_loader, device)
    val_metrics_final = compute_classification_metrics(val_y, val_p, val_probs, CANONICAL_CLASSES)
    save_predictions_csv(
        OUT_DIR / "validation_predictions.csv",
        val_rows,
        val_y,
        val_p,
        val_probs,
        id_key="image_id",
        true_key="label",
        extra_keys=("variety", "reconstructed_family_id", "rel_path"),
    )

    # Same-session Track A evaluation
    ta_y, ta_p, ta_probs = run_inference(model, track_a_loader, device)
    ta_summary = summarize_track("Track_A_Sethy_Odisha_Disease_3Class", track_a_rows, ta_y, ta_p, ta_probs)
    save_predictions_csv(
        OUT_DIR / "track_a_predictions.csv",
        track_a_rows,
        ta_y,
        ta_p,
        ta_probs,
        id_key="ext_eval_id",
        true_key="canonical_class",
        extra_keys=("family_id", "original_class", "provenance_region", "rel_path"),
    )
    save_track_reports("track_a", ta_summary)

    # Same-session Track B evaluation
    tb_y, tb_p, tb_probs = run_inference(model, track_b_loader, device)
    tb_summary = summarize_track("Track_B_Mendeley6A_Bangladesh_Outdoor", track_b_rows, tb_y, tb_p, tb_probs)
    save_predictions_csv(
        OUT_DIR / "track_b_predictions.csv",
        track_b_rows,
        tb_y,
        tb_p,
        tb_probs,
        id_key="ext_eval_id",
        true_key="canonical_class",
        extra_keys=("family_id", "original_class", "provenance_region", "rel_path"),
    )
    save_track_reports("track_b", tb_summary)

    # Save training history CSV
    with open(OUT_DIR / "training_history.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    # Release RAM weights strictly before exit
    del model, optimizer, scheduler
    gc.collect()

    weight_files = find_weight_files(OUT_DIR)
    if weight_files:
        raise RuntimeError(f"Weight persistence violation detected: {weight_files}")

    total_sec = time.perf_counter() - run_start
    summary = {
        "stage": "Stage 5.2A Controlled Retrain + External Evaluation",
        "completed_epochs": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_macro_f1, 5),
        "best_val_loss": round(best_val_loss, 6),
        "best_val_accuracy": round(float(val_metrics_final["accuracy"]), 5),
        "best_val_roc_auc_macro_ovr": round(float(val_metrics_final["macro_roc_auc_ovr"]), 5)
        if isinstance(val_metrics_final.get("macro_roc_auc_ovr"), (int, float))
        else val_metrics_final.get("macro_roc_auc_ovr"),
        "val_per_class": val_metrics_final["per_class"],
        "ram_state_mb": round(ram_bytes / (1024 * 1024), 4),
        "persistent_weight_files_created": len(weight_files),
        "pd_test_images_accessed": 0,
        "pretrained_meta": pretrained_meta,
        "total_wall_sec": round(total_sec, 2),
        "track_a_summary": ta_summary,
        "track_b_summary": tb_summary,
    }
    with open(OUT_DIR / "external_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Stage 5.2A DONE:", json.dumps({
        "best_epoch": best_epoch,
        "best_val_macro_f1": summary["best_val_macro_f1"],
        "track_a_acc": ta_summary["overall_accuracy_4class_head"],
        "track_a_3cls_macro_f1": ta_summary["macro_f1_present_classes"],
        "track_b_acc": tb_summary["overall_accuracy_4class_head"],
        "track_b_healthy_spec": tb_summary["track_b_specificity_diagnostics"]["healthy_correct_specificity"],
        "persistent_weights": len(weight_files),
        "total_min": round(total_sec / 60.0, 2),
    }), flush=True)


if __name__ == "__main__":
    main()
