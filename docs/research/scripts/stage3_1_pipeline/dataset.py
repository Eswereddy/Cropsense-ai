"""Read-only frozen manifest verification and PyTorch streaming Dataset/DataLoader builders."""
from __future__ import annotations

import csv
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from config_loader import sha256_file


REQUIRED_MANIFEST_COLUMNS: Tuple[str, ...] = (
    "image_id",
    "rel_path",
    "label",
    "variety",
    "age",
    "sha256",
    "orig_family_id",
    "reconstructed_family_id",
    "new_split",
    "qa_flags",
)


def load_and_verify_frozen_manifest(
    cfg: Dict[str, Any],
    verify_disk_paths: bool = True,
) -> Dict[str, Any]:
    """Read frozen Stage 2.7 manifest in read-only mode and verify all invariants."""
    ds_cfg = cfg["dataset"]
    manifest_path = Path(ds_cfg["authoritative_manifest"])
    raw_root = Path(ds_cfg["raw_image_root"])

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Authoritative manifest not found: {manifest_path}")
    if verify_disk_paths and not raw_root.is_dir():
        raise FileNotFoundError(f"Raw image root not found: {raw_root}")

    observed_sha = sha256_file(manifest_path)
    expected_sha = str(ds_cfg["authoritative_manifest_sha256"]).upper()
    if observed_sha != expected_sha:
        raise AssertionError(f"Manifest SHA-256 mismatch: {observed_sha} != {expected_sha}")

    with open(manifest_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or any(col not in reader.fieldnames for col in REQUIRED_MANIFEST_COLUMNS):
            raise ValueError(f"Unexpected manifest columns: {reader.fieldnames}")
        rows = list(reader)

    expected_counts = ds_cfg["verified_counts"]
    if len(rows) != int(expected_counts["total"]):
        raise AssertionError(f"Total row count mismatch: {len(rows)} != {expected_counts['total']}")

    class_names = tuple(ds_cfg["class_mapping"]["class_names"])
    valid_labels = set(class_names)
    valid_splits = ("train", "validation", "test")

    records_by_split: Dict[str, List[dict]] = {s: [] for s in valid_splits}
    families_by_split: Dict[str, set] = defaultdict(set)
    hashes_by_split: Dict[str, set] = defaultdict(set)
    seen_ids = set()
    missing_paths: List[str] = []

    for row in rows:
        img_id = row["image_id"]
        if img_id in seen_ids:
            raise AssertionError(f"Duplicate image_id in manifest: {img_id}")
        seen_ids.add(img_id)

        label = row["label"]
        split = row["new_split"]
        if label not in valid_labels:
            raise AssertionError(f"Unexpected label {label!r} for {img_id}")
        if split not in valid_splits:
            raise AssertionError(f"Unexpected split {split!r} for {img_id}")

        if verify_disk_paths:
            full_path = raw_root / row["rel_path"]
            if not full_path.is_file():
                missing_paths.append(str(full_path))

        records_by_split[split].append(row)
        families_by_split[split].add(row["reconstructed_family_id"])
        hashes_by_split[split].add(row["sha256"].upper())

    if missing_paths:
        raise FileNotFoundError(
            f"{len(missing_paths)} manifest paths missing on disk (first: {missing_paths[0]})"
        )

    for sp in valid_splits:
        if len(records_by_split[sp]) != int(expected_counts[sp]):
            raise AssertionError(
                f"Split {sp!r} count mismatch: {len(records_by_split[sp])} != {expected_counts[sp]}"
            )

    tr_val_fam = families_by_split["train"] & families_by_split["validation"]
    tr_te_fam = families_by_split["train"] & families_by_split["test"]
    va_te_fam = families_by_split["validation"] & families_by_split["test"]
    if tr_val_fam or tr_te_fam or va_te_fam:
        raise AssertionError("Cross-split reconstructed_family_id overlap detected!")

    tr_val_sha = hashes_by_split["train"] & hashes_by_split["validation"]
    tr_te_sha = hashes_by_split["train"] & hashes_by_split["test"]
    va_te_sha = hashes_by_split["validation"] & hashes_by_split["test"]
    if tr_val_sha or tr_te_sha or va_te_sha:
        raise AssertionError("Cross-split exact SHA-256 overlap detected!")

    all_families = families_by_split["train"] | families_by_split["validation"] | families_by_split["test"]
    if len(all_families) != int(expected_counts["reconstructed_families"]):
        raise AssertionError(
            f"Reconstructed family count mismatch: {len(all_families)} != {expected_counts['reconstructed_families']}"
        )

    train_class_counts = Counter(r["label"] for r in records_by_split["train"])
    expected_train_cls = ds_cfg["train_class_counts"]
    for cname in class_names:
        if int(train_class_counts[cname]) != int(expected_train_cls[cname]):
            raise AssertionError(
                f"Train count mismatch for {cname!r}: {train_class_counts[cname]} != {expected_train_cls[cname]}"
            )

    per_split_class_counts = {
        sp: dict(Counter(r["label"] for r in records_by_split[sp])) for sp in valid_splits
    }

    return {
        "manifest_path": str(manifest_path),
        "manifest_sha256": observed_sha,
        "total_images": len(rows),
        "split_counts": {sp: len(records_by_split[sp]) for sp in valid_splits},
        "per_split_class_counts": per_split_class_counts,
        "train_class_counts": {c: int(train_class_counts[c]) for c in class_names},
        "total_reconstructed_families": len(all_families),
        "family_counts_by_split": {sp: len(families_by_split[sp]) for sp in valid_splits},
        "cross_split_family_overlap": 0,
        "cross_split_sha256_overlap": 0,
        "disk_paths_verified": len(rows) if verify_disk_paths else 0,
        "records_by_split": records_by_split,
    }


class PaddyDoctorManifestDataset(Dataset):
    """Streaming image dataset backed by verified manifest rows and a raw image root."""

    def __init__(
        self,
        records: Sequence[dict],
        image_root: str | Path,
        class_to_idx: Dict[str, int],
        transform: Callable[[Image.Image], torch.Tensor],
    ):
        self.records = list(records)
        self.image_root = Path(image_root)
        self.class_to_idx = {str(k): int(v) for k, v in class_to_idx.items()}
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict[str, str]]:
        row = self.records[idx]
        img_path = self.image_root / row["rel_path"]
        with Image.open(img_path) as im:
            tensor = self.transform(im)
        target = self.class_to_idx[row["label"]]
        meta = {
            "image_id": str(row.get("image_id", idx)),
            "reconstructed_family_id": str(row.get("reconstructed_family_id", "")),
            "variety": str(row.get("variety", "")),
            "age": str(row.get("age", "")),
            "qa_flags": str(row.get("qa_flags", "")),
            "label": str(row["label"]),
        }
        return tensor, target, meta


def seed_worker(worker_id: int) -> None:
    """Propagate torch generator seed deterministically to DataLoader worker processes."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: Optional[int] = None,
    pin_memory: bool = False,
) -> DataLoader:
    """Construct a reproducible PyTorch DataLoader with Windows-safe defaults."""
    if num_workers is None:
        num_workers = 0 if os.name == "nt" else 2

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        worker_init_fn=seed_worker if int(num_workers) > 0 else None,
        generator=generator if shuffle else None,
    )
