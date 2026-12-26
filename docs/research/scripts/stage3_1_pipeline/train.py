"""Modular training loop, validation loop, and licensing-gated runner."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config_loader import apply_reproducibility_settings, load_config, resolve_runtime_profile
from dataset import PaddyDoctorManifestDataset, build_dataloader, load_and_verify_frozen_manifest
from losses import build_weighted_cross_entropy_loss, compute_inverse_frequency_weights, verify_weights_against_config
from metrics import CheckpointSelectionTracker, compute_classification_metrics
from model import build_mobilenet_v3_small, build_optimizer_and_scheduler
from preprocessing import PreprocessingPipeline


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Run one training epoch and return loss + training classification metrics."""
    model.train()
    running_loss = 0.0
    total_samples = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    probs_batches: List[np.ndarray] = []

    for batch in loader:
        inputs, targets = batch[0].to(device), batch[1].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        bsz = inputs.size(0)
        running_loss += float(loss.item()) * bsz
        total_samples += bsz

        with torch.no_grad():
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            probs_batches.append(probs.cpu().numpy())

    avg_loss = running_loss / max(1, total_samples)
    probs_all = np.concatenate(probs_batches, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred, probs_all, class_names)
    metrics["loss"] = round(avg_loss, 6)
    return metrics


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: Sequence[str],
) -> Dict[str, Any]:
    """Run deterministic validation epoch and return loss + validation classification metrics."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    probs_batches: List[np.ndarray] = []

    for batch in loader:
        inputs, targets = batch[0].to(device), batch[1].to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)

        bsz = inputs.size(0)
        running_loss += float(loss.item()) * bsz
        total_samples += bsz

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        probs_batches.append(probs.cpu().numpy())

    avg_loss = running_loss / max(1, total_samples)
    probs_all = np.concatenate(probs_batches, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred, probs_all, class_names)
    metrics["loss"] = round(avg_loss, 6)
    return metrics


def run_training_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    device: torch.device,
    cfg: Dict[str, Any],
    max_epochs: Optional[int] = None,
    save_checkpoints: bool = False,
    checkpoint_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute epoch loop with ReduceLROnPlateau and CheckpointSelectionTracker on val_macro_f1."""
    if save_checkpoints:
        gate = cfg["licensing_gate"].get("derived_weight_retention", "Unclear; clarification required")
        if gate != "Explicitly permitted by supplied rules":
            raise PermissionError(
                f"Checkpoint saving is blocked by Stage 2.2 derived_weight_retention gate ({gate!r})."
            )
        if checkpoint_dir is None:
            raise ValueError("checkpoint_dir must be provided when save_checkpoints=True")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    ep_cfg = cfg["training_proposed"]["epochs"]
    num_epochs = int(ep_cfg["max_epochs"] if max_epochs is None else max_epochs)
    patience = int(ep_cfg["early_stopping_patience"])
    min_delta = float(ep_cfg["min_delta"])
    class_names = cfg["dataset"]["class_mapping"]["class_names"]

    tracker = CheckpointSelectionTracker(patience=patience, min_delta=min_delta)
    history: List[Dict[str, Any]] = []
    best_epoch_weights: Optional[Dict[str, torch.Tensor]] = None

    for epoch in range(1, num_epochs + 1):
        tr_res = train_one_epoch(model, train_loader, criterion, optimizer, device, class_names)
        va_res = validate_one_epoch(model, val_loader, criterion, device, class_names)

        scheduler.step(float(va_res["macro_f1"]))
        decision = tracker.step(
            epoch=epoch,
            val_macro_f1=float(va_res["macro_f1"]),
            val_loss=float(va_res["loss"]),
        )

        if decision.is_best and save_checkpoints and checkpoint_dir is not None:
            best_epoch_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "epoch": epoch,
                    "architecture": cfg["model"]["architecture"],
                    "num_classes": int(cfg["model"]["num_classes"]),
                    "class_to_idx": cfg["dataset"]["class_mapping"]["class_to_idx"],
                    "val_macro_f1": float(va_res["macro_f1"]),
                    "val_loss": float(va_res["loss"]),
                    "model_state_dict": best_epoch_weights,
                },
                checkpoint_dir / "best_model.pth",
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_res["loss"],
                "train_macro_f1": tr_res["macro_f1"],
                "val_loss": va_res["loss"],
                "val_macro_f1": va_res["macro_f1"],
                "val_accuracy": va_res["accuracy"],
                "is_best": decision.is_best,
                "backbone_lr": optimizer.param_groups[0]["lr"],
                "classifier_lr": optimizer.param_groups[1]["lr"],
            }
        )

        if decision.should_stop:
            break

    return {
        "history": history,
        "best_epoch": tracker.best_epoch,
        "best_val_macro_f1": tracker.best_macro_f1,
        "best_val_loss": tracker.best_val_loss,
        "checkpoints_written": bool(save_checkpoints),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Stage 3.1 Paddy Doctor baseline trainer (gated).")
    parser.add_argument("--config", required=True, help="Path to Stage 3.0 training_configuration.yaml")
    parser.add_argument("--prefer-cloud", action="store_true", help="Request cloud profile (blocked under Stage 2.2)")
    parser.add_argument(
        "--authorize-local-training",
        action="store_true",
        help="Explicit opt-in required before running real Paddy Doctor dataset training.",
    )
    parser.add_argument("--save-checkpoints", action="store_true", help="Save checkpoints (blocked under Stage 2.2)")
    parser.add_argument("--use-pretrained", action="store_true", help="Download/use IMAGENET1K_V1 weights")
    args = parser.parse_args(argv)

    if not args.authorize_local_training:
        raise PermissionError(
            "Real Paddy Doctor training is disabled by default in Stage 3.1. "
            "Run synthetic_dry_run.py for verification or explicitly pass --authorize-local-training in a later stage."
        )

    cfg, _ = load_config(args.config)
    apply_reproducibility_settings(cfg)
    profile = resolve_runtime_profile(cfg, prefer_cloud=args.prefer_cloud)
    manifest_info = load_and_verify_frozen_manifest(cfg, verify_disk_paths=True)

    class_names = cfg["dataset"]["class_mapping"]["class_names"]
    weights_dict = compute_inverse_frequency_weights(manifest_info["train_class_counts"], class_names)
    ordered_weights = verify_weights_against_config(weights_dict, cfg)

    device = torch.device(str(profile["device"]))
    model, _, _ = build_mobilenet_v3_small(
        num_classes=int(cfg["model"]["num_classes"]),
        use_pretrained=bool(args.use_pretrained),
    )
    model.to(device)

    criterion = build_weighted_cross_entropy_loss(ordered_weights, device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)

    raw_root = cfg["dataset"]["raw_image_root"]
    class_to_idx = cfg["dataset"]["class_mapping"]["class_to_idx"]
    train_ds = PaddyDoctorManifestDataset(
        manifest_info["records_by_split"]["train"],
        raw_root,
        class_to_idx,
        PreprocessingPipeline(cfg, is_train=True),
    )
    val_ds = PaddyDoctorManifestDataset(
        manifest_info["records_by_split"]["validation"],
        raw_root,
        class_to_idx,
        PreprocessingPipeline(cfg, is_train=False),
    )

    seed = int(cfg["reproducibility"]["seed"])
    train_loader = build_dataloader(
        train_ds,
        batch_size=int(profile["batch_size"]),
        shuffle=True,
        seed=seed,
        num_workers=int(profile["num_workers"]),
        pin_memory=bool(profile["pin_memory"]),
    )
    val_loader = build_dataloader(
        val_ds,
        batch_size=int(profile["batch_size"]),
        shuffle=False,
        seed=seed,
        num_workers=int(profile["num_workers"]),
        pin_memory=bool(profile["pin_memory"]),
    )

    run_training_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        cfg=cfg,
        save_checkpoints=bool(args.save_checkpoints),
    )


if __name__ == "__main__":
    main()
