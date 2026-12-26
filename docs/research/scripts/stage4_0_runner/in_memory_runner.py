"""Isolated in-memory local training runner: zero persistent weight files, single-pass test."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

STAGE3_1_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage3_1_Pipeline_Implementation")
if str(STAGE3_1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_1_DIR))

from config_loader import apply_reproducibility_settings, load_config, resolve_runtime_profile  # noqa: E402
from dataset import PaddyDoctorManifestDataset, build_dataloader, load_and_verify_frozen_manifest  # noqa: E402
from losses import (  # noqa: E402
    build_weighted_cross_entropy_loss,
    compute_inverse_frequency_weights,
    verify_weights_against_config,
)
from model import build_mobilenet_v3_small, build_optimizer_and_scheduler  # noqa: E402
from preprocessing import PreprocessingPipeline  # noqa: E402
from train import train_one_epoch, validate_one_epoch  # noqa: E402

from best_epoch_memory_manager import BestEpochMemoryManager, find_weight_files  # noqa: E402
from final_test_evaluator import SinglePassTestEvaluator  # noqa: E402
from gradcam_exporter import export_gradcam_artifacts  # noqa: E402
from metrics_exporter import export_all_reports  # noqa: E402


DEFAULT_STAGE3_0_CONFIG = (
    r"C:\Users\guruc\Downloads\CropSense_Rice_Stage3_0_Training_Design\training_configuration.yaml"
)


def execute_in_memory_pipeline(
    cfg: Dict[str, Any],
    train_loader: Any,
    val_loader: Any,
    test_loader: Any,
    test_dataset: Any,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    device: torch.device,
    out_dir: Path,
    max_epochs: Optional[int] = None,
    step_epochs: bool = True,
) -> Dict[str, Any]:
    """Run training+val with RAM-only best-epoch cloning, single-pass test, Grad-CAM, and cleanup."""
    ep_cfg = cfg["training_proposed"]["epochs"]
    total_epochs = int(ep_cfg["max_epochs"] if max_epochs is None else max_epochs)
    patience = int(ep_cfg["early_stopping_patience"])
    min_delta = float(ep_cfg["min_delta"])
    class_names = cfg["dataset"]["class_mapping"]["class_names"]

    memory_manager = BestEpochMemoryManager(patience=patience, min_delta=min_delta)
    test_evaluator = SinglePassTestEvaluator()
    history: List[Dict[str, Any]] = []

    try:
        for epoch in range(1, total_epochs + 1):
            if step_epochs:
                tr_res = train_one_epoch(model, train_loader, criterion, optimizer, device, class_names)
            else:
                tr_res = validate_one_epoch(model, train_loader, criterion, device, class_names)

            va_res = validate_one_epoch(model, val_loader, criterion, device, class_names)
            if step_epochs:
                scheduler.step(float(va_res["macro_f1"]))

            decision = memory_manager.step_and_capture(
                epoch=epoch,
                val_macro_f1=float(va_res["macro_f1"]),
                val_loss=float(va_res["loss"]),
                model=model,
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

        best_epoch = memory_manager.restore_best_state(model)
        test_eval = test_evaluator.evaluate_once(
            model=model,
            test_loader=test_loader,
            device=device,
            class_names=class_names,
            memory_manager=memory_manager,
            criterion=criterion,
        )

        gradcam_summary = export_gradcam_artifacts(
            model=model,
            dataset=test_dataset,
            test_records=test_eval["records"],
            cfg=cfg,
            device=device,
            out_dir=out_dir,
        )
        report_paths = export_all_reports(
            history=history,
            best_epoch=best_epoch,
            best_val_macro_f1=memory_manager.best_val_macro_f1,
            best_val_loss=memory_manager.best_val_loss,
            test_eval_result=test_eval,
            gradcam_summary=gradcam_summary,
            class_names=class_names,
            out_dir=out_dir,
        )

        weight_files = find_weight_files(out_dir)
        if weight_files:
            raise RuntimeError(f"Weight retention gate violated — weight files detected: {weight_files}")

        return {
            "best_epoch": best_epoch,
            "best_val_macro_f1": memory_manager.best_val_macro_f1,
            "snapshot_ram_mb": memory_manager.estimate_snapshot_ram_mb(),
            "test_metrics": test_eval["metrics"],
            "gradcam_summary": gradcam_summary,
            "report_paths": report_paths,
            "weight_files_created": 0,
        }
    finally:
        memory_manager.release()
        gc.collect()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Stage 4.0 Isolated In-Memory Training Runner (zero disk weight persistence)."
    )
    parser.add_argument("--config", default=DEFAULT_STAGE3_0_CONFIG, help="Path to Stage 3.0 YAML config")
    parser.add_argument("--out-dir", required=True, help="Output directory for non-weight reports only")
    parser.add_argument("--prefer-cloud", action="store_true", help="Blocked by Stage 2.2 gate")
    parser.add_argument(
        "--authorize-local-training",
        action="store_true",
        help="Explicit authorization required before executing local Paddy Doctor training.",
    )
    parser.add_argument("--use-pretrained", action="store_true", help="Use IMAGENET1K_V1 initialization")
    parser.add_argument(
        "--approve-pretrained-download",
        action="store_true",
        help="Explicitly authorize downloading IMAGENET1K_V1 when --use-pretrained is passed.",
    )
    args = parser.parse_args(argv)

    if not args.authorize_local_training:
        raise PermissionError(
            "Real Paddy Doctor training is locked. Pass --authorize-local-training only after explicit user approval."
        )
    if args.use_pretrained and not args.approve_pretrained_download:
        raise PermissionError(
            "Pretrained IMAGENET1K_V1 download requires explicit --approve-pretrained-download approval."
        )

    cfg, _ = load_config(args.config)
    apply_reproducibility_settings(cfg)
    profile = resolve_runtime_profile(cfg, prefer_cloud=bool(args.prefer_cloud))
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
    seed = int(cfg["reproducibility"]["seed"])
    bsz = int(profile["batch_size"])
    workers = int(profile["num_workers"])
    pin_mem = bool(profile["pin_memory"])

    train_ds = PaddyDoctorManifestDataset(
        manifest_info["records_by_split"]["train"], raw_root, class_to_idx, PreprocessingPipeline(cfg, is_train=True)
    )
    val_ds = PaddyDoctorManifestDataset(
        manifest_info["records_by_split"]["validation"], raw_root, class_to_idx, PreprocessingPipeline(cfg, is_train=False)
    )
    test_ds = PaddyDoctorManifestDataset(
        manifest_info["records_by_split"]["test"], raw_root, class_to_idx, PreprocessingPipeline(cfg, is_train=False)
    )

    train_loader = build_dataloader(train_ds, bsz, True, seed, workers, pin_mem)
    val_loader = build_dataloader(val_ds, bsz, False, seed, workers, pin_mem)
    test_loader = build_dataloader(test_ds, bsz, False, seed, workers, pin_mem)

    out_dir = Path(args.out_dir)
    try:
        summary = execute_in_memory_pipeline(
            cfg=cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            test_dataset=test_ds,
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            out_dir=out_dir,
            step_epochs=True,
        )
        print(json.dumps(summary, indent=2))
    finally:
        del model, optimizer, scheduler
        gc.collect()
        residual_weights = find_weight_files(out_dir)
        if residual_weights:
            raise RuntimeError(f"Residual weight artifacts found on cleanup: {residual_weights}")


if __name__ == "__main__":
    main()
