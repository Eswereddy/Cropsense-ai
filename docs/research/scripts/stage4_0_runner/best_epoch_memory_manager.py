"""In-memory best-epoch model state preservation with zero disk weight persistence."""
from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

STAGE3_1_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage3_1_Pipeline_Implementation")
if str(STAGE3_1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE3_1_DIR))

from metrics import CheckpointDecision, CheckpointSelectionTracker  # noqa: E402


WEIGHT_EXTENSIONS = {".pth", ".pt", ".onnx", ".safetensors", ".ckpt", ".bin"}


class BestEpochMemoryManager:
    """Retain ONLY the single best validation macro-F1 model state dictionary in CPU RAM."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.tracker = CheckpointSelectionTracker(patience=patience, min_delta=min_delta)
        self.best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        self.best_epoch: Optional[int] = None
        self.best_val_macro_f1: float = float("-inf")
        self.best_val_loss: float = float("inf")
        self.has_restored: bool = False

    def step_and_capture(
        self,
        epoch: int,
        val_macro_f1: float,
        val_loss: float,
        model: nn.Module,
    ) -> CheckpointDecision:
        """Evaluate epoch metric and independently clone state_dict into CPU RAM if improved."""
        decision = self.tracker.step(epoch=epoch, val_macro_f1=val_macro_f1, val_loss=val_loss)
        if decision.is_best:
            # Release previous snapshot before allocating the new best clone
            self.best_state_dict = None
            gc.collect()
            self.best_state_dict = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            self.best_epoch = decision.best_epoch
            self.best_val_macro_f1 = decision.best_macro_f1
            self.best_val_loss = decision.best_val_loss
            self.has_restored = False
        return decision

    def restore_best_state(self, model: nn.Module) -> int:
        """Load the cloned best-epoch weights back into the live model without writing to disk."""
        if self.best_state_dict is None or self.best_epoch is None:
            raise RuntimeError("No best-epoch state has been captured in RAM.")
        # Pass clones so live updates remain decoupled from stored snapshot until release()
        snapshot_copy = {k: v.clone() for k, v in self.best_state_dict.items()}
        model.load_state_dict(snapshot_copy, strict=True)
        self.has_restored = True
        return int(self.best_epoch)

    def estimate_snapshot_ram_mb(self) -> float:
        """Compute approximate RAM footprint (MB) of the retained best state_dict."""
        if self.best_state_dict is None:
            return 0.0
        total_bytes = sum(t.numel() * t.element_size() for t in self.best_state_dict.values())
        return round(total_bytes / (1024.0 * 1024.0), 4)

    def release(self) -> None:
        """Free retained weights from RAM; weights are never persisted to disk."""
        self.best_state_dict = None
        gc.collect()


def find_weight_files(root_dir: str | Path) -> list[str]:
    """Scan a directory tree for any forbidden persistent model-weight artifacts."""
    root = Path(root_dir)
    if not root.exists():
        return []
    return [
        str(p)
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in WEIGHT_EXTENSIONS
    ]
