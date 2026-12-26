"""'Is this a plant leaf?' gate: a logistic probe on the frozen, pooled vision features (numpy only, no torch).

Trained by ml/train_ood.py on leaf photos (PlantVillage, PlantDoc, cotton, rice) vs ImageNet photos of everything else.
Served from weights/ood.npz = standardiser (mu, sd), weights (w, b) and the reject threshold chosen on held-out data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .. import config

OOD_PATH = config.WEIGHTS_DIR / "ood.npz"


class LeafGate:
    def __init__(self, path: Path = None):
        self.path = Path(path or OOD_PATH)
        self.loaded = False
        self.load()

    def load(self):
        self.loaded = False
        if not self.path.exists():
            return
        z = np.load(self.path)
        self.mu, self.sd, self.w = z["mu"], z["sd"], z["w"]
        self.b, self.threshold = float(z["b"]), float(z["threshold"])
        self.loaded = True

    def p_leaf(self, pooled: np.ndarray) -> Optional[float]:
        if not self.loaded or pooled is None:
            return None
        z = float(np.clip(((np.asarray(pooled, dtype=np.float64) - self.mu) / self.sd) @ self.w + self.b, -500.0, 500.0))
        return float(1.0 / (1.0 + np.exp(-z)))

    def is_leaf(self, pooled: np.ndarray) -> Optional[bool]:
        p = self.p_leaf(pooled)
        return None if p is None else p >= self.threshold
