"""Grad-CAM (Selvaraju et al. 2017) for the vision branch. SHAP lives in yield_model.py."""
from __future__ import annotations

import numpy as np
import torch

from .overlay import overlay_png_b64  # noqa: F401  (re-export)


class GradCAM:
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model, self.layer = model, layer
        self.acts = None
        self.grads = None
        self._h = layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.acts = output
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, "grads", g))

    def close(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        """Returns (cam in [0,1] at the feature-map size upsampled to input size, class_idx)."""
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            out = self.model(x)
            idx = int(out.argmax(1).item()) if class_idx is None else int(class_idx)
            out[0, idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, idx
