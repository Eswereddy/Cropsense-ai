"""Grad-CAM spatial explainability extractor for MobileNetV3-Small (features[-1])."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAMExtractor:
    """Forward/backward hook Grad-CAM producing normalized [H, W] float32 heatmaps."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.features[-1]
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self._activations = output

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self._gradients = grad_output[0]

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        output_size: Tuple[int, int] = (224, 224),
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """Compute Grad-CAM heatmap for a single [1, 3, H, W] input tensor."""
        if input_tensor.ndim != 4 or input_tensor.shape[0] != 1:
            raise ValueError(f"Expected single-item 4D tensor [1, 3, H, W], got {tuple(input_tensor.shape)}")

        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        probs = F.softmax(logits.detach(), dim=1)[0].cpu().numpy()
        cls_idx = int(torch.argmax(logits, dim=1).item()) if target_class is None else int(target_class)

        score = logits[0, cls_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients")

        acts = self._activations.detach()[0]   # [C, H', W']
        grads = self._gradients.detach()[0]    # [C, H', W']
        weights = grads.mean(dim=(1, 2), keepdim=True)  # [C, 1, 1]
        cam = torch.relu((weights * acts).sum(dim=0))   # [H', W']

        cam_up = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_np = cam_up.cpu().numpy().astype(np.float32)
        cam_min = float(cam_np.min())
        cam_np = cam_np - cam_min
        cam_max = float(cam_np.max())
        if cam_max > 0.0:
            cam_np = cam_np / cam_max

        self.model.zero_grad(set_to_none=True)
        if was_training:
            self.model.train()

        return cam_np, cls_idx, probs

    def close(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __enter__(self) -> "GradCAMExtractor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
