"""Heat-map overlay (no torch): shared by the torch and ONNX Grad-CAM paths."""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image


def overlay_png_b64(img: Image.Image, cam: np.ndarray, alpha: float = 0.45, max_side: int = 512) -> str:
    """Heat-map overlay on the (resized) original photo, returned as base64 PNG (no file written)."""
    img = img.convert("RGB")
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    base = np.asarray(img)
    cam_r = cv2.resize(cam.astype(np.float32), (base.shape[1], base.shape[0]), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam_r, 0, 1)), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    mix = np.uint8((1 - alpha) * base + alpha * heat)
    buf = io.BytesIO()
    Image.fromarray(mix).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()
