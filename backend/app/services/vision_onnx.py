"""Torch-free vision inference for small servers (e.g. Render free tier, 512 MB).

ml/export_onnx.py splits the trained network into
  * vision.onnx        convolutional features -> feature map (N, C, h, w)
  * vision_head.npz    the small classifier head (global-average-pool -> Linear [-> Hardswish -> Linear])
  * vision_meta.json   class names, temperature tau, threshold, backbone, ...
Grad-CAM is then computed analytically in numpy (the head is tiny, so the gradient is exact),
giving the same maps as the PyTorch implementation without importing torch.
"""
from __future__ import annotations

import json
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from ..config import DEFAULT_CONFIDENCE_THRESHOLD, IMAGE_SIZE, WEIGHTS_DIR
from .advice import DEFAULT_CLASSES

ONNX_PATH = WEIGHTS_DIR / "vision.onnx"
HEAD_PATH = WEIGHTS_DIR / "vision_head.npz"
META_PATH = WEIGHTS_DIR / "vision_meta.json"

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
_RESIZE = int(IMAGE_SIZE * 256 / 224)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def hardswish(x):
    return x * np.clip(x + 3.0, 0.0, 6.0) / 6.0


def hardswish_grad(x):
    return np.where(x < -3.0, 0.0, np.where(x > 3.0, 1.0, (2.0 * x + 3.0) / 6.0))


def preprocess_np(img: Image.Image) -> np.ndarray:
    """Same as torchvision Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize, returns (1,3,H,W) float32."""
    img = img.convert("RGB")
    w, h = img.size
    if w <= h:
        nw, nh = _RESIZE, int(_RESIZE * h / w)
    else:
        nw, nh = int(_RESIZE * w / h), _RESIZE
    img = img.resize((nw, nh), Image.BILINEAR)
    left, top = int(round((nw - IMAGE_SIZE) / 2.0)), int(round((nh - IMAGE_SIZE) / 2.0))
    img = img.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return ((arr - _MEAN) / _STD)[None]


class OnnxVisionService:
    def __init__(self, device: str = "cpu"):
        self.sess = None
        self.layers: list = []
        self.backbone: Optional[str] = None
        self.class_names: list[str] = DEFAULT_CLASSES
        self.tau = 1.0
        self.threshold = DEFAULT_CONFIDENCE_THRESHOLD
        self.smoke = False
        self.meta: dict = {}
        self.load()

    def load(self):
        try:
            import onnxruntime as ort
            meta = json.loads(META_PATH.read_text())
            head = np.load(HEAD_PATH)
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.enable_mem_pattern = False
            self.sess = ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])
        except Exception:
            self.sess = None
            return
        self.backbone = meta["backbone"]
        self.class_names = list(meta["class_names"])
        self.tau = float(meta.get("temperature", 1.0))
        self.threshold = float(meta.get("threshold", DEFAULT_CONFIDENCE_THRESHOLD))
        self.smoke = bool(meta.get("smoke", False))
        self.meta = {k: meta.get(k) for k in ("val_acc", "ece_before", "ece_after", "trained_at", "epochs")}
        self.layers = [("linear", head["W0"], head["b0"])]
        if "W1" in head.files:  # MobileNetV3 head: Linear -> Hardswish -> Linear
            self.layers = [("linear", head["W0"], head["b0"]), ("hardswish",), ("linear", head["W1"], head["b1"])]
        self.input_name = self.sess.get_inputs()[0].name

    @property
    def loaded(self) -> bool:
        return self.sess is not None

    @property
    def info(self) -> dict:
        if not self.loaded:
            return {"loaded": False}
        return {"loaded": True, "runtime": "onnx", "backbone": self.backbone, "classes": len(self.class_names),
                "temperature": round(self.tau, 3), "threshold": round(self.threshold, 3),
                "smoke_test_checkpoint": self.smoke, **{k: v for k, v in self.meta.items() if v is not None}}

    def preprocess(self, img: Image.Image) -> np.ndarray:
        return preprocess_np(img)

    def _features(self, x: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.input_name: x.astype(np.float32)})[0]

    def _head_forward(self, pooled: np.ndarray):
        """pooled (C,) -> (logits, list of pre-activation inputs for the backward pass)."""
        a, trace = pooled, []
        for layer in self.layers:
            if layer[0] == "linear":
                trace.append(a)
                a = layer[1] @ a + layer[2]
            else:
                trace.append(a)
                a = hardswish(a)
        return a, trace

    def logits(self, x: np.ndarray) -> np.ndarray:
        feat = self._features(x)[0]
        self.last_pooled = feat.mean(axis=(1, 2))        # kept for the not-a-leaf gate (pipeline holds its lock)
        return self._head_forward(self.last_pooled)[0]

    def calibrated_probs(self, logits: np.ndarray) -> np.ndarray:
        return softmax(np.asarray(logits, dtype=np.float64) / self.tau)

    def gradcam(self, x: np.ndarray, class_idx: Optional[int] = None) -> np.ndarray:
        """Exact Grad-CAM (Selvaraju et al. 2017) for the pooled head: channel weights = d logit_c / d pooled."""
        feat = self._features(x)[0]                      # (C, h, w)
        logits, trace = self._head_forward(feat.mean(axis=(1, 2)))
        c = int(np.argmax(logits)) if class_idx is None else int(class_idx)
        g = self._backward(trace, c)
        cam = np.maximum((g[:, None, None] * feat).sum(axis=0), 0.0).astype(np.float32)
        cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    def _backward(self, trace: list, c: int) -> np.ndarray:
        g = None
        for layer, inp in zip(reversed(self.layers), reversed(trace)):
            if layer[0] == "linear":
                W = layer[1]
                g = W[c] if g is None else g @ W        # first (last layer): row c; otherwise chain rule
            else:
                g = g * hardswish_grad(inp)
        return g
