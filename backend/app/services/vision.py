"""Vision branch (paper Sec. III-C): transfer learning + temperature scaling (Eq. 2).

Backbones: EfficientNet-B0 / MobileNetV3 / ResNet-50 (torchvision). The checkpoint written by
ml/train_vision.py stores weights, class names, calibrated temperature tau and the validation-chosen
confidence threshold, so inference needs nothing else.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from ..config import DEFAULT_CONFIDENCE_THRESHOLD, IMAGE_SIZE
from .advice import DEFAULT_CLASSES

BACKBONES = ["efficientnet_b0", "efficientnet_b0_timm", "mobilenet_v3_large", "mobilenet_v3_small", "resnet50"]
# "efficientnet_b0_timm": same architecture family, ImageNet weights from timm (needed where torchvision's
# download host is unreachable; also what ml/train_vision.py uses with --init-weights).
_MEAN, _STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_model(backbone: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    if backbone == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif backbone == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif backbone == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    elif backbone == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif backbone == "efficientnet_b0_timm":
        import timm  # training / export machines only; serving uses ONNX
        m = timm.create_model("efficientnet_b0", pretrained=pretrained, num_classes=num_classes, drop_rate=0.2)
    else:
        raise ValueError(f"unknown backbone {backbone}")
    return m


def load_init_weights(model: nn.Module, path: str) -> list[str]:
    """Load ImageNet weights from a local .pth, skipping the classifier (class count differs). Returns skipped keys."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in sd:  # one of our own checkpoints (backbone already adapted to leaves)
        sd = sd["state_dict"]
    sd = {k: v for k, v in sd.items() if not (k.startswith("classifier.") or k.startswith("fc."))}
    res = model.load_state_dict(sd, strict=False)
    bad = [k for k in res.missing_keys if not (k.startswith("classifier.") or k.startswith("fc."))]
    assert not bad and not res.unexpected_keys, f"init weights do not match model: {bad[:3]} {res.unexpected_keys[:3]}"
    return list(res.missing_keys)


def head_parameters(model: nn.Module, backbone: str):
    return (model.fc if backbone == "resnet50" else model.classifier).parameters()


def set_backbone_frozen(model: nn.Module, backbone: str, frozen: bool):
    """Paper: backbone frozen first, fine-tuned afterwards."""
    head_ids = {id(p) for p in head_parameters(model, backbone)}
    for p in model.parameters():
        p.requires_grad = (not frozen) or id(p) in head_ids


def gradcam_layer(model: nn.Module, backbone: str) -> nn.Module:
    if backbone == "resnet50":
        return model.layer4[-1]
    if backbone == "efficientnet_b0_timm":
        return model.bn2  # BatchNormAct2d after conv_head: the last feature map before pooling
    return model.features[-1]


def eval_transform():
    return transforms.Compose([
        transforms.Resize(int(IMAGE_SIZE * 256 / 224)), transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])


def train_transform(strong: bool = False):
    """Augmentation only for the training split (rotation, cropping, resizing, brightness).
    strong=True adds the clutter/lighting/blur variation of real field photos."""
    if strong:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.4, 1.0)), transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(0.2), transforms.RandomRotation(30),
            transforms.RandomPerspective(0.2, p=0.3),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.04),
            transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 2.0))], p=0.2),
            transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(25), transforms.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.1),
        transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 300) -> float:
    """Temperature scaling (Guo et al. 2017): tau minimising validation NLL."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter)
    nll = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().clamp(0.05, 20.0).item())


class VisionService:
    def __init__(self, ckpt_path, device: str = "cpu"):
        self.ckpt_path = ckpt_path
        self.device = torch.device(device)
        self.model: Optional[nn.Module] = None
        self.backbone = None
        self.class_names: list[str] = DEFAULT_CLASSES
        self.tau = 1.0
        self.threshold = DEFAULT_CONFIDENCE_THRESHOLD
        self.smoke = False
        self.meta: dict = {}
        self.last_pooled: Optional[np.ndarray] = None
        self.tf = eval_transform()
        self.load()

    def load(self):
        try:
            ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
        except Exception:
            self.model = None
            return
        self.backbone = ck["backbone"]
        self.class_names = list(ck["class_names"])
        self.tau = float(ck.get("temperature", 1.0))
        self.threshold = float(ck.get("threshold", DEFAULT_CONFIDENCE_THRESHOLD))
        self.smoke = bool(ck.get("smoke", False))
        self.meta = {k: ck.get(k) for k in ("val_acc", "ece_before", "ece_after", "trained_at", "epochs")}
        self.model = build_model(self.backbone, len(self.class_names), pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    @property
    def info(self) -> dict:
        if not self.loaded:
            return {"loaded": False}
        return {"loaded": True, "backbone": self.backbone, "classes": len(self.class_names),
                "temperature": round(self.tau, 3), "threshold": round(self.threshold, 3),
                "smoke_test_checkpoint": self.smoke, **{k: v for k, v in self.meta.items() if v is not None}}

    def preprocess(self, img: Image.Image) -> torch.Tensor:
        return self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def logits(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        h = gradcam_layer(self.model, self.backbone).register_forward_hook(lambda _m, _i, out: feats.append(out.detach()))
        try:
            out = self.model(x)[0].cpu()
        finally:
            h.remove()
        if feats:
            self.last_pooled = feats[0][0].mean(dim=(1, 2)).cpu().numpy()
        return out

    def gradcam(self, x: torch.Tensor, class_idx: int):
        from .explain import GradCAM
        gc = GradCAM(self.model, gradcam_layer(self.model, self.backbone))
        try:
            cam, _ = gc(x, class_idx)
        finally:
            gc.close()
        return cam

    def calibrated_probs(self, logits: torch.Tensor) -> np.ndarray:
        """p_M = softmax(l / tau)   (Eq. 2)."""
        return torch.softmax(logits / self.tau, dim=-1).numpy()
