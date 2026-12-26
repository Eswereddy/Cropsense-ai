"""Deterministic RGB letterboxing and training-only conservative augmentations."""
from __future__ import annotations

import random
from typing import Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch


def letterbox_rgb_224(
    img: Image.Image,
    target_size: int = 224,
    pad_rgb: Tuple[int, int, int] = (124, 116, 104),
) -> Image.Image:
    """Apply EXIF orientation transpose, RGB conversion, and aspect-preserving bilinear padding."""
    transposed = ImageOps.exif_transpose(img).convert("RGB")
    w, h = transposed.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {(w, h)}")
    scale = target_size / float(max(w, h))
    new_w = max(1, min(target_size, int(round(w * scale))))
    new_h = max(1, min(target_size, int(round(h * scale))))
    resized = transposed.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), pad_rgb)
    canvas.paste(resized, ((target_size - new_w) // 2, (target_size - new_h) // 2))
    return canvas


class ConservativeRiceAugment:
    """Conservative on-the-fly training augmentation preserving lesion color and upright cues."""

    def __init__(self, aug_cfg: dict, pad_rgb: Tuple[int, int, int] = (124, 116, 104)):
        self.hflip_p = float(aug_cfg["horizontal_flip_p"])
        self.rot_deg = float(aug_cfg["rotation_degrees"])
        self.rot_p = float(aug_cfg["rotation_p"])
        self.zoom_range = (float(aug_cfg["zoom_keep_range"][0]), float(aug_cfg["zoom_keep_range"][1]))
        self.zoom_p = float(aug_cfg["zoom_p"])
        self.bright_range = (float(aug_cfg["brightness_range"][0]), float(aug_cfg["brightness_range"][1]))
        self.bright_p = float(aug_cfg["brightness_p"])
        self.contrast_range = (float(aug_cfg["contrast_range"][0]), float(aug_cfg["contrast_range"][1]))
        self.contrast_p = float(aug_cfg["contrast_p"])
        self.pad_rgb = pad_rgb

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.hflip_p:
            img = ImageOps.mirror(img)
        if random.random() < self.rot_p:
            angle = random.uniform(-self.rot_deg, self.rot_deg)
            img = img.rotate(
                angle,
                resample=Image.Resampling.BILINEAR,
                expand=False,
                fillcolor=self.pad_rgb,
            )
        if random.random() < self.zoom_p:
            w, h = img.size
            frac = random.uniform(self.zoom_range[0], self.zoom_range[1])
            cw = max(16, int(round(w * frac)))
            ch = max(16, int(round(h * frac)))
            x0 = random.randint(0, max(0, w - cw))
            y0 = random.randint(0, max(0, h - ch))
            img = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.BILINEAR)
        if random.random() < self.bright_p:
            factor = random.uniform(self.bright_range[0], self.bright_range[1])
            img = ImageEnhance.Brightness(img).enhance(factor)
        if random.random() < self.contrast_p:
            factor = random.uniform(self.contrast_range[0], self.contrast_range[1])
            img = ImageEnhance.Contrast(img).enhance(factor)
        return img


class PreprocessingPipeline:
    """Convert PIL image into normalized float32 [3, 224, 224] tensor for MobileNetV3-Small."""

    def __init__(self, cfg: dict, is_train: bool):
        pp = cfg["preprocessing"]
        img_sz = pp["image_size"]
        if isinstance(img_sz, (list, tuple)):
            if int(img_sz[0]) != int(img_sz[1]):
                raise ValueError(f"Expected square image_size, got {img_sz}")
            self.target_size = int(img_sz[0])
        else:
            self.target_size = int(img_sz)

        pad = pp["pad_fill_rgb_uint8"]
        self.pad_rgb = (int(pad[0]), int(pad[1]), int(pad[2]))
        norm = pp["normalization"]
        self.mean = np.asarray(norm["mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(norm["std"], dtype=np.float32).reshape(3, 1, 1)
        self.is_train = bool(is_train)
        self.augmentor = ConservativeRiceAugment(cfg["augmentation"], pad_rgb=self.pad_rgb) if self.is_train else None

    def __call__(self, img: Image.Image) -> torch.Tensor:
        processed = letterbox_rgb_224(img, target_size=self.target_size, pad_rgb=self.pad_rgb)
        if self.augmentor is not None:
            processed = self.augmentor(processed)
        arr = np.asarray(processed, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        norm = (chw - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(norm, dtype=np.float32))
