"""Rough disease-severity estimate: share of the leaf area that is NOT healthy green (lesions, chlorosis, necrosis).

Method (classical CV, no extra model): resize to 256 px -> GrabCut leaf/background split seeded with a central rectangle ->
inside the leaf, a pixel is 'healthy' if its HSV hue is green with enough saturation and brightness, otherwise 'damaged'.
severity = damaged / leaf pixels. Bands: <10 % mild, 10-30 % moderate, >30 % severe (common visual-scale cut-offs).

LIMITS (read before trusting): no pixel-level ground truth was available, so the number was only checked as a PROXY (do diseased
leaves score higher than healthy leaves? see ml/eval_severity.py and reports/metrics.json). Natural yellowing, soil, shadows,
insects and glare change the result. It is a screening hint for the farmer, not a measured disease-severity score.
"""
from __future__ import annotations

import base64

import cv2
import numpy as np

SIZE = 256
MILD, SEVERE = 10.0, 30.0
# OpenCV HSV: H 0-179. Green ~ 30-90 (yellow-green starts ~30, blue-green ends ~90).
G_LO, G_HI, S_MIN, V_MIN = 30, 90, 40, 40


def leaf_mask(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    mask[int(h * .12):int(h * .88), int(w * .12):int(w * .88)] = cv2.GC_PR_FGD
    mask[int(h * .3):int(h * .7), int(w * .3):int(w * .7)] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    try:
        cv2.grabCut(bgr, mask, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.ones((h, w), bool)
    fg = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    return fg


def estimate(rgb: np.ndarray, with_overlay: bool = False) -> dict:
    h, w = rgb.shape[:2]
    s = SIZE / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    fg = leaf_mask(bgr)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = (H >= G_LO) & (H <= G_HI) & (S >= S_MIN) & (V >= V_MIN)
    leaf = int(fg.sum())
    if leaf < 0.05 * fg.size:
        return {"percent": None, "band": None, "leaf_fraction": leaf / fg.size}
    damaged = int((fg & ~green).sum())
    pct = 100.0 * damaged / leaf
    band = "mild" if pct < MILD else "moderate" if pct < SEVERE else "severe"
    out = {"percent": round(pct, 1), "band": band, "leaf_fraction": round(leaf / fg.size, 3)}
    if with_overlay:   # show exactly what was counted: red = counted as damaged, dimmed = not leaf
        ov = small.copy().astype(np.float32)
        dmg = fg & ~green
        ov[~fg] *= 0.35
        ov[dmg] = 0.45 * ov[dmg] + 0.55 * np.array([255, 40, 40], np.float32)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(ov.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        out["overlay_png_b64"] = base64.b64encode(buf.tobytes()).decode() if ok else None
    return out
