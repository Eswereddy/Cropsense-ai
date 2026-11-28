"""Photo-quality gate: cheap, torch-free checks run BEFORE the model so a bad photo gets a useful message, not a wrong diagnosis.

Checks (all on a 256-px-max grey copy, so thresholds do not depend on camera resolution):
  too_small  shorter side < 120 px original
  dark       mean luminance < 45
  bright     mean luminance > 220 (washed out / flash glare)
  low_contrast  luminance std < 18
  blur       variance of the Laplacian < 60
Thresholds are set in ml/calibrate_quality.py by comparing clean PlantVillage/PlantDoc photos with synthetically degraded copies;
results are stored in reports/metrics.json. Issues are reported as codes with EN/TE messages; `blocking` = the photo is unusable.
"""
from __future__ import annotations

import cv2
import numpy as np

T = {"min_side": 120, "dark": 45.0, "bright": 220.0, "contrast": 18.0, "blur": 60.0}

MESSAGES = {
    "too_small": ("Photo is too small. Move closer or use a higher-resolution photo.",
                  "ఫోటో చాలా చిన్నది. దగ్గరగా తీయండి లేదా పెద్ద ఫోటో వాడండి."),
    "dark": ("Photo is too dark. Take it in daylight, without shadow on the leaf.",
             "ఫోటో చాలా చీకటిగా ఉంది. పగటి వెలుతురులో, ఆకుపై నీడ లేకుండా తీయండి."),
    "bright": ("Photo is washed out by glare. Avoid flash and direct sun on the leaf.",
               "ఫోటో అతి వెలుతురుతో ఉంది. ఫ్లాష్ లేదా నేరుగా ఎండ పడకుండా తీయండి."),
    "low_contrast": ("Photo has very little contrast (hazy or covered lens). Wipe the lens and retake.",
                     "ఫోటోలో కాంట్రాస్ట్ చాలా తక్కువ. లెన్స్ తుడిచి మళ్లీ తీయండి."),
    "blur": ("Photo is blurry. Hold the phone steady, tap the leaf to focus and retake.",
             "ఫోటో మసకగా ఉంది. ఫోన్ స్థిరంగా పట్టి, ఆకుపై ఫోకస్ చేసి మళ్లీ తీయండి."),
}
BLOCKING = {"too_small", "dark", "bright"}


def measure(rgb: np.ndarray) -> dict:
    h, w = rgb.shape[:2]
    s = 256.0 / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    return {"min_side": int(min(h, w)), "luma": float(g.mean()), "contrast": float(g.std()),
            "blur": float(cv2.Laplacian(g, cv2.CV_64F).var())}


def check(rgb: np.ndarray) -> dict:
    m = measure(rgb)
    issues = []
    if m["min_side"] < T["min_side"]:
        issues.append("too_small")
    if m["luma"] < T["dark"]:
        issues.append("dark")
    if m["luma"] > T["bright"]:
        issues.append("bright")
    if m["contrast"] < T["contrast"] and "dark" not in issues and "bright" not in issues:
        issues.append("low_contrast")
    if m["blur"] < T["blur"] and "too_small" not in issues:
        issues.append("blur")
    return {"ok": not issues, "issues": issues, "blocking": any(i in BLOCKING for i in issues), "metrics": m}


def message(code: str, lang: str) -> str:
    en, te = MESSAGES[code]
    return te if lang == "te" else en
