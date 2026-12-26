"""Tomato specialist: 15-class leaf model + cause/effect knowledge + weather-based early warning.

Separate from the main 47-class pipeline, which is left as it was.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from .. import config
from .ood import LeafGate
from .vision_onnx import OnnxVisionService

MODEL_DIR = config.WEIGHTS_DIR / "tomato"
DATA = Path(__file__).resolve().parent.parent / "data" / "tomato.json"


class TomatoVision(OnnxVisionService):
    """Same runtime and Grad-CAM as the main model, loading weights/tomato/."""

    def load(self):
        try:
            import onnxruntime as ort
            meta = json.loads((MODEL_DIR / "vision_meta.json").read_text())
            head = np.load(MODEL_DIR / "vision_head.npz")
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            so.enable_mem_pattern = False
            self.sess = ort.InferenceSession(str(MODEL_DIR / "vision.onnx"), so, providers=["CPUExecutionProvider"])
        except Exception:
            self.sess = None
            return
        self.backbone = meta["backbone"]
        self.class_names = list(meta["class_names"])
        self.tau = float(meta.get("temperature", 1.0))
        self.threshold = float(meta.get("threshold", 0.7))
        self.layers = [("linear", head["W0"], head["b0"])]
        self.input_name = self.sess.get_inputs()[0].name


_data = json.loads(DATA.read_text(encoding="utf-8"))
NOTE = _data["note"]
CLASSES = {c["key"]: c for c in _data["classes"]}
_vision: Optional[TomatoVision] = None
lock = threading.Lock()


def vision() -> TomatoVision:
    """Loaded on first use so servers that never call the tomato endpoints pay no memory for it."""
    global _vision
    if _vision is None or not _vision.loaded:
        _vision = TomatoVision()
    return _vision


_gate: Optional[LeafGate] = None


def gate() -> LeafGate:
    """Not-a-leaf probe trained on the tomato model's own features (ml.train_ood)."""
    global _gate
    if _gate is None:
        _gate = LeafGate(MODEL_DIR / "ood.npz")
    return _gate


def info(key: str, lang: str) -> dict:
    c = CLASSES[key]
    return {"key": key, "name": c["name"][lang], "type": c["type"], "organism": c["organism"], "sources": c["sources"],
            **{f: c[f][lang] for f in ("causes", "effects", "spread", "prevention")}}


def _day_level(rule: dict, day: dict) -> str:
    """'high' = every condition of the rule is met, 'watch' = all but one and the temperature fits (never for single-condition rules)."""
    checks = []
    if rule["temp_c"]:
        lo, hi = rule["temp_c"]
        checks.append(lo <= day["temp_c"] <= hi)
    if rule["min_humidity"] is not None:
        checks.append(day["humidity_pct"] >= rule["min_humidity"])
    if rule["needs_rain"]:
        checks.append(day.get("rain_mm", 0.0) >= 1.0)
    if all(checks):
        return "high"
    if rule["temp_c"] and not checks[0]:      # wrong temperature: humidity or rain alone is not a warning
        return "low"
    return "watch" if len(checks) > 1 and sum(checks) == len(checks) - 1 else "low"


def early_warning(days: list[dict], lang: str = "en") -> dict:
    """Screen a weather forecast for conditions that favour each problem, before symptoms appear."""
    risks, no_forecast = [], []
    for key, c in CLASSES.items():
        rule = c["weather_rule"]
        if not rule:
            if c["type"] != "healthy":
                no_forecast.append(c["name"][lang])
            continue
        levels = [_day_level(rule, d) for d in days]
        high = [d.get("date") for d, lv in zip(days, levels) if lv == "high"]
        watch = sum(lv == "watch" for lv in levels)
        # proxy rules (qualitative sources) never raise more than "watch"
        level = "high" if len(high) >= 2 else "watch" if high or watch >= 2 else "low"
        if level == "high" and rule["basis"] == "proxy":
            level = "watch"
        risks.append({**info(key, lang), "level": level, "favourable_days": high, "basis": rule["basis"]})
    order = {"high": 0, "watch": 1, "low": 2}
    risks.sort(key=lambda r: (order[r["level"]], -len(r["favourable_days"])))
    return {"risks": risks, "not_weather_predictable": no_forecast, "note": NOTE}
