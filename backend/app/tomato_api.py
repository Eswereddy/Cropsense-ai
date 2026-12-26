"""/api/tomato/*: added alongside the existing routes."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from . import config
from .services import quality, tomato
from .services.overlay import overlay_png_b64


class Day(BaseModel):
    date: Optional[str] = None
    temp_c: float = Field(ge=-10, le=55)
    humidity_pct: float = Field(ge=0, le=100)
    rain_mm: float = Field(default=0, ge=0, le=1000)


class Forecast(BaseModel):
    days: list[Day] = Field(min_length=1, max_length=16)
    lang: str = "en"


def build_router(pipe: Callable, limit: Callable) -> APIRouter:
    router = APIRouter(prefix="/api/tomato", tags=["tomato"])

    @router.get("/classes")
    def classes(lang: str = "en"):
        lang = "te" if lang == "te" else "en"
        return {"classes": [tomato.info(k, lang) for k in tomato.CLASSES], "note": tomato.NOTE}

    @router.post("/early-warning")
    def warning(request: Request, body: Forecast):
        limit(request, "predict", config.PREDICT_RATE_PER_MIN)
        return tomato.early_warning([d.model_dump() for d in body.days], "te" if body.lang == "te" else "en")

    @router.post("/predict")
    async def predict(request: Request, image: UploadFile = File(...), lang: str = Form("en")):
        limit(request, "predict", config.PREDICT_RATE_PER_MIN)
        lang = "te" if lang == "te" else "en"
        data = await image.read()
        if len(data) > config.MAX_IMAGE_MB * 1024 * 1024:
            raise HTTPException(413, f"Image larger than {config.MAX_IMAGE_MB} MB")
        img = pipe()._decode(data)
        if img is None:
            raise HTTPException(422, "The image could not be read")
        model = tomato.vision()
        if not model.loaded:
            raise HTTPException(503, "Tomato model is not available")
        qual = quality.check(np.asarray(img))
        issues = [quality.message(c, lang) for c in qual["issues"]]
        out = {"status": "ok", "quality_issues": issues, "top_k": [], "disease": None, "gradcam_png_b64": None}
        if qual["blocking"]:
            return {**out, "status": "poor_photo"}
        with tomato.lock:
            x = model.preprocess(img)
            logits = model.logits(x)
            p_leaf = tomato.gate().p_leaf(model.last_pooled)      # None when no gate file is present
            if p_leaf is not None and p_leaf < tomato.gate().threshold:
                return {**out, "status": "not_leaf"}
            probs = model.calibrated_probs(logits)
            top = int(np.argmax(probs))
            cam = model.gradcam(x, top)
        out["top_k"] = [{"key": model.class_names[i], "name": tomato.CLASSES[model.class_names[i]]["name"][lang],
                         "probability": float(probs[i])} for i in np.argsort(-probs)[:3]]
        out["confidence"], out["threshold"] = float(probs[top]), model.threshold
        if probs[top] < model.threshold:
            return {**out, "status": "low_confidence"}
        out["disease"] = tomato.info(model.class_names[top], lang)
        out["gradcam_png_b64"] = overlay_png_b64(img, cam)
        return out

    return router
