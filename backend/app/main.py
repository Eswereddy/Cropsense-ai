"""CropSense-XAI API.   uvicorn app.main:app --host 0.0.0.0 --port 8000"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import ValidationError

from . import config
from .knowledge import CROP_PARAMS, CROPS, IRRIGATION_TYPES
from .schemas import FarmInput, PredictRequest
from .services.advice import describe
from .services.pipeline import CropSensePipeline

state: dict = {}

SAMPLE_FARM = dict(crop="tomato", soil_ph=7.2, nitrogen=240, phosphorus=28, potassium=310, rainfall_mm=520,
                   temperature_c=28, humidity_pct=72, irrigation="borewell", area_acres=2, sowing_month=7,
                   prev_yield_1=24.0, prev_yield_2=22.5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["pipe"] = CropSensePipeline()
    yield


app = FastAPI(title="CropSense-XAI", version=config.MODEL_VERSION, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


def pipe() -> CropSensePipeline:
    return state["pipe"]


@app.get("/api/health")
def health():
    return {"ok": True, **pipe().status()}


@app.get("/api/meta")
def meta():
    st = pipe().status()
    return {
        "status": st,
        "crops": [{"key": c, "te": CROP_PARAMS[c]["te"]} for c in CROPS],
        "irrigation": IRRIGATION_TYPES,
        "classes": [describe(k) for k in pipe().vision.class_names],
        "sample_farm": SAMPLE_FARM,
        "disclaimer_en": config.DISCLAIMER_EN, "disclaimer_te": config.DISCLAIMER_TE,
        "max_image_mb": config.MAX_IMAGE_MB,
    }


@app.post("/api/predict")
async def predict(image: Optional[UploadFile] = File(None), farm: Optional[str] = Form(None),
                  lang: str = Form("en"), explain: bool = Form(True)):
    """Multipart: optional leaf `image`, optional `farm` (JSON string). At least one is required."""
    lang = "te" if lang == "te" else "en"
    data = None
    if image is not None and image.filename:
        data = await image.read()
        if len(data) > config.MAX_IMAGE_MB * 1024 * 1024:
            raise HTTPException(413, f"Image larger than {config.MAX_IMAGE_MB} MB")
        if not data:
            data = None
    farm_dict = None
    if farm:
        try:
            farm_dict = FarmInput(**json.loads(farm)).model_dump()
        except json.JSONDecodeError:
            raise HTTPException(422, "farm must be valid JSON")
        except ValidationError as e:
            raise HTTPException(422, json.loads(e.json()))
    if data is None and farm_dict is None:
        raise HTTPException(400, "Provide a leaf image, a farm record, or both.")
    return pipe().run(data, farm_dict, lang=lang, explain=explain)


@app.post("/api/predict/structured")
def predict_structured(req: PredictRequest):
    return pipe().run(None, req.farm.model_dump(), lang=req.lang, explain=req.explain)


@app.get("/api/records")
def records(limit: int = 50):
    return list(pipe().history)[: max(1, min(limit, 100))]


@app.get("/api/model-card")
def model_card():
    """Evaluation results written by the ml/ scripts. Empty until the protocol has been run."""
    if config.METRICS_JSON.exists():
        return json.loads(config.METRICS_JSON.read_text())
    return {}


@app.get("/api/report-figure/reliability")
def reliability_figure():
    p = config.REPORTS_DIR / "fig_reliability.png"
    if not p.exists():
        raise HTTPException(404, "Run ml/eval_vision.py first")
    return FileResponse(p, media_type="image/png")


@app.post("/api/admin/reload")
def reload_models(x_admin_token: Optional[str] = Header(None)):
    token = os.getenv("ADMIN_TOKEN")
    if not token or x_admin_token != token:
        raise HTTPException(403, "ADMIN_TOKEN not set or wrong")
    pipe().reload()
    return pipe().status()
