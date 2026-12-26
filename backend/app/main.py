"""CropSense-XAI API.   uvicorn app.main:app --host 0.0.0.0 --port 8000"""
from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import BackgroundTasks, Body, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from PIL import Image
from pydantic import ValidationError

from . import config
from .knowledge import CROP_PARAMS, CROPS, DISTRICTS, IRRIGATION_TYPES, MSP_2026_27, MSP_NOTE
from .schemas import FarmInput, PredictRequest
from .services.advice import describe
from .services.accounts import AccountStore, AuthError
from .services.feedback import SPECIAL_LABELS, FeedbackStore
from .services.pipeline import CropSensePipeline
from .services.whatsapp import WhatsAppBot, extract_messages, verify_signature

state: dict = {}
log = logging.getLogger("cropsense.api")


class RateLimiter:
    """In-memory per-IP sliding-window rate limiter."""

    def __init__(self):
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int, window: float = 60.0, now: Optional[float] = None) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._hits[key]
            while q and q[0] <= now - window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            if len(self._hits) > 10000:
                stale = [k for k, v in self._hits.items() if not v or v[-1] <= now - window]
                for k in stale:
                    del self._hits[k]
            return True


def _client_ip(request: Request) -> str:
    if config.TRUST_PROXY:
        xff = request.headers.get("x-forwarded-for", "")
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        if parts:
            cand = parts[-min(len(parts), config.TRUST_PROXY_HOPS)]
            try:
                return str(ipaddress.ip_address(cand))
            except ValueError:
                pass
    return request.client.host if request.client else "unknown"


def _limit(request: Request, bucket: str, limit: int):
    rl: Optional[RateLimiter] = state.get("rl")
    if rl is not None and not rl.allow(f"{bucket}:{_client_ip(request)}", limit):
        raise HTTPException(429, "Too many requests. Please try again in a minute.")

SAMPLE_FARM = dict(crop="tomato", soil_ph=7.2, nitrogen=240, phosphorus=28, potassium=310, rainfall_mm=520,
                   temperature_c=28, humidity_pct=72, irrigation="borewell", area_acres=2, sowing_month=7,
                   prev_yield_1=24.0, prev_yield_2=22.5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "*" in config.CORS_ORIGINS:
        log.warning("CORS_ORIGINS allows '*'; restrict it to your frontend origin in production.")
    state["pipe"] = CropSensePipeline()
    state["fb"] = FeedbackStore()
    state["acc"] = AccountStore()
    state["wa"] = WhatsAppBot(pipe)
    state["rl"] = RateLimiter()
    yield


app = FastAPI(title="CropSense-XAI", version=config.MODEL_VERSION, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


def pipe() -> CropSensePipeline:
    return state["pipe"]


@app.get("/api/health")
def health():
    acc = state.get("acc")
    fb = state.get("fb")
    return {
        "ok": True,
        **pipe().status(),
        "storage": {
            "accounts": acc.status() if acc else {"ok": False},
            "feedback": fb.status() if fb else {"ok": False},
        },
    }


@app.get("/api/meta")
def meta():
    st = pipe().status()
    return {
        "status": st,
        "crops": [{"key": c, "te": CROP_PARAMS[c]["te"]} for c in CROPS],
        "irrigation": IRRIGATION_TYPES,
        "districts": list(DISTRICTS),
        "msp": {"prices_rs_per_quintal": MSP_2026_27, "note": MSP_NOTE},
        "classes": [describe(k) for k in pipe().vision.class_names],
        "sample_farm": SAMPLE_FARM,
        "disclaimer_en": config.DISCLAIMER_EN, "disclaimer_te": config.DISCLAIMER_TE,
        "max_image_mb": config.MAX_IMAGE_MB,
    }


@app.post("/api/predict")
async def predict(request: Request, image: Optional[UploadFile] = File(None), farm: Optional[str] = Form(None),
                  lang: str = Form("en"), explain: bool = Form(True), save_history: bool = Form(False),
                  authorization: Optional[str] = Header(None)):
    """Multipart: optional leaf `image`, optional `farm` (JSON string). At least one is required."""
    _limit(request, "predict", config.PREDICT_RATE_PER_MIN)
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
    rec = pipe().run(data, farm_dict, lang=lang, explain=explain)
    if save_history:                                     # only for a signed-in user who asked for it; never stores the photo
        uid = _uid(authorization, required=False)
        if uid:
            try:
                rec["scan_id"] = state["acc"].add_scan(uid, rec)
            except Exception:
                rec["scan_id"] = None
    return rec


@app.post("/api/predict/structured")
def predict_structured(request: Request, req: PredictRequest):
    _limit(request, "predict", config.PREDICT_RATE_PER_MIN)
    return pipe().run(None, req.farm.model_dump(), lang=req.lang, explain=req.explain)


@app.get("/api/records")
def records(limit: int = 50, x_admin_token: Optional[str] = Header(None)):
    _admin(x_admin_token)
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
    _admin(x_admin_token)
    pipe().reload()
    return pipe().status()


# ---------------------------------------------------------------- feedback loop (consent-based field data)
def _admin(token: Optional[str]):
    expected = os.getenv("ADMIN_TOKEN")
    if not expected or not token or not hmac.compare_digest(token, expected):
        raise HTTPException(403, "ADMIN_TOKEN not set or wrong")


@app.post("/api/feedback")
async def feedback(request: Request, record_id: str = Form(...), verdict: str = Form(...), true_label: Optional[str] = Form(None),
                   predicted: Optional[str] = Form(None), confidence: Optional[float] = Form(None),
                   withheld: Optional[bool] = Form(None), lang: str = Form("en"), consent: bool = Form(False),
                   image: Optional[UploadFile] = File(None)):
    """'Was this correct?'. The photo is kept ONLY when consent=true. No names, phone numbers, locations or free text."""
    _limit(request, "feedback", config.FEEDBACK_RATE_PER_MIN)
    fb: FeedbackStore = state["fb"]
    if not fb.ok:
        raise HTTPException(503, "Feedback storage is unavailable right now")
    if true_label and true_label not in SPECIAL_LABELS and true_label not in pipe().vision.class_names:
        raise HTTPException(422, "true_label must be one of the model classes, 'other' or 'not_leaf'")
    data = None
    if consent and image is not None and image.filename:
        data = await image.read()
        if len(data) > config.MAX_IMAGE_MB * 1024 * 1024:
            raise HTTPException(413, f"Image larger than {config.MAX_IMAGE_MB} MB")
    try:
        return fb.add(record_id=record_id, verdict=verdict, true_label=true_label, predicted=predicted,
                      confidence=confidence, withheld=withheld, model_version=config.MODEL_VERSION,
                      lang="te" if lang == "te" else "en", consent=consent, photo=data)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(422, "Photo could not be read")


@app.get("/api/feedback/stats")
def feedback_stats():
    fb: FeedbackStore = state["fb"]
    return fb.stats() if fb.ok else {"backend": fb.backend, "total": 0, "error": "unavailable"}


@app.get("/api/admin/feedback")
def feedback_export(x_admin_token: Optional[str] = Header(None), limit: int = 5000):
    _admin(x_admin_token)
    return state["fb"].export(limit=max(1, min(limit, 5000)))


@app.get("/api/admin/feedback/{fid}/photo")
def feedback_photo(fid: int, x_admin_token: Optional[str] = Header(None)):
    _admin(x_admin_token)
    data = state["fb"].photo(fid)
    if data is None:
        raise HTTPException(404, "No photo for this entry")
    return Response(data, media_type="image/jpeg")


# ---------------------------------------------------------------- accounts, history, outbreak map
def _acc() -> AccountStore:
    a = state["acc"]
    if not a.ok:
        raise HTTPException(503, "Accounts are unavailable right now")
    return a


def _uid(authorization: Optional[str], required: bool = True) -> Optional[int]:
    tok = (authorization or "").removeprefix("Bearer ").strip()
    uid = state["acc"].verify_token(tok) if state["acc"].ok else None
    if uid is None and required:
        raise HTTPException(401, "Sign in required")
    return uid


@app.post("/api/auth/register")
def register(request: Request, body: dict = Body(...)):
    _limit(request, "auth", config.AUTH_RATE_PER_MIN)
    try:
        return _acc().register(str(body.get("username", "")), str(body.get("password", "")), body.get("district") or None)
    except AuthError as e:
        raise HTTPException(422, str(e))


@app.post("/api/auth/login")
def login(request: Request, body: dict = Body(...)):
    _limit(request, "auth", config.AUTH_RATE_PER_MIN)
    try:
        return _acc().login(str(body.get("username", "")), str(body.get("password", "")))
    except AuthError as e:
        raise HTTPException(401, str(e))


@app.get("/api/me")
def me(authorization: Optional[str] = Header(None)):
    uid = _uid(authorization)
    u = _acc().me(uid)
    if not u:
        raise HTTPException(401, "Sign in required")
    return u


@app.put("/api/me/district")
def set_district(body: dict = Body(...), authorization: Optional[str] = Header(None)):
    uid = _uid(authorization)
    district = str(body.get("district", ""))
    try:
        _acc().set_district(uid, district)
    except AuthError as e:
        raise HTTPException(422, str(e))
    return {"district": district}


@app.delete("/api/me")
def delete_me(authorization: Optional[str] = Header(None)):
    _acc().delete_user(_uid(authorization))
    return {"deleted": True}


@app.get("/api/scans")
def my_scans(authorization: Optional[str] = Header(None)):
    return _acc().scans(_uid(authorization))


@app.delete("/api/scans/{sid}")
def delete_scan(sid: int, authorization: Optional[str] = Header(None)):
    if not _acc().delete_scan(_uid(authorization), sid):
        raise HTTPException(404, "Scan not found")
    return {"deleted": True}


@app.post("/api/outbreak/report")
def outbreak_report(body: dict = Body(...), authorization: Optional[str] = Header(None)):
    """Share ONE of your scans anonymously (district + disease only) with the outbreak map."""
    uid = _uid(authorization)
    try:
        sid = int(body.get("scan_id"))
    except (TypeError, ValueError):
        raise HTTPException(422, "scan_id must be an integer")
    try:
        return _acc().report(uid, sid)
    except AuthError as e:
        raise HTTPException(422, str(e))


@app.get("/api/outbreak")
def outbreak(days: int = 30):
    a = state["acc"]
    return a.outbreak(max(1, min(days, 90))) if a.ok else {"districts": [], "min_reports_shown": 3, "total_reports": 0}


@app.get("/api/guidance/ask")
def guidance_ask(q: str, lang: str = "en"):
    """Free-text search over the cited guidance passages (retrieval only, no generated text)."""
    if not q.strip() or len(q) > 300:
        raise HTTPException(422, "Ask a short question")
    g = pipe().guidance
    return {"results": g.search(q, "te" if lang == "te" else "en"), "note": g.note}


# ---------------------------------------------------------------- WhatsApp Cloud API webhook
@app.get("/api/whatsapp/webhook")
def wa_verify(request: Request):
    q, bot = request.query_params, state["wa"]
    if not bot.enabled:
        raise HTTPException(503, "WhatsApp bot is not configured")
    if q.get("hub.mode") == "subscribe" and q.get("hub.verify_token") == bot.verify_token:
        return PlainTextResponse(q.get("hub.challenge", ""))
    raise HTTPException(403, "Verification failed")


@app.post("/api/whatsapp/webhook")
async def wa_receive(request: Request, tasks: BackgroundTasks):
    bot = state["wa"]
    if not bot.enabled:
        raise HTTPException(503, "WhatsApp bot is not configured")
    raw = await request.body()
    if not verify_signature(raw, request.headers.get("x-hub-signature-256"), bot.app_secret):
        raise HTTPException(403, "Bad signature")
    try:
        payload = json.loads(raw or b"{}")
    except json.JSONDecodeError:
        raise HTTPException(400, "Invalid JSON payload")
    for m in extract_messages(payload):
        tasks.add_task(bot.handle, m)          # answer Meta immediately; analysis runs after the 200
    return {"ok": True}


# ---------------------------------------------------------------- tomato specialist (15 classes + early warning)
from .tomato_api import build_router as _tomato_router  # noqa: E402

app.include_router(_tomato_router(pipe, _limit))
