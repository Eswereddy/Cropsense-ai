# CropSense-XAI — Backend API Documentation

Base URL (local): `http://localhost:8000` | Interactive Swagger Docs: `/docs` | OpenAPI Schema: `/openapi.json`

## Public & Core Inference Endpoints
- `GET /api/health` — Returns service health (`ok`), loaded vision runtime (`onnx`, `efficientnet_b0_timm`, `47` classes), yield bundle status (`xgb`, `synthetic_training_data: true`), and storage backend info (`sqlite` / `postgresql`).
- `GET /api/meta` — Returns supported crops (`CROPS`), irrigation types, districts, Kharif 2026-27 MSP table, 47 disease descriptors (EN/TE), `SAMPLE_FARM`, disclaimers, and `max_image_mb`.
- `POST /api/predict` — Multipart form accepting optional `image` (`UploadFile`), optional `farm` (JSON string matching `FarmInput`), `lang` (`en`|`te`), `explain` (`bool`), and `save_history` (`bool`). Performs fault-tolerant decision-level fusion (`parallel`, `disease_only`, `structured_only`, or graceful `none` with bilingual `notes` if corrupt/missing) plus `Grad-CAM` (`gradcam_png_b64`) and `TreeSHAP` (`shap`).
- `POST /api/predict/structured` — JSON `PredictRequest` (`farm`, `lang`, `explain`) returning structured-only XGBoost yield prediction + SHAP without an image.
- `GET /api/model-card` — Returns evaluation metrics from `backend/reports/metrics.json`.
- `GET /api/report-figure/reliability` — Returns `backend/reports/fig_reliability.png`.

## Advisory, Community & Auth Endpoints
- `GET /api/guidance/ask?q=<query>&lang=<en|te>` — TF-IDF passage retrieval from cited ICAR-TNAU/university extension documents (`app/data/guidance.json`).
- `POST /api/feedback` & `GET /api/feedback/stats` — Verdict logging; photos stored (EXIF stripped, `<= 512 px`) ONLY with `consent=true`.
- `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/me`, `PUT /api/me/district`, `GET/DELETE /api/scans` — Signed token accounts (passwordless PII excluded) & user scan history.
- `GET /api/outbreak`, `POST /api/outbreak/report` — `k`-anonymized (`OUTBREAK_K >= 3`) anonymous district disease tallies.
- `POST /api/whatsapp/webhook` — Optional Meta WhatsApp Cloud API integration.

## Protected Admin Endpoints (`X-Admin-Token` header required; returns `403` when unset/wrong)
- `GET /api/records?limit=50` — Recent metadata-only prediction summaries (zero image bytes).
- `POST /api/admin/reload` — Hot-reloads vision and yield weights.
- `GET /api/admin/feedback`, `GET /api/admin/feedback/{fid}/photo` — Consented field review export.
