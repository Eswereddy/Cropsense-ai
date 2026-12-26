# CropSense-XAI — Final Testing & QA Verification Report

**Test Date:** `2026-12-22`  
**Methodology:** All checks executed directly on this machine with zero mocked server fabrications and explicit reporting of scope and Windows Application Control (WDAC) constraints.

---

## 1. Summary Table (`PASS / FAIL / NOT TESTED`)

| Test Suite / Check | Environment Used | Scope & Command | Outcome | Observed Result |
|---|---|---|---|---|
| **Backend Pytest Suite (Core, API, Tier-1)** | Isolated `CropSense_XAI_TestEnv\.venv` (`Python 3.14.4`, `torch 2.16.0+cpu`, `scikit-learn 1.9.1`, `xgboost 3.4.1`) | `python -m pytest -v --ignore=tests/test_onnx.py tests` | **PASS (`32 / 32`)** | **`32 passed in 8.94s`**: `test_api.py` (`11/11`), `test_core.py` (`10/10`), `test_tier1.py` (`11/11`) |
| **Backend ONNX Export Pytest (`test_onnx.py`)** | `CropSense_XAI_TestEnv\.venv` | `pytest -v tests` (collecting `test_onnx.py`) | **FAIL (Host Policy)** | Collection interrupted: `ImportError: DLL load failed while importing onnx_cpp2py_export: An Application Control policy has blocked this file` |
| **Serving Env Pytest Investigation (`backend\.venv`)** | Production serving `backend\.venv` (`requirements-serve.txt`) | `backend\.venv\Scripts\pytest.exe -q` | **FAIL (Expected Scope)** | `tests\conftest.py:18` imports `torch` (`ModuleNotFoundError: No module named 'torch'`). Serving venv is intentionally torch-free (~300 MB Render limit). |
| **Torch-Free Serving Isolation Check** | `backend\.venv` (`onnxruntime 1.29.0`) | Import `app.main`, `pipeline`, `vision_onnx`, `CropSensePipeline()` with `torch`/`shap`/`matplotlib`/`numba` blocked in `sys.meta_path` | **PASS** | `TORCH_FREE_SERVING_OK onnx 47 True` |
| **FastAPI App Startup, Health & Model Endpoints** | `backend\.venv` (`TestClient(app)`) | `/api/health`, `/api/meta`, `/api/model-card`, `/api/report-figure/reliability`, `/api/guidance/ask` (`lang=te`), `/api/outbreak` | **PASS** | All returned HTTP `200`; `vision.loaded=True` (`onnx`, `47` classes), `yield.loaded=True` (`xgb`, `12,600` synthetic rows) |
| **Multimodal & Structured Prediction + XAI + Telugu** | `backend\.venv` (`TestClient(app)`) | `POST /api/predict/structured` (`te`), `POST /api/predict` (PlantVillage leaf + `farm`) | **PASS** | Structured `200` (`t_ha=28.38`, `10` SHAP, Telugu disclaimer); Multimodal `200` (`conf=0.9159`, `gradcam_png_b64` `165,272` chars, `10` SHAP) |
| **Invalid-Image & Admin Security Checks** | `backend\.venv` (`TestClient(app)`) | `POST /api/predict` (`bad.jpg` `b"not-an-image"`), `GET /api/records` (no header) | **PASS** | Corrupt image gracefully handled (`200`, `mode="none"`, bilingual `bad_image` note, zero crash); `/api/records` blocked unauthenticated access (`403 Forbidden`) |
| **Frontend Weather Module & Live Open-Meteo API** | Node.js ESM (`frontend/src/lib/weather.js`) | `seasonWindow()`, `aggregate()`, live `geocode('Kurnool')` + `seasonWeather()` | **PASS** | `Kurnool, Andhra Pradesh` (`15.82887, 78.03602`) -> live ERA5 (`2026-07-21 -> 2026-12-17`): `rainfall_mm=254`, `temperature_c=28.4`, `humidity_pct=60` |
| **Frontend Production Bundle Build** | Node.js / Vite (`frontend/`) | `npm run build` | **PASS** | `vite v5.4.21`: `49` modules transformed cleanly in `564ms` -> `dist/` |
| **Live Frontend <-> Backend Connectivity (`:5173 <-> :8000`)** | `uvicorn app.main:app` (`:8000`) + `npx vite` (`:5173`) | Concurrent startup + HTTP probe (`http://127.0.0.1:8000/api/health`, `127.0.0.1:5173/`, `/api/health`, `/api/meta`) + clean teardown | **PASS** | `DIRECT_BACKEND_HEALTH=200`, `FRONTEND_HTML=200`, `PROXY_API_HEALTH=200`, `PROXY_API_META=200` |
| **4-Class Rice Model Tests (`Stage 4.9 / 5.2`)** | N/A | Evaluate / integrate 4-class `MobileNetV3-Small` | **NOT TESTED (BLOCKED)** | Stage 5.0/5.1/4.9 blocked by missing authorized persistent checkpoint |
| **Docker Build / Remote Render Cloud Deploy** | N/A | `docker compose up --build` / Render deploy | **NOT TESTED** | Verified statically (`render.yaml`, `docker-compose.yml`, `Dockerfile.serve`); offline scope |

---

## 2. Detailed `pytest` Case Log (`32 / 32 PASSED` in `CropSense_XAI_TestEnv\.venv`)
- `tests/test_api.py` (`11 passed`): `test_health_and_meta`, `test_structured_only`, `test_image_and_farm_multipart`, `test_low_confidence_is_withheld`, `test_corrupt_image_falls_back_to_structured`, `test_image_only_returns_disease_only`, `test_validation_errors`, `test_farm_schema_has_no_personal_fields`, `test_records_log_has_no_image_data`, `test_rate_limiting`, `test_admin_reload_requires_token`.
- `tests/test_core.py` (`10 passed`): `test_split_is_farm_disjoint_both_modes`, `test_temporal_split_orders_years`, `test_synthetic_disease_lowers_yield`, `test_unit_conversion`, `test_farm_frame_has_all_columns_and_nan_disease`, `test_advice_covers_every_default_class_in_both_languages`, `test_temperature_scaling_fixes_overconfidence`, `test_reliability_and_mcnemar`, `test_crop_reference_table_complete`, `test_shap_aggregates_to_original_features`.
- `tests/test_tier1.py` (`11 passed`): `test_quality_flags`, `test_experimental_crops`, `test_feedback_store_consent`, `test_feedback_api`, `test_shipped_leaf_gate_loads`, `test_meta_has_msp`, `test_accounts_history_and_outbreak`, `test_severity_runs`, `test_guidance_retrieval`, `test_whatsapp_bot_flow`, `test_whatsapp_endpoints`.
