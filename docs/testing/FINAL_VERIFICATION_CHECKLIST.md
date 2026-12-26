# Final Verification Checklist (`PASS / FAIL / NOT TESTED`)

All results below reflect **direct tool executions observed on `2026-12-22`**:

| Check Area | Execution Scope | Outcome | Observed Evidence |
|---|---|---|---|
| **Backend Pytest Suite (`API`, `Core`, `Tier-1`)** | `CropSense_XAI_TestEnv\.venv`: `pytest -v --ignore=tests/test_onnx.py tests` | **PASS (`32 / 32`)** | `32 passed in 8.94s` (`test_api.py` `11/11`, `test_core.py` `10/10`, `test_tier1.py` `11/11`) |
| **Backend Pytest (`test_onnx.py`)** | `CropSense_XAI_TestEnv\.venv` | **FAIL (Host WDAC Policy)** | `ImportError: DLL load failed while importing onnx_cpp2py_export: An Application Control policy has blocked this file` |
| **Serving Venv Pytest Check** | `backend\.venv\Scripts\pytest.exe -q` | **FAIL (Expected Scope)** | `tests/conftest.py:18` requires `torch` (serving venv is intentionally torch-free) |
| **Torch-Free ONNX Serving Isolation** | `backend\.venv` (`onnxruntime 1.29.0`) | **PASS** | `TORCH_FREE_SERVING_OK onnx 47 True` with `torch`/`shap`/`matplotlib`/`numba` import-blocked |
| **FastAPI Startup & Core Routes** | `TestClient(app)` in `backend\.venv` | **PASS** | HTTP `200` on `/api/health`, `/api/meta`, `/api/model-card`, `/api/report-figure/reliability`, `/api/guidance/ask` (`te`), `/api/outbreak` |
| **Prediction, Grad-CAM, SHAP & EN/TE** | `POST /api/predict` & `/api/predict/structured` | **PASS** | Structured Telugu yield (`200`, `28.38 t/ha`, `10` SHAP); Multimodal PlantVillage (`200`, `conf=0.9159`, `gradcam_png_b64` `165272`, `10` SHAP) |
| **Invalid-Image & Admin Security** | Bad bytes upload & unauthenticated `/api/records` | **PASS** | Bad bytes gracefully fallback (`200`, `mode="none"`, `bad_image` EN/TE note); `/api/records` returns **`403 Forbidden`** |
| **Weather Module & Live Open-Meteo API** | `frontend/src/lib/weather.js` via Node ESM | **PASS** | Live `Kurnool, Andhra Pradesh` ERA5 (`2026-07-21 -> 2026-12-17`): `rain=254mm`, `temp=28.4°C`, `hum=60%` |
| **Frontend Production Build** | `frontend/`: `npm run build` | **PASS** | `vite v5.4.21`: `49` modules transformed cleanly in `564ms` -> `dist/` |
| **Live Frontend <-> Backend Connectivity** | `uvicorn :8000` + `vite :5173` concurrent probe | **PASS** | `DIRECT_BACKEND_HEALTH=200`, `FRONTEND_HTML=200`, `PROXY_API_HEALTH=200`, `PROXY_API_META=200` |
| **Stage 5.0 Licensing Clearance (Paddy Doctor)** | `Kaggle Sec 7(B)` vs `CC BY 4.0` review | **UNRESOLVED (Stop Gate)** | Local academic training clear (`Sec 7(A)`); persistent weight retention/release restricted (`Sec 7(B)`) |
| **Stage 5.1 / 4.9 / 5.2 (4-Class Rice Model)** | Checkpoint creation, external eval, app integration | **BLOCKED / NOT TESTED** | Zero persistent 4-class checkpoints saved; existing 47-class app preserved cleanly |
| **Clean Source Backup & Submission ZIP** | `CropSense_XAI_Clean_Source_Submission.zip` | **PASS** | Rebuilt & verified with docs (`testzip() == None`, zero secrets/DBs/raw datasets) |
