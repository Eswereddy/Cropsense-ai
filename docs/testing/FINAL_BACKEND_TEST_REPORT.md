# Final Backend Test Report

**Audit Date:** `2026-12-22`  
**Production Environment Preserved:** `backend\.venv` (torch-free serving stack: `onnxruntime 1.29.0`, `fastapi 0.165.0`, `scikit-learn 1.9.1`, `xgboost 3.4.1`)  
**Isolated Testing Environment:** `C:\Users\guruc\Downloads\CropSense_XAI_TestEnv\.venv` (`Python 3.14.4`, `torch 2.16.0+cpu`, `scikit-learn 1.9.1`, `xgboost 3.4.1`)

---

## 1. Isolated `pytest` Suite (`32 / 32 PASSED` Across Collected Suites)
Command: `python -m pytest -v --ignore=tests/test_onnx.py tests`
- **`tests/test_api.py` (`11 / 11 PASSED`):** `test_health_and_meta`, `test_structured_only`, `test_image_and_farm_multipart`, `test_low_confidence_is_withheld`, `test_corrupt_image_falls_back_to_structured`, `test_image_only_returns_disease_only`, `test_validation_errors`, `test_farm_schema_has_no_personal_fields`, `test_records_log_has_no_image_data`, `test_rate_limiting`, `test_admin_reload_requires_token`.
- **`tests/test_core.py` (`10 / 10 PASSED`):** `test_split_is_farm_disjoint_both_modes`, `test_temporal_split_orders_years`, `test_synthetic_disease_lowers_yield`, `test_unit_conversion`, `test_farm_frame_has_all_columns_and_nan_disease`, `test_advice_covers_every_default_class_in_both_languages`, `test_temperature_scaling_fixes_overconfidence`, `test_reliability_and_mcnemar`, `test_crop_reference_table_complete`, `test_shap_aggregates_to_original_features`.
- **`tests/test_tier1.py` (`11 / 11 PASSED`):** `test_quality_flags`, `test_experimental_crops`, `test_feedback_store_consent`, `test_feedback_api`, `test_shipped_leaf_gate_loads`, `test_meta_has_msp`, `test_accounts_history_and_outbreak`, `test_severity_runs`, `test_guidance_retrieval`, `test_whatsapp_bot_flow`, `test_whatsapp_endpoints`.

## 2. Windows Application Control (WDAC) Investigation (`tests/test_onnx.py`)
- Running full `pytest -v tests` failed during collection of `tests/test_onnx.py:9` (`ImportError: DLL load failed while importing onnx_cpp2py_export: An Application Control policy has blocked this file`).
- **Forensic Signer Verification (`Get-AuthenticodeSignature`):**
  - `onnx_cpp2py_export.pyd` (`onnx` build/export library): **`STATUS = NotSigned`**, `Signer = empty` -> blocked by host WDAC policy.
  - `onnxruntime_pybind11_state.pyd` (serving inference runtime in `backend\.venv`): **`STATUS = Valid`**, `Signer = CN=Microsoft Corporation, O=Microsoft Corporation, L=Redmond, S=Washington, C=US` -> allowed cleanly.
- **Serving Isolation Verified Without `onnx` C++ DLL:** Blocking `torch`, `torchvision`, `shap`, `matplotlib`, `numba` in `sys.meta_path` inside `backend\.venv` cleanly returned `TORCH_FREE_SERVING_OK onnx 47 True`.

## 3. Live `TestClient` API & Multimodal Pipeline Verification (`backend\.venv`)
- `GET /api/health`: `200 OK` (`vision.loaded=True`, `runtime="onnx"`, `47` classes; `yield.loaded=True`, `xgb`, `12,600` synthetic rows).
- `GET /api/meta`, `/api/model-card`, `/api/report-figure/reliability`, `/api/guidance/ask?q=Tomato+late+blight&lang=te`, `/api/outbreak`: All **`200 OK`**.
- `POST /api/predict/structured` (`lang="te"`): **`200 OK`** (`mode="structured_only"`, `t_ha=28.38`, `10` SHAP features, Telugu disclaimer).
- `POST /api/predict` (PlantVillage leaf `.JPG` + `SAMPLE_FARM`): **`200 OK`** (`mode="parallel"`, `conf=0.9159`, `gradcam_png_b64` len `165,272`, `10` SHAP features).
- `POST /api/predict` (corrupt `b"not-an-image"`): Graceful **`200 OK`** fault-tolerant fallback (`mode="none"`, EN/TE `bad_image` note).
- `GET /api/records` (no `X-Admin-Token`): **`403 Forbidden`**.
- **Rice 4-Class New Checkpoint Routes:** `NOT TESTED (BLOCKED)` — Stages `5.0–5.3` gated cleanly.
