# Architecture & Strict Separation of Application vs. Research Models

This document prevents accidental conflation between CropSense-XAI's **currently deployed 47-class application model** and its **4-class Paddy Doctor Rice Disease research model** (`Stages 4.1–4.9`).

---

## 1. Existing Shipping Application Stack (Verified Functional)

- **Frontend:** React `18.3.1` + Vite `5.4.21` + PWA (`frontend/src/App.jsx`, components: `ImageInput.jsx`, `FarmForm.jsx`, `Results.jsx`, `History.jsx`, `Account.jsx`, `Outbreak.jsx`, `Research.jsx`, `Guidance.jsx`, `Feedback.jsx`, `Revenue.jsx`, `WeatherFill.jsx`, `Mic.jsx`; bilingual UI via `i18n.js` in English & Telugu).
- **Backend API:** FastAPI (`backend/app/main.py`) with CORS middleware, per-IP rate limiting (`RateLimiter`, configurable `TRUST_PROXY`), SQLite/PostgreSQL account & consent-feedback stores, Open-Meteo client weather integration, and decision-level multimodal pipeline (`backend/app/services/pipeline.py`).
- **Vision Model (`backend/weights/`):**
  - `vision.onnx` (`16,004,631` B) + `vision_head.npz` + `vision_meta.json`: **`efficientnet_b0_timm` (`47` classes)**, `temperature = 0.9596` (~`0.96`), `confidence_threshold = 0.70`, `epochs = 7`, `val_acc = 0.8532`.
  - Contains `3` experimental rice disease labels (`Rice___Bacterial_leaf_blight`, `Rice___Blast`, `Rice___Brown_spot` trained on `53` small-set rice test images) and **`0` Healthy rice class**.
  - Held-out metrics (`backend/reports/metrics.json`): PlantVillage lab `94.82%` (`n=1,042`, `ECE=0.015`); **PlantDoc official field test `57.63%`** (`n=236`, `top-3=83.9%`, `ECE=0.0993`; answers `46.19%` at threshold `0.70` with `77.06%` accepted accuracy); tiny rice slice `88.68%` (`n=53`, indicative only).
- **Yield Model (`backend/weights/yield.joblib`, `2,740,670` B):**
  - Synthetic XGBoost (`xgb`) structured + decision-level fused regressors trained on `12,600` synthetic rows (`synthetic_training_data: true`), paired with XGBoost TreeSHAP feature attribution (`shap = 10` features in test output).
- **Explainability & Tier-1 Gates:** ONNX-compatible NumPy Grad-CAM (`gradcam_png_b64`), photo quality gate (`min_side`, `luma`, `contrast`, `blur`), and not-a-leaf gate (`threshold = 0.44`).

---

## 2. Rice Disease 4-Class Research Model Track (`Stages 4.1–4.9`, Not Integrated)

- **Architecture:** `MobileNetV3-Small` (`IMAGENET1K_V1` initialization, `1,521,956` params, RGB `224×224` letterboxed with neutral `[124, 116, 104]` padding).
- **Classes (`4`):** `bacterial_leaf_blight`, `blast`, `brown_spot`, `normal`.
- **Dataset (`Stage 2.7` frozen family-disjoint split from Paddy Doctor):** `4,883` exact-unique clean images across `1,723` physical/burst families (`train: 3,379`, `validation: 748`, `test: 756`).
- **Stage 4.1 Baseline (`Epoch 6/11`):** `val_macro_f1 = 85.68%` (`0.85678`), single-pass `756`-image `test_acc = 89.02%` (`0.89021`), `test_macro_f1 = 85.99%` (`0.85994`), `macro_roc_auc = 0.96873` (`BLB F1 = 0.71429`, unseen `IR20 BLB` `0/10`).
- **Stage 4.4 Improved Experiment (`EXP-4.3-P1`, `Epoch 24/30`, `756`-test sealed):** `val_accuracy = 91.04%` (`0.91043`), `val_macro_f1 = 89.03%` (`0.89031`), `val_macro_roc_auc = 0.97407` (`BLB F1 = 0.82353`, `blast F1 = 0.92075`, `brown_spot F1 = 0.88000`, `normal F1 = 0.93694`), audited independently in Stage 4.5.
- **Weight Retention & Integration Status:** Both Stage 4.1 and Stage 4.4 kept weights strictly **in RAM only** (`0` `.pt`/`.pth`/`.onnx` saved on disk) due to Kaggle Paddy Disease Classification Section 7(B) non-redistribution controls. Consequently, **Stage 4.9 is `BLOCKED — MODEL CHECKPOINT REQUIRED`**, and Stages `5.0–5.3` integration/export did not execute.
- *(Note: Earlier exploratory Mendeley V1 checkpoints `best_model.pth` / `final_model.pth` in `backend/data/audit_workspace/Rice_V1_Mendeley_Stage4_MobileNetV3Small/` are separate studio+field Mendeley artifacts and are NOT substituted for Paddy Doctor `EXP-4.3-P1` or integrated into the app.)*
