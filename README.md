# CropSense-XAI: Explainable Multimodal Crop Disease Diagnosis & Agricultural Decision Support

CropSense-XAI is a precision-agriculture decision-support web application and research framework pairing computer-vision leaf disease diagnosis (**ONNX Runtime EfficientNet-B0 + NumPy Grad-CAM**) with structured agronomic yield estimation (**XGBoost + TreeSHAP**) and bilingual **English / Telugu** farmer interfaces.

> **Critical Model & Research Disclosure (Read Before Evaluating or Deploying)**
> 1. **Existing Functional Application (`backend/weights/`):** Ships a working **`47`-class `efficientnet_b0_timm` ONNX** classifier (`16.0 MB`), a binary leaf/non-leaf probe (`ood.npz`), and a **synthetic** XGBoost yield bundle (`yield.joblib`). Three rice disease classes (`Rice___Bacterial_leaf_blight`, `Rice___Blast`, `Rice___Brown_spot`) are marked **experimental** (`0` healthy rice class; treatment advice withheld).
> 2. **4-Class Rice Research Model (`MobileNetV3-Small`, Stages 4.1–5.2D):** Audited experimentally in RAM only (**`0` persistent `.pth`/`.onnx` weights shipped**, **NOT integrated into production**, and **NOT production-ready**). While achieving `91.04%` accuracy (`0.89031` macro-F1) on Paddy Doctor Tamil Nadu validation, independent external testing in Stage 5.2A exposed severe cross-domain failure (**`29.14%`** on Odisha `300×300` disease tiles; **`56.84%`** healthy specificity on Bangladesh outdoor captures).
> 3. **Current Research Stage (`Stage 5.2D`):** **`BLOCKED — OFFICIAL ARCHIVE ACCESS`** (pending authorized IEEE DataPort `10.21227/hz4v-af08` subscriber download / Kaggle Section 7(B) sponsor clearance, and dedicated Andhra Pradesh / Telangana outdoor collection). **Not all research stages are complete.**
> 4. **Synthetic Yield Model:** `yield.joblib` was trained exclusively on **`12,600` synthetic rows** (`ml/data_synth.py`) and is flagged `synthetic_training_data: true` in both API responses and the UI.

> 5. **Tomato Specialist (`/api/tomato/*`, Tomato tab):** A separate **15-class** `efficientnet_b0_timm` ONNX model (`backend/weights/tomato/`) for tomato diseases, pests and nutrient deficiencies, with causes, effects, spread and prevention (EN/TE) and a weather-based early warning. Test accuracy: `97.7%` on PlantVillage lab photos, `92.2%` on Tomato-Village field photos, only `53.6%` on PlantDoc web photos (`n = 69`). The early-warning rules are screening heuristics from extension pages, not validated forecasts. Details, limits and retrain steps: [`TOMATO.md`](TOMATO.md).

---

## 1. Project Overview

Smallholder farmers often lack timely access to plant-pathology diagnostics and localized productivity forecasts. CropSense-XAI provides a fault-tolerant multimodal pipeline that accepts a leaf photograph, structured farm/weather inputs, or both, returning calibrated predictions with visual and tabular attributions while abstaining on degraded or low-confidence leaf photos.

## 2. Problem Statement

Conventional single-modality lab classifiers suffer steep accuracy drops under outdoor field conditions, provide uncalibrated overconfident outputs without leaf validation, and offer black-box predictions without agronomist-verifiable explanations. Conversely, standalone yield regressors ignore foliar disease pressure. CropSense-XAI addresses these gaps through calibrated decision-level fusion, Tier-1 image/OOD gating, and honest documentation of lab-to-field domain shifts.

## 3. Key Features

- **Calibrated 47-Class Vision Classifier (`efficientnet_b0_timm` ONNX):** Leaf-grouped PlantVillage core (`38` classes) fine-tuned with PlantDoc real-field photos plus experimental Cotton (`6`) and Rice (`3`) disease slices, temperature-scaled (`T ≈ 0.96`), and gated at confidence threshold `0.70`.
- **Tomato Specialist (15 classes + Early Warning):** Late/early blight, Septoria, leaf mold, target spot, bacterial spot, yellow leaf curl / spotted wilt / mosaic viruses, spider mites, leaf miner, N / Mg / K deficiency and healthy leaves, each with cause, effect, spread and prevention in English and Telugu, plus a 7-day weather risk screen per district. See [`TOMATO.md`](TOMATO.md).
- **Tier-1 Photo Quality & Not-a-Leaf Safeguards:** Pre-inference checks reject blurry, dark, glared, tiny (`< 120 px`), or non-leaf photographs (`ood.npz`, `threshold = 0.44`).
- **Explainable AI (Grad-CAM & TreeSHAP):** Exact NumPy Grad-CAM spatial overlays for vision predictions (no PyTorch runtime required in serving) and XGBoost TreeSHAP feature attributions for yield predictions.
- **Open-Meteo Weather Auto-Fill & MSP Revenue Band:** Client-side Open-Meteo ERA5/forecast retrieval (village search / GPS without transmitting user location to the server) plus Kharif `2026-27` MSP revenue estimates.
- **Bilingual English & Telugu UI + PWA:** Localized interface (`frontend/src/i18n.js`), speech synthesis/input helpers, offline app shell, scrypt user accounts, consented feedback capture (`EXIF` stripped, `<= 512 px`), cited extension guidance (`app/data/guidance.json`), and WhatsApp webhook skeleton.

## 4. System Architecture

```text
Leaf Photo ──► Tier-1 Quality & LeafGate (ood.npz) ──► EfficientNet-B0 ONNX + NumPy Head + T Scaling ──► ĉ, p_M + Grad-CAM
                                                                                                             │
Soil / Weather / Crop / Sowing ──► Pipeline Preprocessor ──► XGBoost Regressor + TreeSHAP ◄── decision fusion┘
                                                                        │
                                                                        ▼
                                                 Record D = (ĉ, p_M, ŷ, Grad-CAM, TreeSHAP) + Extension Guidance
```

Detailed architectural separation between the shipping `47`-class system and the unintegrated 4-class rice research branch is documented in [`docs/architecture/SYSTEM_ARCHITECTURE.md`](docs/architecture/SYSTEM_ARCHITECTURE.md) and [`docs/architecture/ARCHITECTURE_AND_MODELS_SEPARATION.md`](docs/architecture/ARCHITECTURE_AND_MODELS_SEPARATION.md).

## 5. Technology Stack

| Layer | Technologies |
|---|---|
| **Backend API** | Python, FastAPI, Uvicorn, Pydantic, Slow/Per-IP RateLimiter, SQLite / PostgreSQL (`DATABASE_URL`) |
| **Inference & XAI** | ONNX Runtime (`requirements-serve.txt`, torch-free), NumPy, Pillow, OpenCV/Grad-CAM, XGBoost TreeSHAP |
| **Research / Training** | PyTorch, TorchVision, `timm`, scikit-learn, SIFT / perceptual hashing (`CropSense_Rice_Stage*`) |
| **Frontend & PWA** | React 18, Vite 5, Web Speech API (EN/TE), Service Worker (`sw.js`), Web Manifest |
| **Containers & Cloud** | Docker, Docker Compose, Nginx, Render Blueprint (`render.yaml`) |

## 6. Installation Instructions

See the full guide at [`docs/installation/INSTALLATION_GUIDE.md`](docs/installation/INSTALLATION_GUIDE.md). Summary:

- **Prerequisites:** Python `3.11+` (`3.14` verified locally in test venv), Node.js `18+`, npm.
- **Serving-only backend dependencies:** `pip install -r backend/requirements-serve.txt` (torch-free, fits `~300–400 MB` RAM).
- **Full training & test dependencies:** `pip install -r backend/requirements.txt`.
- **Environment templates:** Copy `backend/.env.example` -> `backend/.env` and `frontend/.env.example` -> `frontend/.env` (`AUTH_SECRET` recommended outside ephemeral dev; leave `ADMIN_TOKEN` strong). Never commit `.env` files.

## 7. Backend & Frontend Startup Instructions

**Backend (from `backend/`):**
```bash
pip install -r requirements-serve.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Interactive OpenAPI docs run at `http://localhost:8000/docs`. Note: `backend/weights/yield.joblib` and `backend/weights/vision.onnx` ship ready to serve; regenerate synthetic yield anytime via `python -m ml.train_yield`.

**Frontend (from `frontend/`):**
```bash
npm install
npm run dev       # http://localhost:5173 (proxies /api -> localhost:8000)
npm run build     # production bundle under frontend/dist/
```

**Backend Automated Tests (from `backend/` with full `requirements.txt`):**
```bash
pytest -q
```

## 8. API Documentation

Full endpoint reference: [`docs/architecture/API_DOCUMENTATION.md`](docs/architecture/API_DOCUMENTATION.md). Core routes:

- `GET /api/health` — Model runtime status, storage mode, synthetic yield flag.
- `GET /api/meta` — Crops, districts, MSP defaults, `SAMPLE_FARM`, 47 disease descriptors (EN/TE).
- `POST /api/predict` — Multipart `image` + `farm` JSON -> decision-level fusion, Grad-CAM PNG base64, TreeSHAP.
- `POST /api/predict/structured` — JSON farm inputs -> structured XGBoost yield + TreeSHAP.
- `GET /api/model-card` & `GET /api/report-figure/reliability` — Active `47`-class metrics & reliability plot.
- `GET /api/guidance/ask`, `POST /api/feedback`, `POST /api/auth/*`, `GET/POST /api/outbreak*`, `POST /api/whatsapp/webhook`.
- Admin (`X-Admin-Token` required): `GET /api/records`, `POST /api/admin/reload`, `GET /api/admin/feedback*`.

## 9. Disease Prediction Workflow

1. Uploaded leaf images are decoded and validated in RAM (`<= MAX_IMAGE_MB`, EXIF stripped, zero unconsented image storage).
2. **Photo-Quality Gate:** Flags tiny (`< 120 px`), dark (`< 45`), over-bright (`> 220`), low-contrast (`< 18`), or blurry (`< 60`) frames.
3. **Not-a-Leaf Gate (`ood.npz`):** Evaluates pooled EfficientNet-B0 features (`threshold = 0.44`); rejects non-leaf photos before classification.
4. **ONNX Classification & Calibration:** `vision.onnx` extracts spatial feature maps; `vision_head.npz` applies the pooled classifier head and temperature scaling (`T = 0.9596`).
5. **Confidence Withholding:** Predictions below `0.70` are suppressed and routed to agronomist review; `Rice` and `Cotton` predictions carry explicit experimental notices and omit treatment recommendations.

## 10. Grad-CAM & SHAP Explanations

- **Grad-CAM (`app/services/explain.py` & `vision_onnx.py`):** Computes class-discriminative saliency directly over final convolutional activations (`> 0.999` correlation vs PyTorch Grad-CAM verified by `tests/test_onnx.py`) and blends a red/orange heatmap overlay onto the resized leaf preview.
- **TreeSHAP (`app/services/yield_model.py`):** Uses XGBoost's native TreeSHAP (`pred_contribs=True`) across 10 grouped soil, weather, crop, sowing, history, and fused disease features to return directional positive/negative yield drivers in English and Telugu.

## 11. Weather & Yield Modules

- **Open-Meteo Auto-Fill (`frontend/src/lib/weather.js`):** Queries geocoding and ERA5/archive weather from the browser (sowing month through up to `150` days, `~5`-day archive lag) to populate cumulative rainfall, mean temperature, and humidity without exposing farmer location to the backend.
- **Synthetic Yield Estimation (`backend/ml/data_synth.py`, `train_yield.py`):** Generates `12,600` synthetic crop-environment rows across `10` crops (`rice`, `maize`, `cotton`, `groundnut`, `pepper`, `tomato`, `potato`, `soybean`, `grape`, `sugarcane`) and trains both structured-only and disease-fused `XGBRegressor` bundles.

## 12. Dataset Sources & Licensing

Full provenance and licensing registers live under [`docs/research/datasets/DATASET_LICENSE_REGISTER.md`](docs/research/datasets/DATASET_LICENSE_REGISTER.md), [`docs/research/stage-5/stage5_2C/stage5_2C_licensing_matrix.csv`](docs/research/stage-5/stage5_2C/stage5_2C_licensing_matrix.csv), and [`docs/research/stage-5/stage5_2D/stage5_2D_licensing_and_permissions_matrix.csv`](docs/research/stage-5/stage5_2D/stage5_2D_licensing_and_permissions_matrix.csv):

| Dataset | Scope / Region | License | Status in CropSense-XAI |
|---|---|---|---|
| **PlantVillage (`color/`)** | 38 lab leaf classes | `CC0` / Public domain research | **Active** (`47`-class `vision.onnx` base) |
| **PlantDoc (`236` test + train)** | Web-scraped outdoor field photos | `CC BY 4.0` | **Active** (`47`-class field adaptation & held-out test) |
| **GitHub Cotton / Rice / ImageNet** | Experimental Cotton (`6`), Rice (`3`), ImageNet non-leaf (`1,000`) | Repository-specific | Experimental `vision.onnx` slices + `LeafGate` only (`ml/prepare_extra.py`) |
| **Paddy Doctor (Local Kaggle Archive)** | `4,883` clean (`1,723` fam, Tirunelveli TN) | Kaggle Sec 7(A) + `CC BY 4.0` + **Sec 7(B)** | **Research RAM-only** (`756` test sealed; `0` persistent weights) |
| **Paddy Doctor (IEEE DataPort `10.21227/hz4v-af08`)** | `16,225` TN field images | `CC BY 4.0` (**Subscription login gated**) | **Blocked** pending user subscriber download |
| **Sethy et al. (`10.17632/fwcj7stb8r.2`)** | `683` Odisha disease families (`0` Healthy) | `CC BY 4.0` | **External Track A evaluation only** |
| **Mendeley 10-Class (`10.17632/n8jpkpfz5p.1`)** | `118` Bangladesh outdoor Stage 6A (`0` BLB) | `CC BY 4.0` | **External Track B evaluation only** |
| **RiceLeafBD (`10.17632/kx9rx8p2mz.1`)** | `956` unique / `938` fam (Sylhet/Dhaka BD; `0` Blast) | `CC BY 4.0` | **Audited & staged locally** (`0` weights trained; EXIF/Messenger confound noted) |
| **RiceLeafDiseaseBD (`10.17632/86s4jzj2m4.3`)** | `5,022` clean / `4,010` fam (Gazipur BD; `0` BLB) | `CC BY 4.0` | **Audited & staged locally** (`14` cross-class families quarantined) |
| **ICAR (`AIKosh`), Namala (`zfwkkdj6dk`), `Project-AgML`** | Unattributed / undocumented / leaky | `UNRESOLVED` / Unverified / Fraudulent | **Excluded / Disqualified** (`AgML` caught scraping `457` images across PD/Sethy/RLDBD/RLBD) |

**No raw datasets, `.venv` environments, `node_modules`, `.env` files, databases, or Paddy Doctor checkpoints are committed to this repository.**

## 13. Honest Model Evaluation Results

### 13A. Active 47-Class Application Vision Model (`backend/reports/metrics.json`)

| Evaluation Split | Samples (`n`) | Top-1 Accuracy | Macro F1 (Present) | Top-3 | ECE | Coverage @ `0.70` | Accepted Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PlantVillage (Lab, leaf-grouped)** | 1,042 | **94.82%** | 94.90% | 99.90% | 0.0150 | 92.13% | 97.71% |
| **PlantDoc Official Test (Unseen Field)** | 236 | **57.63%** | 57.70% | 83.90% | 0.0993 | 46.19% | 77.06% |
| **Prior Lab-Only Baseline on PlantDoc Test** | 236 | 22.03% | 16.45% | 47.03% | 0.4183 | 38.14% | 23.33% |
| **Experimental Cotton / Rice Test Slices** | 33 / 53 | 90.91% / 88.68% | 92.43% / 87.88% | 96.97% / 100% | 0.0527 / 0.0901 | 93.94% / 84.91% | 93.55% / 95.56% |

- `LeafGate` (`n_test = 615`): accepts `98.49%` of leaves, rejects `94.00%` of ImageNet non-leaf negatives (`97.88%` accepted on PlantDoc test).
- Severity proxy (HSV green loss inside GrabCut mask): weak proxy (`AUC = 0.652` PV, `0.660` PD; disclosed as a rough visual hint).

### 13B. Experimental 4-Class Rice Research Track (`MobileNetV3-Small`, Not Integrated)

| Experiment / Evaluation Track | Dataset / Scope | Accuracy | Macro-F1 | Key Per-Class & Calibration Observation |
|---|---|---:|---:|---|
| **Stage 4.1 Baseline** (`Ep 6/11`, PD test) | Paddy Doctor Tamil Nadu (`n=756`) | `89.02%` | `0.85994` | `BLB F1 = 0.71429`; unseen `IR20 BLB` `0/10` |
| **Stage 4.4 / 5.2A `EXP-4.3-P1`** (`Ep 24/30`, val) | Paddy Doctor Tamil Nadu (`n=748`, `756` test sealed) | **`91.04%`** | **`0.89031`** | `BLB F1 = 0.82353`, `ECE = 0.04457`, RAM-only (`0` weights saved) |
| **Stage 5.2A External Track A** (`CC BY 4.0`) | Sethy et al., Odisha (`n=683`, `300×300`, `0` Healthy) | **`29.14%`** | `0.21689` | **`BLB` recall `1.04%` (`1/96`)**, `ECE = 0.35530`, errors more confident (`0.656`) than hits (`0.592`) |
| **Stage 5.2A External Track B** (`CC BY 4.0`) | Mendeley Stage 6A, Bangladesh (`n=118` / `44` fam) | **`51.69%`** | `0.36281` | **`Healthy` specificity `56.84%` (`54/95`)**: `85.7%` daytime GPS vs `51.9%` late-afternoon `Xiaomi` |

Detailed audits: [`docs/research/stage-5/stage5_2A/stage5_2A_final_report.md`](docs/research/stage-5/stage5_2A/stage5_2A_final_report.md) and [`docs/research/stage-5/stage5_2B/stage5_2B_external_failure_analysis.md`](docs/research/stage-5/stage5_2B/stage5_2B_external_failure_analysis.md).

## 14. Known Limitations

1. **Field vs. Lab Accuracy Gap (`47`-Class App):** Real-field PlantDoc accuracy (`57.63%`) remains substantially lower than PlantVillage lab accuracy (`94.82%`); `Rice` (`0` healthy) and `Cotton` remain experimental (`no advice`).
2. **4-Class Rice Research Model Not Production-Ready:** Collapses across image framing/scale/lighting shifts (`29.14%` Odisha `300×300` tiles; `56.84%` Bangladesh Healthy specificity) and holds zero persistent weights.
3. **Synthetic Yield Data:** `yield.joblib` reflects simulated agronomic formulas (`data_synth.py`), not actual multi-year district crop-cutting ground truth.
4. **Regional India Coverage Gap:** Zero verified open-access Andhra Pradesh or Telangana outdoor rice-leaf image datasets exist publicly (`Stage 5.2D`).
5. **ONNX Export Host Constraint:** Running PyTorch-to-ONNX serialization (`import onnx`) locally on Windows triggers WDAC blocks on unsigned `onnx_cpp2py_export.pyd` (serving via `onnxruntime` works cleanly; `tests/test_onnx.py` TorchScript path passes).

## 15. Research Status

Current Stage (`5.2D` — [`docs/research/stage-5/stage5_2D/stage5_2D_training_readiness_decision.md`](docs/research/stage-5/stage5_2D/stage5_2D_training_readiness_decision.md)):

> **`BLOCKED — OFFICIAL ARCHIVE ACCESS`**

- `5,978` clean Bangladesh open `CC BY 4.0` images (`956` `RiceLeafBD` + `5,022` `RiceLeafDiseaseBD`, `0` PD/Sethy/Track B overlap) are audited and staged locally (`raw_downloads` / excluded from Git), **but** multi-domain training cannot begin without the authorized **IEEE DataPort `10.21227/hz4v-af08` (`CC BY 4.0`) Indian anchor** (currently subscription/login-gated) or written Kaggle Section 7(B) sponsor clearance to prevent `100%` `RiceLeafBD` (`BLB`) vs `RiceLeafDiseaseBD` (`Blast`) source shortcuts.
- The `756`-image Paddy Doctor `test` split remains **strictly sealed**.

## 16. Deployment Instructions

See [`docs/deployment/DEPLOYMENT_GUIDE.md`](docs/deployment/DEPLOYMENT_GUIDE.md):
- **Local Docker Compose:** `docker compose up --build` (API `:8000`, Nginx UI `:8080`).
- **Render Blueprint (`render.yaml`):** Uses torch-free `backend/Dockerfile.serve` (`requirements-serve.txt`, `/api/health`) and static Vite build (`frontend/dist`). Set `CORS_ORIGINS`, `DATABASE_URL` (PostgreSQL for durable accounts/feedback), `AUTH_SECRET`, and `ADMIN_TOKEN` cleanly in Render environment settings.

## 17. Project Folder Structure

```text
Cropsense-ai/
├── backend/
│   ├── app/                  # FastAPI API, schemas, multimodal pipeline, ONNX Vision, TreeSHAP Yield, EN/TE guidance
│   ├── ml/                   # Training, ONNX export, evaluation, calibration, and synthetic yield scripts
│   ├── reports/              # Committed 47-class app evaluation metrics & reliability figure
│   ├── tests/                # Pytest suite (37 tests covering core, API, ONNX equivalence, Tier-1 gates)
│   ├── weights/              # Committed serving bundle (vision.onnx, vision_head.npz, vision_meta.json, ood.npz, yield.joblib)
│   ├── Dockerfile / Dockerfile.serve
│   ├── requirements.txt / requirements-serve.txt
│   └── .env.example
├── frontend/
│   ├── public/               # PWA manifest, icons, offline service worker
│   ├── src/                  # React 18 components, EN/TE i18n, Open-Meteo weather client, MSP & voice utilities
│   ├── Dockerfile / nginx.conf / vite.config.js
│   └── .env.example
├── docs/
│   ├── architecture/         # System architecture, model separation, API reference, project overview
│   ├── deployment/           # Docker / Render deployment & release notes
│   ├── installation/         # Environment setup & bilingual user guide
│   ├── security/             # Security, secrets & cleanliness audits
│   ├── testing/              # Backend, frontend, model & verification test reports
│   └── research/             # Project report, model cards, Stage 4 (4.1–4.9), Stage 5 (5.0–5.2D), datasets, audit scripts
├── docker-compose.yml
├── render.yaml
├── .gitignore
└── README.md
```

## 18. Acknowledgements & Citations

- **PlantVillage:** Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* (`CC0`).
- **PlantDoc:** Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection.* CODS-COMAD. (`CC BY 4.0`).
- **Paddy Doctor:** Petchiammal, A., Briskline Kiruba, S., Murugan, D., & Arjunan, P. (2022). *Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease Classification and Benchmarking.* IEEE DataPort `10.21227/hz4v-af08` & Kaggle (`CC BY 4.0` / Kaggle Competition Rules).
- **Odisha Rice Samples:** Sethy, P. K., Barpanda, N. K., Rath, A. K., & Behera, S. K. (2020). *Comput. Electron. Agric.*, 175, 105527 (`10.17632/fwcj7stb8r.2`, `CC BY 4.0`).
- **Mendeley 10-Class Rice:** Hasan, M. M., Hossain, M. S., & Biswas, J. (2026). Mendeley Data `10.17632/n8jpkpfz5p.1` (`CC BY 4.0`).
- **RiceLeafBD:** Rimi, S. A., & Chowdhury, M. J. U. (2025). Mendeley Data `10.17632/kx9rx8p2mz.1` (`CC BY 4.0`).
- **RiceLeafDiseaseBD:** Munna, M. M. H. et al. (2026). Mendeley Data `10.17632/86s4jzj2m4.3` (`CC BY 4.0`).
- **Weather & Agronomic References:** Open-Meteo Historical Weather & Forecast APIs; public ICAR / TNAU extension IPM guidance pages.

## License

The source code is released under the [MIT License](LICENSE). The MIT licence covers the code only. Datasets keep their own licences, listed in [`backend/data/tomato/DATASET_NOTICE.md`](backend/data/tomato/DATASET_NOTICE.md) and [`docs/research/datasets/DATASET_LICENSE_REGISTER.md`](docs/research/datasets/DATASET_LICENSE_REGISTER.md). Trained weights derived from those datasets inherit their terms, so check them before commercial use.
