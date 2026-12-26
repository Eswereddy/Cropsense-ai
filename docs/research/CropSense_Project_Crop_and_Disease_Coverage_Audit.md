# CropSense-XAI — Complete Project Crop and Disease Coverage Audit

**Project Root:** `C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai`  
**Audit Date:** 2026-12-20  
**Mode:** Strictly inspection-only (**NO** training, **NO** code/dataset/weight/manifest modifications)

---

## 1. Original Project Design (Frontend, Backend, Knowledge & Mapping)

CropSense-XAI is designed as a bimodal agricultural decision-support system with two independent branches combined via decision-level fusion (`backend/app/services/pipeline.py`, `backend/app/knowledge.py`, `backend/app/services/advice.py`, `frontend/src/components/FarmForm.jsx`):

### 1.1 Planned Crops Across Branches
- **Vision PlantVillage Core (`backend/app/services/advice.py`, `DEFAULT_CLASSES`):**
  - **14 crops/plant species**, **38 classes** (`26` diseases + `12` healthy):
    1. `Apple` (`Apple_scab`, `Black_rot`, `Cedar_apple_rust`, `healthy` — `3` diseases, `1` healthy)
    2. `Blueberry` (`healthy` — `0` diseases, `1` healthy)
    3. `Cherry_(including_sour)` (`Powdery_mildew`, `healthy` — `1` disease, `1` healthy)
    4. `Corn_(maize)` (`Cercospora_leaf_spot Gray_leaf_spot`, `Common_rust_`, `Northern_Leaf_Blight`, `healthy` — `3` diseases, `1` healthy)
    5. `Grape` (`Black_rot`, `Esca_(Black_Measles)`, `Leaf_blight_(Isariopsis_Leaf_Spot)`, `healthy` — `3` diseases, `1` healthy)
    6. `Orange` (`Haunglongbing_(Citrus_greening)` — `1` disease, **`0` healthy**)
    7. `Peach` (`Bacterial_spot`, `healthy` — `1` disease, `1` healthy)
    8. `Pepper,_bell` (`Bacterial_spot`, `healthy` — `1` disease, `1` healthy)
    9. `Potato` (`Early_blight`, `Late_blight`, `healthy` — `2` diseases, `1` healthy)
    10. `Raspberry` (`healthy` — `0` diseases, `1` healthy)
    11. `Soybean` (`healthy` — `0` diseases, `1` healthy)
    12. `Squash` (`Powdery_mildew` — `1` disease, **`0` healthy**)
    13. `Strawberry` (`Leaf_scorch`, `healthy` — `1` disease, `1` healthy)
    14. `Tomato` (`Bacterial_spot`, `Early_blight`, `Late_blight`, `Leaf_Mold`, `Septoria_leaf_spot`, `Spider_mites Two-spotted_spider_mite`, `Target_Spot`, `Tomato_Yellow_Leaf_Curl_Virus`, `Tomato_mosaic_virus`, `healthy` — `9` diseases, `1` healthy)
- **Vision Union Extension (`backend/ml/prepare_extra.py` + `build_union.py` + `backend/weights/vision_meta.json`):**
  - Added **2 experimental crops** (`9` additional classes: `8` disease/pest + `1` healthy):
    15. `Cotton` (`Aphids`, `Army_worm`, `Bacterial_blight`, `Powdery_mildew`, `Target_spot`, `healthy` — `5` disease/pest, `1` healthy)
    16. `Rice` (`Bacterial_leaf_blight`, `Blast`, `Brown_spot` — `3` diseases, **`0` healthy**; `prepare_extra.py` line 52 notes `Leaf smut` with `19` images was skipped)
  - **Total Vision Design Output Classes:** **`47` classes** across **`16` crops/species** (`34` disease/pest + `13` healthy).
- **Yield Branch Design (`backend/app/knowledge.py`, `CROP_PARAMS` & `/api/meta`):**
  - Supports **10 crops** in the structured yield UI (`FarmForm.jsx`) and synthetic yield model (`yield.joblib`): `rice`, `maize`, `cotton`, `groundnut`, `pepper`, `tomato`, `potato`, `soybean`, `grape`, `sugarcane`.
  - **`DISEASE_CROP_MAP` (`knowledge.py` lines 30–39)** maps **8 vision crop prefixes** (`Corn_(maize)`, `Tomato`, `Potato`, `Pepper,_bell`, `Grape`, `Soybean`, `Rice`, `Cotton`) to yield crops. However, `pipeline.py` (`EXPERIMENTAL_CROPS = {"Rice", "Cotton"}`, lines 199–208) blocks `Rice` and `Cotton` from feeding `disease_prob` into yield fusion or returning treatment advice (`advice = None`).
  - **`Groundnut` and `Sugarcane`** exist **only** in the structured yield branch (`0` leaf disease images/classes in the vision model, confirmed in `README.md` lines 25 and 144).
  - **Total Distinct Crop/Plant Names Referenced Across Original System (Vision + Yield):** **18** (`8` both Vision & Yield, `8` Vision-only, `2` Yield-only).
- **Auxiliary Endpoints & Knowledge Base:**
  - `backend/weights/ood.npz` (`LeafGate`): Binary logistic leaf vs. non-leaf gate outside the 47-class head.
  - `backend/app/data/guidance.json`: Extension IPM guidance passages cover **11** disease keys across 4 crops (`Corn_(maize)` [3], `Grape` [1], `Potato` [2], `Tomato` [5]). `Rice` has **0** passages in `guidance.json` (and `pipeline.py` suppresses guidance for `EXPERIMENTAL_CROPS`).

---

## 2. Actual Model Training Inventory

Across the entire workspace, there are **4 trained ML/DL artifacts** (3 shipped in `backend/weights/`, 1 separate Rice experimental PyTorch model in `backend/data/audit_workspace/`) and **1 prepared-but-untrained** experimental package (`Rice_V1_Experiment` / `Rice_V1_Experiment_Colab`):

| # | Model / Artifact | Scope | Exact Classes | Architecture | Checkpoint Location(s) | Integrated in App? |
|---:|---|---|---|---|---|---|
| 1 | **Shipped 47-Class Vision Classifier** | **16 crops** (`34` disease/pest + `13` healthy = **47 classes**) | All 47 keys in `backend/weights/vision_meta.json` (PlantVillage 38 + Cotton 6 + Rice 3) | `efficientnet_b0_timm` (`timm` EfficientNet-B0, exported to ONNX + NumPy linear head) | `backend/weights/vision.onnx` (`16,004,631 B`), `vision_head.npz` (`241,322 B`), `vision_meta.json` (`1,867 B`) | **YES** (active production classifier) |
| 2 | **Shipped Leaf / Non-Leaf Gate (`LeafGate`)** | Binary (`leaf` vs `non-leaf`) | Logistic probe (`p_leaf >= 0.44`) | Logistic Regression on pooled EfficientNet-B0 features | `backend/weights/ood.npz` (`31,948 B`) | **YES** (Tier-1 gate before diagnosis) |
| 3 | **Shipped Multimodal Yield Estimators** | **10 crops** (tabular + `disease_prob` fusion; **synthetic data only**) | `rice`, `maize`, `cotton`, `groundnut`, `pepper`, `tomato`, `potato`, `soybean`, `grape`, `sugarcane` | `XGBRegressor` (`structured` & `fused` pipelines; trained on `12,600` synthetic rows) | `backend/weights/yield.joblib` (`2,740,670 B`) | **YES** (flagged synthetic in UI) |
| 4 | **Rice V1 Experimental Classifier (Mendeley Stage 4)** | **1 crop (`Rice`)**, **4 classes** (`3` diseases + `1` healthy) | `Bacterial_Leaf_Blight`, `Leaf_Blast`, `Brown_Spot`, `Healthy` | `mobilenet_v3_small` (`IMAGENET1K_V1`, `1,521,956` params) | `backend/data/audit_workspace/Rice_V1_Mendeley_Stage4_MobileNetV3Small/best_model.pth` (`6,223,621 B`), `final_model.pth` (`6,223,871 B`) | **NO** (isolated research artifact) |
| 5 | **Rice V1 ICAR Baseline (`Rice_V1_Experiment` / `Colab`)** | `Rice` (`5` classes: BLB, Brown Spot, False Smut, Leaf Sheath Blight, Healthy) | Planned in `config.json` only | `mobilenet_v3_small` (`num_classes=5`) | **NONE** (`outputs/` & `reports/` contain only `.gitkeep`) | **NO** (**never trained**) |

### 2.1 Shipped 47-Class Vision Training Details (`backend/reports/metrics.json`)
- **Dataset split totals:** `7,818` train / `1,621` validation / `1,364` test (`10,803` union images; `build_union.py` + `train_vision.py`, `seed=0`, `7` epochs: `2` head + `5` fine-tune).
- **Performance (`vision_eval` & `field_eval`):**
  - Validation accuracy: `85.32%` (`temperature = 0.95958`, `threshold = 0.70`, `ece_before = 0.0142`, `ece_after = 0.0229`).
  - Overall test (`n = 1,364`): `88.05%` accuracy, `87.47%` macro F1, `ECE = 0.0192`.
  - PlantVillage lab test (`n = 1,042`): `94.82%` accuracy.
  - PlantDoc official real-field test (`n = 236`): **`57.63%` accuracy** (`46.19%` coverage at `0.70` -> `77.06%` accepted accuracy).
  - Cotton experimental test (`n = 33`): `90.91%` accuracy.
  - Rice experimental test (`n = 53`): `88.68%` accuracy (**no `Rice___healthy` class**, tiny GitHub subset with potential near-duplicates).
- **Note on planned vs. trained vs. dataset-only classes:**
  - `Groundnut` and `Sugarcane` are **planned in yield UI**, **never trained in vision**.
  - Mendeley's 6 extra Rice classes (`leaf_scald`, `narrow_brown_spot`, `neck_blast`, `rice_hispa`, `sheath_blight`, `tungro`), ICAR's extra Rice classes (`False_smut`, `leaf_sheath_blight`, 4 insect pests), ICAR's Maize classes (`maydis_leaf_blight`, `turcicum_leaf_blight`, `curvularia_leaf_spot`, `sorghum_downy_mildew`, 3 insect pests), and Rabbany Maize (`Bacterial_Leaf_Streak`, `Eyespot`, `Maize_Streak_Disease`) are **dataset-only locally** and have **no trained model** in this project.

---

## 3. Separate Audit of the Rice Experimental Models

There are **two distinct Rice-only experimental tracks** under `backend/data/audit_workspace/`:

### Track A — Mendeley 4-Class Rice V1 Model (**TRAINED & AUDITED**)
- **Source Dataset:** *A Rice Leaf Disease Image Dataset for Multi-Class Disease Classification* (`DOI: 10.17632/n8jpkpfz5p.1`), archive [`A Rice Leaf Disease Image Dataset for Multi-Class.zip`](backend/data/raw_downloads/A%20Rice%20Leaf%20Disease%20Image%20Dataset%20for%20Multi-Class.zip) (`6,712` total images across 10 classes).
- **4 Target Classes (`2,820` raw -> `1,199` curated `INCLUDE` images after deduplication & quality filtering in Stage 2/3):**
  1. `Bacterial_Leaf_Blight` (`785` raw -> `223` curated)
  2. `Leaf_Blast` (`521` raw -> `200` curated: `199` splits + `1` held-out)
  3. `Brown_Spot` (`761` raw -> `287` curated: `265` splits + `22` held-out)
  4. `Healthy` (`753` raw -> `489` curated: `394` splits + `95` held-out)
- **Stage 3 Splits:** `756` train / `164` validation / `161` untouched test (`1,081` dev images across `1,081` families) + **`118`** provenance-held-out images (`44` families; `15` direct Bangladesh GPS + `103` co-campaign no-GPS).
- **Model & Training Results (`Rice_V1_Mendeley_Stage4_MobileNetV3Small`):**
  - Architecture: `mobilenet_v3_small` (`MobileNet_V3_Small_Weights.IMAGENET1K_V1`, `1,521,956` params, `best_epoch = 14` of `19`, `seed = 42`).
  - Untouched Stage 3 Test (`n = 161`): **Accuracy `92.55%`** (`92.547%`), Macro F1 `91.59%`, Macro ROC-AUC `98.29%`.
  - Stage 5C Calibration (fitted on val `n = 164` only): Scalar temperature `T = 1.795764` (test ECE `0.0645 -> 0.0468`, NLL `0.3117 -> 0.2437`).
  - Stage 6A Provenance-Held-Out (`n = 118` outdoor field): **Accuracy `78.81%`**, **`Brown_Spot` recall collapsed to `9.09%` (`2 / 22`)** (`14 / 22` misclassified as `Leaf_Blast`), **`0` `Bacterial_Leaf_Blight` test support**.
  - Stage 6B Audit Verdict: **NOT READY** for outdoor diagnosis or public deployment due to strong background coupling (`Cramér's V = 0.4617` in training, `1` visual green-canopy `BLB` training image across Stage 3, and `0` AP/Telangana provenance).
- **App Integration:** **NOT integrated** into the backend/frontend application.

### Track B — ICAR 5-Class Rice V1 Package (**PREPARED ONLY, NOT TRAINED**)
- **Source Dataset:** ICAR `Rice_and_Maize_Dataset.zip` (`852` total; `250` selected Rice originals deduplicated to **`244` unique images** in `Rice_V1_Clean` -> `170` train / `37` val / `37` test in `Rice_V1_Splits`).
- **Classes (`5`):** `Bacterial_Leaf_Blight` (`46`), `Brown_Spot` (`50`), `False_Smut` (`50`), `Leaf_Sheath_Blight` (`50`), `Healthy` (`48`).
- **Status:** Preprocessing and Google Colab scripts exist (`Rice_V1_Experiment`, `Rice_V1_Experiment_Colab`), but **no training was executed** (`0` checkpoints).

---

## 4. Verified Dataset & Model Coverage Table

> **Note on Counts:** All image counts below are verified directly from local extracted folders, ZIP central directories, CSV manifests, or `metrics.json`—zero estimates.  
> *"Shipped ONNX Model"* (`efficientnet_b0_timm`, 47 classes) was trained on `7,818` train / `1,621` val / `1,364` test images downloaded dynamically via `prepare_plantvillage.py` + `prepare_extra.py` (those merged `data/union` symlinks are not present on disk locally; per-class counts in `PlantVillage-Dataset/raw/color/` and `PlantDoc-OD-meta/` reflect the locally stored raw sources).

### 4.1 Rice Datasets & Classes (Detailed)

| Crop | Disease / Class | Dataset Available Locally? | Verified Image Count | Trained? | Model(s) |
|---|---|---|---:|---|---|
| Rice | `Bacterial_Leaf_Blight` | **Yes** (`Mendeley` ZIP / `Stage3`; `ICAR` ZIP / `Rice_V1_Clean`) | `785` Mendeley raw (`223` curated Stage 3) + `50` ICAR (`46` unique `Rice_V1_Clean`) | **Yes** (2 models) | 1) Shipped 47-class `efficientnet_b0_timm` (`Rice___Bacterial_leaf_blight`, GitHub union)<br>2) Rice V1 Stage 4 `mobilenet_v3_small` (Mendeley `223`) |
| Rice | `Leaf_Blast` / `Blast` | **Yes** (`Mendeley` ZIP / `Stage3`) | `521` Mendeley raw (`200` curated: `199` splits + `1` held-out) | **Yes** (2 models) | 1) Shipped 47-class `efficientnet_b0_timm` (`Rice___Blast`, GitHub union)<br>2) Rice V1 Stage 4 `mobilenet_v3_small` (Mendeley `199` splits) |
| Rice | `Brown_Spot` | **Yes** (`Mendeley` ZIP / `Stage3`; `ICAR` ZIP / `Rice_V1_Clean`) | `761` Mendeley raw (`287` curated: `265` splits + `22` held-out) + `50` ICAR (`50` unique `Rice_V1_Clean`) | **Yes** (2 models) | 1) Shipped 47-class `efficientnet_b0_timm` (`Rice___Brown_spot`, GitHub union)<br>2) Rice V1 Stage 4 `mobilenet_v3_small` (Mendeley `265` splits) |
| Rice | `Healthy` | **Yes** (`Mendeley` ZIP / `Stage3`; `ICAR` ZIP / `Rice_V1_Clean`) | `753` Mendeley raw (`489` curated: `394` splits + `95` held-out) + `50` ICAR raw (`48` unique `Rice_V1_Clean`; `+5` nested in `ICAR_Sample`) | **Yes** (1 model only) | **Rice V1 Stage 4 `mobilenet_v3_small` ONLY** (`394` splits). **NOT in shipped 47-class model!** |
| Rice | `False_smut` | **Yes** (`ICAR` ZIP / `Rice_V1_Clean`) | `50` (`50` unique in `Rice_V1_Clean`) | **No** | Planned in `Rice_V1_Experiment_Colab` only |
| Rice | `Leaf_sheath_blight` | **Yes** (`ICAR` ZIP / `Rice_V1_Clean`) | `50` (`50` unique in `Rice_V1_Clean`) | **No** | Planned in `Rice_V1_Experiment_Colab` only |
| Rice | `Leaf_scald` | **Yes** (`Mendeley` ZIP) | `514` | **No** | Dataset-only (excluded from V1) |
| Rice | `Narrow_brown_spot` | **Yes** (`Mendeley` ZIP) | `767` | **No** | Dataset-only (excluded from V1) |
| Rice | `Neck_blast` | **Yes** (`Mendeley` ZIP) | `677` | **No** | Dataset-only (excluded from V1) |
| Rice | `Sheath_blight` (Mendeley) | **Yes** (`Mendeley` ZIP) | `608` | **No** | Dataset-only (excluded from V1) |
| Rice | `Tungro` | **Yes** (`Mendeley` ZIP) | `556` | **No** | Dataset-only (excluded from V1) |
| Rice | `Rice_hispa` (pest) | **Yes** (`Mendeley` ZIP) | `770` | **No** | Dataset-only (excluded from V1) |
| Rice | 4 ICAR Insect Pests (`Leaf_folder`, `Rice_skipper`, `White_stem_borer`, `Yellow_stem_borer`) | **Yes** (`Rice_and_Maize_Dataset.zip`) | `202` (`50 + 50 + 52 + 50`) | **No** | Dataset-only |

### 4.2 Other Crops in Shipped 47-Class Model & Local Archives

| Crop | Disease / Class | Dataset Available Locally? | Verified Image Count | Trained? | Model |
|---|---|---|---:|---|---|
| Tomato | `Bacterial_spot` | **Yes** (PV + PD meta) | `2,127` PV (+ `104` PD train / `9` PD test meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Tomato | `Early_blight` | **Yes** (PV + PD meta) | `1,000` PV (+ `81` PD train / `9` PD test meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Tomato | `Late_blight` | **Yes** (PV + PD meta) | `1,909` PV (+ `102` PD train / `10` PD test meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Tomato | `Leaf_Mold` | **Yes** (PV + PD meta) | `952` PV (+ `85` PD train / `6` PD test meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Tomato | `Septoria_leaf_spot` | **Yes** (PV + PD meta) | `1,771` PV (+ `140` PD train / `11` PD test meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Tomato | `Spider_mites Two-spotted_spider_mite` | **Yes** (PV + PD meta) | `1,676` PV (+ `2` PD train meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Tomato | `Target_Spot` | **Yes** (PV only) | `1,404` PV | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Tomato | `Tomato_Yellow_Leaf_Curl_Virus` | **Yes** (PV + PD meta) | `5,357` PV (+ `70` PD train / `6` PD test meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Tomato | `Tomato_mosaic_virus` | **Yes** (PV + PD meta) | `373` PV (+ `45` PD train / `10` PD test meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Tomato | `healthy` | **Yes** (PV + PD meta) | `1,591` PV (+ `64` PD train / `8` PD test meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Potato | `Early_blight` | **Yes** (PV + PD meta) | `1,000` PV (+ `112` PD train / `8` PD test meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Potato | `Late_blight` | **Yes** (PV + PD meta) | `1,000` PV (+ `98` PD train / `8` PD test meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Potato | `healthy` | **Yes** (PV + PD meta) | `152` PV (+ `3` PD train meta) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Corn (Maize) | `Cercospora_leaf_spot Gray_leaf_spot` | **Yes** (PV + Maize ZIP + PD meta) | `513` PV + `100` Maize RAW (`+300` aug) (+ `64` PD train / `4` PD test) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Corn (Maize) | `Common_rust_` | **Yes** (PV + Maize ZIP + PD meta) | `1,192` PV + `135` Maize RAW (`+405` aug) (+ `106` PD train / `10` PD test) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Corn (Maize) | `Northern_Leaf_Blight` / `Turcicum` | **Yes** (PV + ICAR `02_turcicum` + Maize ZIP `Corn Leaf Blight` + PD meta) | `985` PV + `50` ICAR + `220` Maize RAW (`+660` aug) (+ `181` PD train / `12` PD test) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Corn (Maize) | `healthy` | **Yes** (PV + ICAR + Maize ZIP) | `1,162` PV + `50` ICAR (`+5` nested) + `114` Maize RAW (`+342` aug) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Corn (Maize) | Dataset-only Maize diseases/pests (`Maydis LB`, `Curvularia`, `Downy Mildew`, `Bacterial Leaf Streak`, `Eyespot`, `Maize Streak`, 3 ICAR pests) | **Yes** (`ICAR` + `Maize ZIP`) | `150` ICAR diseases + `150` ICAR pests + `425` Maize RAW (`+1,275` aug) | **No** | Dataset-only |
| Cotton | `Aphids`, `Army_worm`, `Bacterial_blight`, `Powdery_mildew`, `Target_spot`, `healthy` (6 classes) | **No** locally (fetched via `prepare_extra.py` during build) | `0` local (`33` test images reported in `metrics.json`) | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Apple | `Apple_scab`, `Black_rot`, `Cedar_apple_rust`, `healthy` (4 classes) | **PD meta only** (PV folder absent locally) | `244` PD train / `29` PD test meta | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Grape | `Black_rot`, `Esca_(Black_Measles)`, `Leaf_blight_(Isariopsis_Leaf_Spot)`, `healthy` (4 classes) | **PD meta only** (2 classes) | `113` PD train / `20` PD test meta | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Cherry | `Powdery_mildew`, `healthy` (2 classes) | **PD meta only** (`healthy`) | `47` PD train / `10` PD test meta | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Peach | `Bacterial_spot`, `healthy` (2 classes) | **PD meta only** (`healthy`) | `103` PD train / `9` PD test meta | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Pepper, bell | `Bacterial_spot`, `healthy` (2 classes) | **PD meta only** | `115` PD train / `17` PD test meta | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Strawberry | `Leaf_scorch`, `healthy` (2 classes) | **PD meta only** (`healthy`) | `88` PD train / `8` PD test meta | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Orange | `Haunglongbing_(Citrus_greening)` (1 class, no healthy) | **No** locally (PV GitHub fetch during build) | `0` local | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Squash | `Powdery_mildew` (1 class, no healthy) | **PD meta only** | `125` PD train / `6` PD test meta | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Blueberry / Raspberry / Soybean | `healthy` only (1 class each, 0 diseases) | **PD meta only** | `275` PD train / `26` PD test meta | **Yes** | Shipped 47-class `efficientnet_b0_timm` |
| Groundnut & Sugarcane | None (0 disease/healthy vision classes) | **No** (yield-form entries only) | `0` | **No** (vision) / **Yes** (synthetic yield only) | `yield.joblib` only |

**Unmapped Local Archives & Tabular Data in `backend/data/raw_downloads/`:**
- `EB.zip`: `4,803` images (`EB/early-blight (*)`, crop unspecified in archive folders) — **not trained**.
- `Healthy.zip`: `4,600` images (`Healthy/healthy-leaf (*)`, crop unspecified in archive folders) — **not trained**.
- `LB.zip`: `6,116` images (`LB/late-blight (*)`, crop unspecified in archive folders) — **not trained**.
- `taiwan.7z`: `48,008,752 B` (`.7z` archive, unextracted) — **not trained**.
- `yield_check/des_crop_season_summary.json`: DES Indian district yield records (`Rice`: `25,105` obs, `Maize`: `24,000` obs, `Potato`: `12,343` obs) — **not trained** (`yield.joblib` uses `12,600` synthetic rows).

---

## 5. Final Comparison Summary

| Metric | Exact Verified Count / Detail |
|---|---|
| **Original Planned Crop Count** | **16 crops/species** in the vision taxonomy (`14` PlantVillage + `2` extra: Cotton, Rice), **10 crops** in structured yield (`8` overlapping + `2` yield-only: Groundnut, Sugarcane) = **18 total distinct crops** referenced across the system |
| **Original Planned Disease-Class Count (Vision)** | **34 disease/pest classes** (`26` PlantVillage + `5` Cotton + `3` Rice) + **`13` healthy classes** = **`47` total classes** (`advice.py` PlantVillage-only default is `38` classes = `26` diseases + `12` healthy) |
| **Actual Trained Crop Count (Vision)** | **16 crops** in shipped ONNX model (`backend/weights/vision.onnx`); **1 crop (`Rice`)** in the separate Rice V1 Stage 4 PyTorch model |
| **Actual Trained Disease-Class Count (Vision)** | **34 diseases/pests** in shipped 47-class model; **3 diseases** in separate Rice V1 Stage 4 model (`Bacterial_Leaf_Blight`, `Leaf_Blast`, `Brown_Spot`) |
| **Total Trained Output Classes (incl. Healthy)** | **47 classes** (`34` disease + `13` healthy) in shipped ONNX model; **4 classes** (`3` disease + `1` healthy) in separate Rice V1 Stage 4 model |
| **Number of Separate Trained Models** | **4 trained artifacts:** (1) `vision.onnx`+`vision_head.npz` (47-class vision), (2) `ood.npz` (binary LeafGate), (3) `yield.joblib` (`structured` + `fused` synthetic XGBoost regressors), (4) `Rice_V1_Mendeley_Stage4_MobileNetV3Small/best_model.pth` (4-class Rice V1 MobileNetV3-Small) |
| **Current Application-Supported Classes** | **47 vision classes** live in `/api/predict` & `/api/meta`, where **14 non-experimental PlantVillage crops (`38` classes)** return general IPM advice (**4 crops / 11 keys** also return cited passages in `guidance.json`), and **`9` classes** (`6` Cotton + `3` Rice) are gated by `EXPERIMENTAL_CROPS` (`advice=None`, no yield fusion); **`10` yield crops** on synthetic `yield.joblib` |

---

## 6. Assessment of Refocusing Scope to Single Crop (Rice: 3 Diseases + 1 Healthy)

**Proposed Target Scope:** `1` crop (**Rice**), **`3` diseases** + **`1` Healthy class** (`4` classes total).

### Can the Project Be Refocused Without Damaging the Original Model or App?
**Yes — cleanly and safely**, provided the switch is done via configuration/branch isolation rather than overwriting the existing artifacts:

1. **Preserving the Original 47-Class Application & All Stages:**
   - The shipped 47-class artifacts (`backend/weights/vision.onnx`, `vision_head.npz`, `vision_meta.json`, `ood.npz`, `yield.joblib`) and all `Rice_V1_*` stages (`Clean`, `Splits`, `Mendeley_Stage3`–`Stage6B`) remain completely intact if any future Rice-only runtime uses a separate weights directory (controlled via `CROPSENSE_WEIGHTS_DIR` or a dedicated model-profile config in `backend/app/config.py`) or a separate research branch/deployment profile.
2. **Existing Codebase Readiness for Rice:**
   - `backend/app/knowledge.py` already defines `CROP_PARAMS["rice"]`, `DISEASE_CROP_MAP["Rice"] = "rice"`, and `MSP_2026_27["rice"] = 2441`.
   - `backend/app/services/advice.py` already has English + Telugu labels for `Rice___Bacterial_leaf_blight`, `Rice___Blast`, `Rice___Brown_spot`, and `healthy`.
   - Genuine Indian district-level yield records for **Rice** (`25,105` observations, `35` states, `729` districts, `1997–2023`) are already verified locally in `backend/data/raw_downloads/yield_check/des_crop_season_summary.json` (while `Maize` and `Potato` also exist, and Tomato lacked district DES data).
3. **What Must Be Fixed Before Any App Integration (Critical Scientific Gate):**
   - **Option 1 (`Bacterial_Leaf_Blight`, `Leaf_Blast`, `Brown_Spot`, `Healthy`):** Matches the Mendeley 4-class taxonomy (`1,199` curated images) and aligns closely with the 3 Rice diseases already named in `advice.py` (`Rice___Bacterial_leaf_blight`, `Rice___Blast`, `Rice___Brown_spot`, plus adding `Rice___healthy`). **However**, Stage 6A/6B proved the current Stage 4 `best_model.pth` is **NOT ready for outdoor deployment** (`9.09%` outdoor `Brown_Spot` recall, `1` visual green-canopy `BLB` training image across Stage 3, `0` outdoor `BLB` test images, and `0` Andhra Pradesh / Telangana field images).
   - **Option 2 (`Bacterial_Leaf_Blight`, `Brown_Spot` + `False_Smut` or `Leaf_Sheath_Blight`, + `Healthy`):** Uses ICAR `Rice_V1_Clean` (`244` unique images), which can supplement `Bacterial_Leaf_Blight` (`+46`), `Brown_Spot` (`+50`), and `Healthy` (`+48`), but ICAR does **not** include `Leaf_Blast`, and `50` images/class alone is too small for production field generalization without further collection.
   - **Supporting Gaps to Address When Refocusing:** Add `Rice` disease passages to `backend/app/data/guidance.json` (currently `0` Rice passages), retrain/re-fit `LeafGate` (`ood.npz`) if switching backbones from `efficientnet_b0_timm` to `mobilenet_v3_small` (since `ood.npz` depends on the backbone's pooled feature dimension), and gate UI crop selectors cleanly so `EXPERIMENTAL_CROPS` is lifted **only** after passing an independent multi-farm AP/Telangana outdoor test set.

---

## 7. Conclusion

CropSense-XAI currently operates with a **47-class multi-crop ONNX vision model (`efficientnet_b0_timm`)** across **16 crops** (`34` diseases + `13` healthy, where `Rice` has `3` experimental diseases and **no `Healthy` class**) paired with a **10-crop synthetic XGBoost yield model**. Separately, the **Rice V1 research track** has already produced a **4-class `mobilenet_v3_small` checkpoint** (`Bacterial_Leaf_Blight`, `Leaf_Blast`, `Brown_Spot`, `Healthy`) trained on `1,081` curated Mendeley images (`92.55%` internal test accuracy), while its 5-class ICAR counterpart (`244` images) remains un-trained. Rigorous Stage 6A/6B auditing confirmed that the 4-class Rice V1 checkpoint suffers from severe studio-vs-field domain shift (`9.09%` `Brown_Spot` field recall) and lacks outdoor `BLB` and regional AP/Telangana coverage. Refocusing future research onto **one crop (Rice: 3 diseases + 1 Healthy)** is **architecturally feasible without disturbing the original 47-class model or application**, but requires genuine multi-farm outdoor Rice data collection before replacing the production inference pipeline.
