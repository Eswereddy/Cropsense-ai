# Dataset & Model License Register

| Asset | Identifier / Location | Declared License | Collection Origin Verified | Permitted Use in CropSense-XAI | Current Disposition |
|---|---|---|---|---|---|
| **PlantVillage Dataset** | PlantVillage `color/` (`backend/weights/vision.onnx` base) | `CC0` / Public domain research | Laboratory leaf backdrop (USA/academic) | Training, evaluation, ONNX weight shipping | **ACTIVE** (47-class app backbone) |
| **PlantDoc Dataset** | `PlantDoc-Dataset` (`236` official test + train) | `CC BY 4.0` | Web-scraped outdoor photos | Field fine-tuning & held-out field eval (`57.63%`) | **ACTIVE** (47-class app backbone; evaluated honestly) |
| **Synthetic Yield Generator** | `backend/ml/data_synth.py` -> `yield.joblib` | Project MIT / Apache-compatible code | Synthetic agronomic simulation (`12,600` rows) | Pipeline & SHAP demonstration only | **ACTIVE (Flagged Synthetic)** |
| **Paddy Doctor Dataset** | `paddy-disease-classification.zip` (`DEFC373E...`) | Kaggle Sec 7(A) (`CC BY 4.0`) + **Sec 7(B) non-redistribution** | Tirunelveli district, Tamil Nadu, India | Local academic RAM-only experiments (`Stages 4.1, 4.4`) | **RESEARCH ONLY** (Weight redistribution gated in Stage 5.0) |
| **Sethy et al. Rice Dataset** | Mendeley `10.17632/fwcj7stb8r.2` (`B2D5FBEF...`) | **`CC BY 4.0`** (`http://creativecommons.org/licenses/by/4.0`) | Sambalpur & Bargarh, western Odisha, India *(paper-documented; 0 GPS)* | Academic research & Track A external disease test (`683` SIFT fam; `0` Healthy) | **FROZEN IN TRACK A (`Stage 4.8`)** |
| **Mendeley 10-Class Dataset** | `10.17632/n8jpkpfz5p.1` (Stage 6A clean held-out) | **`CC BY 4.0`** *(non-scraped clean subset)* | `15` GPS Sirajganj/Rajshahi Bangladesh + `103` co-campaign Xiaomi Bangladesh | Academic research & Track B external outdoor specificity test (`118` imgs / `44` fam; `0` BLB) | **FROZEN IN TRACK B (`Stage 4.8`)** |
| **ICAR Rice & Maize Sample** | `Rice_and_Maize_Dataset.zip` (`Rice_V1_Clean`) | **UNRESOLVED** (AIKosh login required) | Unattributed India (`0` state/district/GPS) | **PROHIBITED** until AIKosh terms verified | **ON HOLD / EXCLUDED** |
| **RiceLeafBD / RiceLeafDiseaseBD** | Mendeley `kx9rx8p2mz.1` / `86s4jzj2m4.3` | **`CC BY 4.0`** | Bangladesh (Sylhet/Dhaka; Gazipur) | Future external OOD candidates (not downloaded) | **REGISTRY ONLY** |
| **ImageNet-1K Weights** | `MobileNet_V3_Small_Weights.IMAGENET1K_V1` / `timm` | `BSD-3-Clause` / `Apache-2.0` | ImageNet-1K pretraining | Initialization only (not standalone plant classifier) | **CLEARED FOR INIT** |
