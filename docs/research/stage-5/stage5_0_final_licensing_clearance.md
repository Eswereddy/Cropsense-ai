# Stage 5.0 — Final Licensing & Weight-Distribution Clearance Report

**Audit Date:** `2026-12-22`  
**Stage 5.0 Verdict:** **`PARTIALLY CLEARED — PADDY DOCTOR WEIGHT DISTRIBUTION & PUBLIC RELEASE REMAINS RESTRICTED (`Sec 7(B)`)`**

---

## 1. Per-Dataset & Per-Weight Licensing Matrix

| Dataset / Weight Asset | Source / DOI | Verified License Terms | Academic Training | Research Eval | Checkpoint Retention | Checkpoint Distribution | Commercial Deployment | Public Repo Distribution | Final Disposition |
|---|---|---|---|---|---|---|---|---|---|
| **Paddy Doctor Competition Archive** | Kaggle `paddy-disease-classification.zip` (`DEFC373E...`; Tirunelveli, TN) | **Kaggle Competition Rules Sec 7(A) + 7(B)** (`CC BY 4.0` in 7(A); **Competition Rules prevail in conflict**) | **Permitted** (`Sec 7(A)`) | **Permitted** (`Sec 7(A)`) | **Restricted / Cautioned** (RAM-only used in `4.1`/`4.4`) | **RESTRICTED / UNRESOLVED** (`Sec 7(B)` prohibits making data/derivatives available outside rules without permission) | **RESTRICTED** without IEEE DataPort `CC BY 4.0` provenance / sponsor consent | **PROHIBITED** without written permission | Do **not** distribute derived checkpoints from Kaggle ZIP |
| **Paddy Doctor Official IEEE DataPort** | `10.21227/hz4v-af08` (`paddydoc.github.io`) | Open-Access paper (`CC BY 4.0` noted; IEEE DataPort login required to fetch directly) | Conditional on IEEE download | Conditional on IEEE download | Conditional on IEEE download | Conditional on direct IEEE `CC BY 4.0` verification | Conditional on IEEE terms | Verify IEEE download terms directly first | Not downloaded locally (`local file = Kaggle ZIP`) |
| **Sethy et al. Rice Leaf Disease Samples** | Mendeley `10.17632/fwcj7stb8r.2` (`B2D5FBEF...`; Sambalpur/Bargarh, Odisha) | **`CC BY 4.0`** (`http://creativecommons.org/licenses/by/4.0`) verified on Mendeley API | **Permitted** (attribution required) | **Permitted** | **Permitted** | **Permitted** (with attribution & change notice) | **Permitted** (`CC BY 4.0`) | **Permitted** (with attribution) | **CLEARED** (Track A disease external set; `0` Healthy) |
| **Mendeley 10-Class Rice Dataset (Cleaned Stage 3/6A)** | `10.17632/n8jpkpfz5p.1` (`2059 MB` ZIP; Bangladesh) | **`CC BY 4.0`** *(3 web-scraped BLB excluded in Stage 2)* | **Permitted** | **Permitted** | **Permitted** | **Permitted** (attribution required) | **Permitted** (`CC BY 4.0`) | **Permitted** | **CLEARED** (`Stage 6A` Track B `118` outdoor imgs; lacks `BLB`) |
| **ICAR Rice & Maize Sample (`Rice_V1_Clean`)** | AIKosh / `Rice_and_Maize_Dataset.zip` (`970 MB`) | **UNRESOLVED** (login-gated AIKosh portal; `0` bundled license files) | **UNRESOLVED (HOLD)** | **UNRESOLVED (HOLD)** | **PROHIBITED** | **PROHIBITED** | **PROHIBITED** | **PROHIBITED** | **ON HOLD / EXCLUDED** (`0` Blast as well) |
| **`Project-AgML/rice_leaf_disease_classification_bd`** | HuggingFace / `eimran/IoT-RiceMobileNet` (`PLOS ONE e0356383`) | Claims `CC BY 4.0` (README restricts to *"research and academic use under CC BY 4.0"*) | **DISQUALIFIED** *(forged provenance)* | **DISQUALIFIED** | **PROHIBITED** | **PROHIBITED** | **PROHIBITED** | **PROHIBITED** | **REJECTED**: Stage 5.1 forensic audit proved it republishes resized `480×640` Paddy Doctor (`236` SIFT hits) & Sethy (`36` SIFT hits) |
| **PlantVillage + PlantDoc (`vision.onnx` Shipping App)** | PlantVillage (`CC0`) + PlantDoc (`CC BY 4.0`) | `CC0` / `CC BY 4.0` | **Permitted** | **Permitted** | **Permitted** | **Permitted** | **Permitted** (`PlantVillage` + `PlantDoc`) | **Permitted** | **CLEARED & ACTIVE** (`backend/weights/vision.onnx`) |
| **Pretrained `MobileNetV3-Small` / `EfficientNet-B0`** | `torchvision` (`BSD-3-Clause`) / `timm` (`Apache-2.0`) | Open-source library + ImageNet-1K pretrained weights | **Permitted** | **Permitted** | **Permitted** | **Permitted** | **Permitted** (ImageNet raw-photo rule excludes learned weights) | **Permitted** | **CLEARED FOR INITIALIZATION** |

---

## 2. Stage 5.0 Summary Decision
- Academic training & evaluation were legally executed in **RAM-only mode** (`Stage 4.1`, `Stage 4.4`), while **public distribution, checkpoint retention for release, and production app integration of Paddy Doctor-derived weights remain stopped under Kaggle Section 7(B)** until written permission or direct `CC BY 4.0` source clearance is obtained.
- No alternative `CC BY 4.0` candidate currently satisfies compatible 4-class outdoor training requirements (`AgML_BD` caught laundering Paddy Doctor & Sethy; `Mendeley 10-Class` dev is `76.04%` studio; `Sethy et al.` has `0` Healthy).
