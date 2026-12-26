# CropSense-XAI — Stage 5.2A: Model Recovery and External Evaluation Final Report

**Output Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2A_Model_Recovery\`  
**Execution Date:** `2026-12-22`  
**Model Under Investigation:** 4-Class Paddy Doctor `MobileNetV3-Small` (`EXP-4.3-P1`, Stage 4.4)

---

## Executive Summary

1. **Model Recovery Status:** **NOT RECOVERABLE** — `0` live Python training processes, `0` RAM-resident states, and `0` persistent Stage 4.1 or Stage 4.4 checkpoints exist on disk.
2. **Controlled Retrain Executed (`EXP-4.3-P1`, Local CPU RAM-Only):** Under Kaggle Competition Rules **Section 7(A)** local academic training permission and **Stage 3.2B** RAM-only compliance, `EXP-4.3-P1` was deterministically retrained (`seed = 42`, `3,379` train / `748` val, `756`-image test split **strictly sealed**) and reproduced **Stage 4.4 Epoch `24 / 30`** identically (`val_accuracy = 0.91043`, `val_macro_f1 = 0.89031`, `val_macro_roc_auc_ovr = 0.97406`, `5.8523 MB` state dict).
3. **Same-Session External Evaluation (`Stage 4.8` [`frozen_external_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/frozen_external_manifest.csv)):**
   - **Track A (`Sethy et al.`, Odisha, `n = 683` `300×300` disease crops, `0` Healthy GT):** Overall accuracy **`29.14%`** (`199 / 683`), present 3-class macro-F1 **`0.21689`** (`BLB` recall collapsed to **`1.04%`**, `1 / 96`; `mean_confidence_error = 0.65606` > `mean_confidence_correct = 0.59203`).
   - **Track B (`Mendeley Stage 6A`, Bangladesh outdoor scenes, `n = 118` / `44` families, `0` BLB GT):** Overall accuracy **`51.69%`** (`61 / 118`), present 3-class macro-F1 **`0.36281`**, `Healthy` specificity **`56.84%`** (`54 / 95` images; `41 / 95` false disease alarms; `13 / 32` families all-correct).
4. **ONNX Export & Production Status:** **`BLOCKED`** — legally gated by Kaggle Rules Section 7(B) / Stage 3.2B unresolved persistent weight retention (`Unclear; clarification required`), technically blocked on this Windows host by WDAC (`onnx_cpp2py_export.pyd` is `NotSigned`), and scientifically disqualified from production integration by severe cross-domain drop (`29.14%–51.69%`). **`0` persistent weights written to disk; existing 47-class production model untouched.**

---

## 1. Model Recovery Status

| Inspection Target | Observed Result | Notes |
|---|---|---|
| Live Python Processes (`Get-Process python*`) | **`0`** running | Prior Stage 4.4 CPU run exited cleanly and released `767.92 MB` peak working set. |
| Stage 4.4 Output Directory (`CropSense_Rice_Stage4_4_EXP_4_3_P1_Training\`) | **`0`** `.pt/.pth/.onnx/.ckpt/.safetensors/.bin` files | Confirmed by Stage 4.4 [`weight_retention_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_4_EXP_4_3_P1_Training/weight_retention_report.md) (`snapshot_ram_mb_after_release = 0.0`, `temp_cache_removed = true`). |
| Stage 4.1 Output Directory (`CropSense_Rice_Stage4_1_Baseline_Training\`) | **`0`** weight files | Also executed RAM-only. |
| Temp Caches (`$env:TEMP`) | `cropsense_test_*` dirs only; no Stage 4.4 checkpoint | Temporary `IMAGENET1K_V1` `TORCH_HOME` cache deleted after RAM load. |
| Workspace `backend\weights\` | Production 47-class `vision.onnx`, `vision_head.npz`, `vision_meta.json`, `ood.npz`, `yield.joblib` | Preserved untouched; different model (`efficientnet_b0_timm`). |
| `Rice_V1_Mendeley_Stage4_MobileNetV3Small\` | `best_model.pth`, `final_model.pth` | Earlier Mendeley V1 studio+field experiment — non-substitutable (`Stage 4.9`). |

---

## 2. Checkpoint Availability

- **Authorized Stage 4.4 Paddy Doctor `MobileNetV3-Small` persistent checkpoint:** **`0` available** (both pre-Stage 5.2A and post-Stage 5.2A, per mandatory Section 7(B) non-persistence rules).
- Existing production `EfficientNet-B0` (`vision.onnx`) and earlier Mendeley V1 (`best_model.pth`) checkpoints remain untouched and non-substitutable.

---

## 3. Whether Retraining Was Necessary

- **YES.** Because Stage 4.4 retained Epoch `24` weights strictly in RAM during its `2026-12-22` session and released them upon process termination, performing external evaluation on Stage 4.8's [`frozen_external_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/frozen_external_manifest.csv) required a controlled same-session retrain using [`stage5_2A_retrain_and_eval.py`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/stage5_2A_retrain_and_eval.py).
- **Exact Reproduction of Stage 4.4 (`EXP-4.3-P1`, `73.67 min` CPU run):**
  - Manifest & Config Integrity: Stage 2.7 manifest SHA-256 `D29BF9E8A2107B794A3209378593744732CA175DA03968ECD33D6218E03589C5`, Stage 4.3 config SHA-256 `F94B747A456A786DD396B57B7F64B7E8E0D09594544671D50F28C2C7EF79BB56` verified.
  - Pretrained Init: `MobileNet_V3_Small_Weights.IMAGENET1K_V1` downloaded into isolated temp `TORCH_HOME`, SHA-256 `047DCFF4ADDEF86EA5BC2EFF13C9614DC11F47AB1160D0A71A25E7DB994F4E1F` verified (`10,306,551` B), temp cache removed immediately (`temp_cache_removed = true`), `classifier_dropout_p = 0.35`, `trainable_params = 1,521,956`.
  - Split Isolation: `train = 3,379`, `validation = 748`, `test = 756` **STRICTLY SEALED (`pd_test_images_accessed = 0`)**.
  - **In-Domain Validation Reproduction (`Best Epoch 24 / 30`):** `val_accuracy = 0.91043`, `val_macro_f1 = 0.89031`, `val_loss = 0.499191`, `val_macro_roc_auc_ovr = 0.97406` (`BLB F1 = 0.82353`, `blast F1 = 0.92075`, `brown_spot F1 = 0.88000`, `normal F1 = 0.93694`) — matching Stage 4.4's published values to the fifth decimal place ([`training_history.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/training_history.csv), [`validation_predictions.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/validation_predictions.csv)).
  - RAM Cleanup: Best `5.8523 MB` state dict released cleanly before process exit; **`persistent_weight_files_created = 0`**.

---

## 4. Dataset and Weight-Retention Permission Status

Per verified Stage 2.2 ([`stage2_2_decision_matrix.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/stage2_2_decision_matrix.md)) and Stage 3.2B ([`licensing_permission_matrix.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage3_2B_Execution_Assessment/licensing_permission_matrix.md)):

| Activity / Artifact | Status | Controlling Rules | Applied Action in Stage 5.2A |
|---|---|---|---|
| Local academic training (`secured PC`) | **`Explicitly permitted`** | Kaggle Sec 7(A), 7(B), CC BY 4.0 | Retrained locally on CPU (`seed=42`). |
| In-memory single-session evaluation | **Safe / Compliant** | Sec 7(A)/(B), Stage 3.2B Item #2 | Held `5.8523 MB` weights in RAM only; evaluated Track A + Track B; freed on exit. |
| External evaluation datasets (`Sethy et al.` + `Mendeley 6A`) | **`CC BY 4.0` Open** | `10.17632/fwcj7stb8r.2`, `10.17632/n8jpkpfz5p.1` | Evaluated strictly as separate non-pooled tracks (`pooled_4class_eligible = False`). |
| Persistent local checkpoint retention (`.pth` / `.onnx`) | **`Unclear; clarification required`** | Kaggle Sec 7(A) precedence, Sec 7(B) | **`0` persistent weights saved.** |
| Colab / Google Drive upload | **`Unclear; clarification required`** | Kaggle Sec 7(B) | **`0` cloud uploads.** |
| Production app integration & raw image release | **`Restricted`** | Sec 7(B), Stage 3.2B Item #8 | **`0` production or Git changes.** |

---

## 5. External Evaluation Results (`Stage 4.8` Two-Track Evaluation)

Evaluated in the same execution session using restored Epoch `24` RAM weights on [`frozen_external_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/frozen_external_manifest.csv) (`SHA-256: B7D287209AB61320FCC42533E5E9C0A32BD30C5CAD0C67BF4FB2A746E49433EB`, `801` total rows, tracks **never pooled**).

### 5A. Track A — `Sethy et al.` Odisha Disease 3-Class (`10.17632/fwcj7stb8r.2`, `n = 683` Families, `300×300` Cropped Tiles, `0%` Letterbox, `0` Healthy GT)

- **Overall 4-Class Head Accuracy:** **`0.29136` (`199 / 683`)** | **Errors:** `484 / 683`
- **Present 3-Class Macro Precision / Recall / F1:** **`0.37899` / `0.24546` / `0.21689`** *(Note: `normal` support = `0`, so `normal` recall/F1 are N/A)*
- **False `normal` Predictions on Diseased Leaves:** **`23 / 683` (`3.37%`)**
- **3-Disease Restricted `argmax` Diagnostics (`[BLB, blast, brown_spot]`):** Accuracy = `0.30893`, Macro-F1 = `0.24222`; Conditional accuracy when non-normal predicted (`n = 660`) = `0.30152`.
- **Confidence Calibration Signal:** `mean_confidence = 0.63741`, `mean_margin = 0.40305`, **`mean_confidence_error (0.65606) > mean_confidence_correct (0.59203)`** (overconfident under domain shift).

**Track A Confusion Matrix (`rows = true`, `cols = pred` — [`track_a_confusion_matrix.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/track_a_confusion_matrix.csv)):**

| True \ Predicted | `BLB` | `blast` | `brown_spot` | `normal` | Support | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bacterial_leaf_blight` | **1** | 26 | 60 | 9 | 96 | 0.50000 | **0.01042** | **0.02041** |
| `blast` | 1 | **80** | 98 | 6 | 185 | 0.20942 | 0.43243 | 0.28219 |
| `brown_spot` | 0 | 276 | **118** | 8 | 402 | 0.42754 | 0.29353 | 0.34808 |
| `normal` | 0 | 0 | 0 | 0 | 0 | 0.00000 *(23 FP)* | N/A | N/A |

### 5B. Track B — `Mendeley Stage 6A` Bangladesh Outdoor (`10.17632/n8jpkpfz5p.1`, `n = 118` Images / `44` Families, `~30.63%` Healthy Letterbox, `0` BLB GT)

- **Overall 4-Class Head Accuracy:** **`0.51695` (`61 / 118`)** | **Errors:** `57 / 118`
- **Present 3-Class Macro Precision / Recall / F1:** **`0.47311` / `0.29553` / `0.36281`**
- **Family-Clustered Accuracy (`n = 44` families):** `15 / 44` (`34.09%`) all-correct; `25 / 44` majority-correct.
- **`Healthy` (`normal`) Specificity (`n = 95` images / `32` families):** **`56.84%` (`54 / 95`)**; **`41 / 95` (`43.16%`) false disease alarms** (`20` predicted `blast`, `12` `BLB`, `9` `brown_spot`); Healthy family accuracy: `13 / 32` all-correct, `22 / 32` majority-correct (`precision = 0.98182`, `F1 = 0.72000`).
- **Confidence Statistics:** `mean_confidence = 0.62050`, `mean_confidence_correct = 0.64926`, `mean_confidence_error = 0.58973`, `mean_margin = 0.41349`.

**Track B Confusion Matrix (`rows = true`, `cols = pred` — [`track_b_confusion_matrix.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/track_b_confusion_matrix.csv)):**

| True \ Predicted | `BLB` | `blast` | `brown_spot` | `normal` | Support | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bacterial_leaf_blight` | 0 | 0 | 0 | 0 | 0 | 0.00000 *(22 FP)* | N/A | N/A |
| `blast` | 1 | **0** | 0 | 0 | 1 | 0.00000 | 0.00000 | 0.00000 |
| `brown_spot` | 9 | 5 | **7** | 1 | 22 | 0.43750 | 0.31818 | 0.36842 |
| `normal` | 12 | 20 | 9 | **54** | 95 | 0.98182 | **0.56842** | 0.72000 |

### 5C. Provenance & Domain Shift Diagnosis

- **Paddy Doctor vs. Track A vs. Track B Gap:** Although `EXP-4.3-P1` achieved `91.04%` validation accuracy (`0.89031` macro-F1) on Tamil Nadu Paddy Doctor images, single-source training did not transfer cleanly to zoomed Odisha `300×300` disease crops (`29.14%` accuracy; `BLB` recall `1.04%`; severe `blast <-> brown_spot` confusion) or Bangladesh outdoor smartphone fields (`56.84%` healthy specificity; `43.16%` false disease rate).
- **Root Physical Causes Confirmed:** Square `300×300` tight lesion crops (`0%` neutral letterbox fill) vs. full-clump `1080×1440` Paddy Doctor photos (`~30%` letterbox fill), plus camera/lighting/variety/geographical differences (Tamil Nadu vs. Odisha vs. Bangladesh), create strong shortcut and scale mismatch.

---

## 6. ONNX Export Readiness

**Status:** **`NOT READY / BLOCKED`** (by two independent gates + scientific deployment disqualification):

1. **Governance / Licensing Gate (`BLOCKED`):** Persisting `.pth` or exporting `.onnx` checkpoints trained on Paddy Doctor Kaggle Competition Data remains **`Unclear; clarification required`** under **Section 7(B)** / Stage 3.2B, and production app integration remains **`Restricted / Not applicable`**.
2. **Verified Host WDAC Block (`BLOCKED`):** Running `import onnx` inside `CropSense_XAI_TestEnv\.venv` fails directly with:
   `ImportError: DLL load failed while importing onnx_cpp2py_export: An Application Control policy has blocked this file.` (`Get-AuthenticodeSignature` status on `onnx_cpp2py_export.pyd`: `NotSigned`). While `backend\.venv` has Microsoft-signed `onnxruntime_pybind11_state.pyd` for running pre-exported ONNX inference, this Windows host blocks PyTorch-to-ONNX `onnx` serialization.
3. **Scientific Readiness:** Even after licensing/WDAC clearance, the `29.14%` Track A / `56.84%` Track B specificity model must **not** replace or supersede the existing 47-class production model before multi-domain remediation.

---

## 7. Exact Blockers and Next Stage

### Exact Blockers
1. **Unresolved Dataset/Weight Retention Clearance:** Sponsor response to [`sponsor_clarification_email.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/sponsor_clarification_email.md) (or direct `IEEE DataPort 10.21227/hz4v-af08` audit) is still pending before any persistent `.pth` or `.onnx` file may be saved or integrated.
2. **Severe Cross-Domain Generalization Failure:** Single-source Paddy Doctor training leaves `BLB` recall on Odisha crops at `1.04%` (`1/96`), `blast <-> brown_spot` heavily entangled, and Bangladesh outdoor healthy specificity at `56.84%` (`54/95`).
3. **Regional Field Data Gap:** Zero verified open-licensed outdoor `Healthy` or multi-class field images exist from **Andhra Pradesh or Telangana** (`Stage 4.8`), and host WDAC blocks unsigned `onnx_cpp2py_export.pyd`.

### Recommended Next Stage (`Stage 5.2B — Licensing Resolution & Multi-Domain Generalization Design`)
1. **Keep the `756`-image Paddy Doctor `test` split strictly sealed** (do not burn the final test set on a weak single-source baseline) and keep production `backend\weights\` untouched.
2. **Resolve governance first:** Send/confirm sponsor clarification or switch primary open source license verification via IEEE DataPort `10.21227/hz4v-af08`.
3. **Train only after multi-domain redesign:** Expand training with clean, deduplicated, non-studio `CC BY 4.0` outdoor datasets covering multi-scale crops (RandomResizedCrop / multi-zoom lesion-to-clump views) plus regional field validation data from Andhra Pradesh / Telangana, and only then run final test evaluation, probability calibration, and clean signed/Linux ONNX export.

---

## 8. Deliverables Created (`C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2A_Model_Recovery\`)

1. [`stage5_2A_retrain_and_eval.py`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/stage5_2A_retrain_and_eval.py) — Reproducible RAM-only `EXP-4.3-P1` runner + same-session Track A/B evaluation.
2. [`training_history.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/training_history.csv) — Epoch `1–30` train/val curves reproducing Stage 4.4 identically.
3. [`validation_predictions.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/validation_predictions.csv) — Re-verified `n = 748` Epoch `24` Paddy Doctor validation predictions.
4. [`track_a_predictions.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/track_a_predictions.csv), [`track_a_confusion_matrix.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/track_a_confusion_matrix.csv), [`track_a_classification_report.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/track_a_classification_report.csv)
5. [`track_b_predictions.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/track_b_predictions.csv), [`track_b_confusion_matrix.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/track_b_confusion_matrix.csv), [`track_b_classification_report.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/track_b_classification_report.csv)
6. [`external_evaluation_summary.json`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/external_evaluation_summary.json) — Machine-readable summary verifying `persistent_weight_files_created = 0` and `pd_test_images_accessed = 0`.
7. [`stage5_2A_final_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/stage5_2A_final_report.md) — This complete Stage 5.2A report.
