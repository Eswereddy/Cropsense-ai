# Stage 4.2 — Independent Metric Verification Report

**Source Verified:** [`test_predictions.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_1_Baseline_Training/test_predictions.csv) (`756` rows)  
**Comparison Targets:** [`classification_report.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_1_Baseline_Training/classification_report.csv), [`confusion_matrix.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_1_Baseline_Training/confusion_matrix.csv), [`training_summary.json`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_1_Baseline_Training/training_summary.json)  
**Full Comparison Table:** [`metric_recalculation.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/metric_recalculation.csv)  
**Method:** Pure Python stdlib + NumPy recomputation (`argmax(probs)` verified identical to `pred_label` for all `756` rows; Windows Application Control remains unmodified).

---

## 1. Summary Metrics Comparison (`n = 756`: `673` Correct, `83` Incorrect)

| Metric | Recomputed Exact | Recomputed (5 dp) | Reported (CSV & JSON) | Abs Diff | Match Status |
|---|---:|---:|---:|---:|---|
| **Test Accuracy** | `0.89021164` | `0.89021` | `0.89021` | `0.00000` | **EXACT MATCH** |
| **Macro Precision** | `0.85542327` | `0.85542` | `0.85542` | `0.00000` | **EXACT MATCH** |
| **Macro Recall** | `0.86556319` | `0.86556` | `0.86556` | `0.00000` | **EXACT MATCH** |
| **Macro F1** | `0.85994267` | `0.85994` | `0.85994` | `0.00000` | **EXACT MATCH** |
| **Weighted Precision** | `0.89140154` | `0.89140` | `0.89140` | `0.00000` | **EXACT MATCH** |
| **Weighted Recall** | `0.89021164` | `0.89021` | `0.89021` | `0.00000` | **EXACT MATCH** |
| **Weighted F1** | `0.89018420` | `0.89018` | `0.89018` | `0.00000` | **EXACT MATCH** |
| **Macro OvR ROC-AUC** | `0.96871113` | `0.96871` | `0.96873` | **`0.00002`** | **ROUNDING DIFF** |

---

## 2. Per-Class Metrics & Confusion Matrix Verification

| Class | Support | Precision (Recomp / Rep) | Recall (Recomp / Rep) | F1 (Recomp / Rep) | OvR AUC (Recomp / Rep) | Abs Diff (`P/R/F1` ; `AUC`) |
|---|---:|---|---|---|---|---|
| `bacterial_leaf_blight` | `75` | `0.69620` / `0.6962` | `0.73333` / `0.73333` | `0.71429` / `0.71429` | `0.92989` / `0.92993` | `0.00000` ; **`0.00004`** |
| `blast` | `276` | `0.91440` / `0.9144` | `0.85145` / `0.85145` | `0.88180` / `0.8818` | `0.96525` / `0.96529` | `0.00000` ; **`0.00004`** |
| `brown_spot` | `142` | `0.88435` / `0.88435` | `0.91549` / `0.91549` | `0.89965` / `0.89965` | `0.99050` / `0.9905` | `0.00000` ; `0.00000` |
| `normal` | `263` | `0.92674` / `0.92674` | `0.96198` / `0.96198` | `0.94403` / `0.94403` | `0.98920` / `0.98921` | `0.00000` ; **`0.00001`** |

- **Recomputed `4 × 4` Confusion Matrix (`[BLB, blast, brown_spot, normal]`):**
  `[[55, 13, 5, 2], [20, 235, 9, 12], [0, 6, 130, 6], [4, 3, 3, 253]]` — **exact match** to `confusion_matrix.csv` and `training_summary.json`.

---

## 3. Root Cause of the `1e-5`–`4e-5` `roc_auc_ovr` Difference

- Every discrete classification metric (`accuracy`, `support`, `precision`, `recall`, `f1_score`, `macro`, `weighted`, and `confusion_matrix`) matches with **`0.00000000`** error.
- Only `OvR ROC-AUC` differs by `0.00001`–`0.00004` because Stage 4.1 computed `numpy_roc_auc_binary` in memory on unrounded `float32` probabilities during test evaluation, whereas `test_predictions.csv` rounds `prob_*` to **6 decimal places** (`round(float(x), 6)`), introducing minor probability ties near `0.000000` and `1.000000`. All findings remain completely consistent.
