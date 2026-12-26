# Stage 4.2 — Class-Wise Error Analysis (`83` Incorrect Test Predictions)

**Source:** [`test_predictions.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_1_Baseline_Training/test_predictions.csv) (`756` test predictions: `673` correct [`89.02%`], **`83` errors [`10.98%`]**)  
**Detailed Pair Table:** [`class_wise_error_analysis.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/class_wise_error_analysis.csv)

---

## 1. Error Distribution by High-Level Category (`n = 83`)

| Category | Error Count | `% of 83 Errors` | Dominant Pairs |
|---|---:|---:|---|
| **Inter-Disease Confusion** | **`53`** | **`63.86%`** | `blast -> BLB` (`20`), `BLB -> blast` (`13`), `blast -> brown_spot` (`9`), `brown_spot -> blast` (`6`), `BLB -> brown_spot` (`5`) |
| **Disease Predicted as `normal`** *(False Negative)* | **`20`** | **`24.10%`** | `blast -> normal` (`12`), `brown_spot -> normal` (`6`), `BLB -> normal` (`2`) |
| **`normal` Predicted as Disease** *(False Positive)* | **`10`** | **`12.05%`** | `normal -> BLB` (`4`), `normal -> blast` (`3`), `normal -> brown_spot` (`3`) |
| **Total Errors** | **`83`** | **`100.00%`** | Mean confidence on errors: **`0.7916`** (`31 / 83` errors had confidence `>= 0.90`) |

---

## 2. Confusion-Pair Breakdown (`All 11 Non-Zero Off-Diagonal Pairs`)

| True Label -> Predicted Label | Errors | `% of 83 Errors` | `% of True Class` | Families | Mean Conf | Variety Concentration |
|---|---:|---:|---:|---:|---:|---|
| `blast -> bacterial_leaf_blight` | **20** | **24.10%** | `7.25%` (`20/276`) | 4 | `0.7729` | `ADT45: 11`, **`AndraPonni: 9`** (`PD26-FAM-0229`) |
| `bacterial_leaf_blight -> blast` | **13** | **15.66%** | **`17.33%`** (`13/75`) | 3 | **`0.9227`** | **`IR20: 10`** (`PD26-FAM-0016`), `ADT45: 3` |
| `blast -> normal` | **12** | **14.46%** | `4.35%` (`12/276`) | 4 | `0.8521` | `ADT45: 7`, **`Onthanel: 5`** (`PD26-FAM-0428`) |
| `blast -> brown_spot` | **9** | **10.84%** | `3.26%` (`9/276`) | 8 | `0.6308` | `ADT45: 7`, `AndraPonni: 1`, `Onthanel: 1` |
| `brown_spot -> blast` | **6** | **7.23%** | `4.23%` (`6/142`) | 5 | `0.7418` | `ADT45: 5`, `KarnatakaPonni: 1` |
| `brown_spot -> normal` | **6** | **7.23%** | `4.23%` (`6/142`) | 5 | `0.6298` | `ADT45: 6` |
| `bacterial_leaf_blight -> brown_spot` | **5** | **6.02%** | `6.67%` (`5/75`) | 5 | `0.8533` | `ADT45: 5` |
| `normal -> bacterial_leaf_blight` | **4** | **4.82%** | `1.52%` (`4/263`) | 2 | `0.8995` | `ADT45: 4` |
| `normal -> blast` | **3** | **3.61%** | `1.14%` (`3/263`) | 3 | `0.8018` | `ADT45: 3` |
| `normal -> brown_spot` | **3** | **3.61%** | `1.14%` (`3/263`) | 2 | `0.8001` | `ADT45: 3` |
| `bacterial_leaf_blight -> normal` | **2** | **2.41%** | `2.67%` (`2/75`) | 2 | `0.7259` | `ADT45: 2` |

---

## 3. Key Class-Wise Findings

1. **`BLB ↔ blast` Accounts for `39.76%` (`33 / 83`) of All Errors:**
   - `bacterial_leaf_blight` is the weakest class (`F1 = 0.71429`, `recall = 73.33%`, `precision = 69.62%`), driven by **`20`** `blast` false positives (`20/79` predicted `BLB` were `blast`) and **`13`** `BLB` misses predicted as `blast`.
   - Crucially, **`10` of `13` (`76.9%`) `BLB -> blast` errors came from a single unseen physical clump family `PD26-FAM-0016` (`IR20`)** that had zero `IR20 BLB` representation in `train` (`10 / 10` misclassified, mean conf `>0.92`). Excluding `IR20`, non-`IR20` `BLB` recall was `55 / 65 = 84.62%`!
2. **`blast` Accounts for `41 / 83` (`49.40%`) Raw Errors (`F1 = 0.88180`):** Driven primarily by `PD26-FAM-0229` (`AndraPonni`, `9` `blast -> BLB` + `1` `blast -> brown_spot`) and `PD26-FAM-0428` (`Onthanel`, `5` `blast -> normal` + `1` `blast -> brown_spot`).
3. **`brown_spot` Is Symmetric Between `blast` (`6`) and `normal` (`6`), Zero `BLB` Errors (`F1 = 0.89965`):** `130 / 142` (`91.55%` recall) with `0` `brown_spot -> BLB` errors.
4. **High-Confidence Errors & Clinical Risk:** `31 / 83` (`37.35%`) errors carried confidence `>= 0.90`, and `20` diseased samples (`12` `blast`, `6` `brown_spot`, `2` `BLB`) were missed as `normal` — making probability calibration and false-negative thresholding essential before any field advisory use.
