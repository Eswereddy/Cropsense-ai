# Stage 4.4 — Controlled Improvement Experiment (`EXP-4.3-P1`) Final Report

**Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage4_4_EXP_4_3_P1_Training\`  
**Configuration Executed:** [`experiment_configuration.yaml`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_4_EXP_4_3_P1_Training/experiment_configuration.yaml) (`EXP-4.3-P1`, `seed = 42`, `batch = 16`, `workers = 0`, `CPU only`)

---

## 1. Final Stage 4.4 Decision

**`TRAINING COMPLETED — VALIDATION IMPROVEMENT OBSERVED`**

`EXP-4.3-P1` completed `30` epochs cleanly on the `3,379`-image training split (`test` split of `756` images remained **100% sealed**), raising **validation macro-F1** from Stage 4.1's **`0.85678`** to **`0.89031`** (**`+0.03353` / `+3.35` pp**) while cutting **validation loss** at the selected checkpoint from **`0.687053`** down to **`0.499191`** (`-0.18786`) and eliminating late-epoch `val_loss` divergence.

---

## 2. Validation Results (`n = 748` — `validation` Split Only)

Evaluated deterministically after restoring **Epoch `24`** best weights from RAM ([`validation_classification_report.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_4_EXP_4_3_P1_Training/validation_classification_report.csv), [`validation_confusion_matrix.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_4_EXP_4_3_P1_Training/validation_confusion_matrix.png)):

| Validation Class / Summary (`n = 748`) | Support | Precision | Recall | F1-Score | OvR ROC-AUC |
|---|---:|---:|---:|---:|---:|
| `bacterial_leaf_blight` | 75 | **0.91803** | **0.74667** | **0.82353** | 0.94696 |
| `blast` | 267 | **0.92776** | **0.91386** | **0.92075** | 0.97859 |
| `brown_spot` | 143 | 0.91667 | 0.84615 | 0.88000 | 0.97548 |
| `normal` | 263 | 0.89041 | 0.98859 | 0.93694 | 0.99523 |
| **Macro Average (`validation`)** | **748** | **0.91322** | **0.87382** | **0.89031** | **0.97406** |
| **Weighted Average (`validation`)** | **748** | **0.91153** | **0.91043** | **0.90890** | N/A |

- **Validation Accuracy (`n = 748`):** **`0.91043`** (`681 / 748`).
- **Validation Confusion Matrix (`[BLB, blast, brown_spot, normal]`):**
  - `BLB (75)`: `[56, 1, 5, 13]` *(only **`1`** `BLB` confused as `blast`, though `13` missed as `normal`)*
  - `blast (267)`: `[3, 244, 5, 15]` *(only **`3`** `blast` confused as `BLB`)*
  - `brown_spot (143)`: `[2, 16, 121, 4]`
  - `normal (263)`: `[0, 2, 1, 260]`
- **Validation Variety Breakdown:** `ADT45 = 89.58%` (`464/518`), `AndraPonni = 100.00%` (`59/59`), `KarnatakaPonni = 100.00%` (`90/90`), `Ponni = 80.00%` (`52/65`), `Zonal = 100.00%` (`11/11`), `RR = 100.00%` (`4/4`), `Onthanel = 100.00%` (`1/1`); `AMBIGUOUS_SYMPTOM_EXPERT_REVIEW` (`5/5` = `100%`).

---

## 3. Controlled Comparison vs. Stage 4.1 Baseline (Validation-Only — Zero Test Comparison)

| Metric / Dimension | Stage 4.1 Baseline | Stage 4.4 (`EXP-4.3-P1`) | Observed Delta / Finding |
|---|---|---|---|
| **Best Validation Macro-F1** | `0.85678` | **`0.89031`** | **`+0.03353`** (`+3.35 pp` improvement) |
| **Validation Accuracy (Best Epoch)** | `0.87834` | **`0.91043`** | **`+0.03209`** (`+3.21 pp`) |
| **Validation Loss (At Best Epoch)** | `0.687053` *(min `0.553269` at Ep 2)* | **`0.499191`** *(min `0.496330` at Ep 27)* | **`-0.18786`** lower loss at selected checkpoint |
| **BLB Validation Recall & F1** | *Not logged per-class in Stage 4.1* | **`R = 0.74667`**, **`F1 = 0.82353`**, `P = 0.91803` | Strong precision; only `1` `BLB->blast` error on val (`13` `BLB->normal`) |
| **Blast Validation Recall & F1** | *Not logged per-class in Stage 4.1* | **`R = 0.91386`**, **`F1 = 0.92075`**, `P = 0.92776` | Only `3` `blast->BLB` errors on validation |
| **Epoch Selected / Completed** | `Epoch 6 / 11` | **`Epoch 24 / 30`** | Slower, smoother convergence due to `0.5×` LRs + `dropout=0.35` |
| **Overfitting Behaviour** | `val_loss` drifted upward (`0.553 -> 0.785`); `train_loss -> 0.0174` | `val_loss` declined steadily (`1.117 -> 0.496`); `train_loss = 0.2696` | **Late-epoch loss divergence eliminated** |
| **Training Duration & Peak RSS** | `29.14 min` (`11` ep), `766.17 MB` | `66.56 min` (`30` ep), `767.92 MB` | `~2.28×` longer wall time due to `2.73×` more epochs |

---

## 4. Limitations & Recommended Next Step

1. **Limitations:** Unseen `test` (`756` images) remains sealed and unmeasured here (validation improvements do not yet resolve `train`-absent varieties such as `IR20 BLB`); `13 / 75` validation `BLB` samples were predicted as `normal` under the softer `1.4698` sqrt weight; and because weights were held in RAM only (`0` persistent checkpoints saved), this exact trained state was released at process exit.
2. **Recommended Next Step:** Keep `test` sealed while deciding whether to test `EXP-4.3-A1` (family-balanced sampling) on `validation`, **or** obtain Stage 2.2 weight-retention clearance before running an authorized final evaluation / persistent training experiment on the sealed `test` split. *(Stopped cleanly after Stage 4.4.)*
