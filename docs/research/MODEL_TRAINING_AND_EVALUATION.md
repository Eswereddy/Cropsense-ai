# Model Training & Evaluation Summary

This document strictly separates **all three model/evaluation tracks** without mixing lab, validation, synthetic, or blocked external metrics.

---

## Track 1 — Existing Shipping 47-Class Application Vision Model (`backend/weights/vision.onnx`)
- **Architecture:** `efficientnet_b0_timm`, trained `7` epochs (`seed=0`), temperature `T = 0.9596`, confidence threshold `0.70`, `7,818` training images (`PlantVillage` leaf-grouped + `PlantDoc` + experimental Cotton/Rice).
- **Verified Metrics (`backend/reports/metrics.json`):**
  - `PlantVillage Lab Test (n=1,042)`: **Acc `94.82%`**, Macro-F1 `94.90%`, Top-3 `99.90%`, ECE `0.0150`, Coverage@0.70 `92.13%` (`97.71%` accepted accuracy).
  - **`PlantDoc Official Field Test (n=236, unseen)`**: **Acc `57.63%`**, Macro-F1 `57.70%`, Top-3 `83.90%`, ECE `0.0993`, Coverage@0.70 `46.19%` (`77.06%` accepted accuracy). *(Compared to `22.03%` pre-retraining lab-only baseline.)*
  - `Experimental Cotton (n=33)` / `Rice (n=53)`: `90.91%` / `88.68%` (tiny samples, `0` healthy rice class — indicative only).
  - `Not-a-Leaf Gate (n=615)`: `98.49%` leaf accepted / `94.00%` ImageNet non-leaf rejected.
  - `Severity Proxy`: Weak visual proxy (`AUC = 0.652` PV / `0.660` PD).

---

## Track 2 — Existing Shipping Yield Regressor (`backend/weights/yield.joblib`)
- **Architecture & Data:** Structured & decision-level fused `XGBoost` (`12,600` train / `2,700` val / `2,700` test **synthetic** rows).
- **Honest Framing:** Proves pipeline mechanics (`MAE_index CI95 = [0.1169, 0.1241]`), **not** real agricultural yield accuracy (`synthetic_training_data: true`).

---

## Track 3 — 4-Class Rice Research Track (`MobileNetV3-Small` — **RAM-Only; Not Saved**)
- **Stage 2.7 Clean Paddy Doctor Dataset (`4,883` images, `1,723` SIFT+EXIF families):** `train=3,379`, `val=748`, `test=756` (`bacterial_leaf_blight`, `blast`, `brown_spot`, `normal`).
- **Stage 4.1 Baseline (`Epoch 6/11`, `seed=42`, RAM-only):** `val_macro_f1 = 85.68%`; `756`-test `accuracy = 89.02%`, `macro_f1 = 85.99%`, `BLB F1 = 71.43%` (`IR20 BLB` `0/10`).
- **Stage 4.4 `EXP-4.3-P1` (`Epoch 24/30`, `dropout=0.35`, `756`-test sealed, RAM-only):** `val_accuracy = 91.04%`, **`val_macro_f1 = 89.03%`**, `val_macro_roc_auc = 0.97407` (`BLB F1=82.35%`, `blast F1=92.08%`, `brown_spot F1=88.00%`, `normal F1=93.69%`).
- **Stages 5.0 / 5.1 / 5.2 / 4.9 Status:** **`BLOCKED`** — Kaggle `Sec 7(B)` weight release gate unresolved; `AgML_BD` alternative disqualified (`236` PD + `36` Sethy SIFT leaks); external evaluation (`Stage 4.9`) blocked pending an authorized persistent checkpoint (`frozen_external_manifest.csv` Track A `683` + Track B `118` ready once checkpoint exists).
