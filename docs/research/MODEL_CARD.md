# CropSense-XAI Model Card

## Model Track 1 — Active Application Vision & Yield Models (`backend/weights/`)

### 1A. Vision Classifier (`vision.onnx` + `vision_head.npz` + `vision_meta.json`)
- **Architecture:** `efficientnet_b0_timm` exported to ONNX Runtime (`16,004,631` B ONNX + `241,322` B numpy head/Grad-CAM arrays).
- **Output Space:** `47` crop-disease classes (Apple, Blueberry, Cherry, Corn, **Cotton [experimental, 6]**, Grape, Orange, Peach, Pepper, Potato, Raspberry, **Rice [experimental, 3: `Rice___Bacterial_leaf_blight`, `Rice___Blast`, `Rice___Brown_spot` — `0` healthy rice]**, Soybean, Squash, Strawberry, Tomato).
- **Calibration & Gates:** Validation temperature `T = 0.9596` (~`0.96`), withholding threshold `0.70`, Tier-1 quality check (`min_side >= 120`, luma/contrast/blur), not-a-leaf gate (`threshold = 0.44`, ImageNet negatives).
- **Verified Evaluation Metrics (`backend/reports/metrics.json`):**
  - PlantVillage Lab Test (`n=1,042`): `94.82%` accuracy (`ECE=0.0150`, `coverage@0.70=92.13%`, `acc_accepted=97.71%`).
  - **PlantDoc Official Field Test (`n=236`, unseen):** **`57.63%`** accuracy (`top-3=83.90%`, `ECE=0.0993`, `coverage@0.70=46.19%`, `acc_accepted=77.06%`).
  - Experimental Rice / Cotton Tiny Slices (`n=53` / `n=33`): `88.68%` / `90.91%` (indicative only).

### 1B. Yield Estimator (`yield.joblib`, `2,740,670` B)
- **Architecture:** Structured & decision-level fused `XGBoost` regressors (`xgb`) with `TreeSHAP` explanations (`10` grouped agronomic features).
- **Training Data:** `12,600` **synthetic** farm-year rows (`synthetic_training_data: true`). Explicitly **not** real agricultural yield ground truth.

---

## Model Track 2 — 4-Class Rice Research Model (`MobileNetV3-Small` — **Not Persisted / Not Integrated**)

- **Architecture:** `MobileNetV3-Small` (`IMAGENET1K_V1`, `1,521,956` params, `224 × 224` letterboxed RGB).
- **Target Classes (`4`):** `bacterial_leaf_blight`, `blast`, `brown_spot`, `normal`.
- **Dataset (`Stage 2.7` Paddy Doctor):** `4,883` images across `1,723` SIFT+EXIF families (`train=3,379`, `val=748`, `test=756`).
- **Measured Results:**
  - `Stage 4.1 Baseline` (`Epoch 6/11`): `val_macro_f1 = 85.68%`, `test_acc = 89.02%`, `test_macro_f1 = 85.99%` (`BLB F1 = 71.43%`).
  - `Stage 4.4 EXP-4.3-P1` (`Epoch 24/30`, `756`-test sealed): `val_acc = 91.04%`, **`val_macro_f1 = 89.03%`**, `val_macro_roc_auc = 0.97407` (`BLB F1 = 82.35%`, `blast F1 = 92.08%`, `brown_spot F1 = 88.00%`, `normal F1 = 93.69%`).
- **Checkpoint Status:** **RAM-only (`0` weights saved); external validation Stage 4.9 `BLOCKED — MODEL CHECKPOINT REQUIRED`; Stage 5.2 integration NOT performed.**
