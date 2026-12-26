# Stage 4.1 — Final Four-Class Rice Disease Baseline Training Report

**Experiment Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage4_1_Baseline_Training\`  
**Authoritative Dataset:** [`frozen_clean_baseline_4883_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_7_Final_Dataset_Freeze/frozen_clean_baseline_4883_manifest.csv) (`4,883` images, `1,723` families, `0` cross-split leaks)

---

## 1. Final Stage 4.1 Decision

**`TRAINING COMPLETED SUCCESSFULLY`**

Real local CPU training ran cleanly from official `IMAGENET1K_V1` initialization, selected the best model strictly by validation macro-F1 at **Epoch `6`** (`val_macro_f1 = 0.85678`), early-stopped at **Epoch `11`** (`29.14 min` total train+val wall time), evaluated the untouched `756`-image test set **exactly once**, generated `12` Grad-CAM test visualizations across all `4` classes, and retained **`0`** persistent weight files on disk.

---

## 2. Training & Validation Summary (`training_history.csv`)

- **Model & Config:** `MobileNetV3-Small` (`1,521,956` params), `IMAGENET1K_V1` (`mobilenet_v3_small-047dcff4.pth`, `SHA-256: 047DCFF4...`, temp cache deleted after RAM load), `RGB 224×224` letterboxed (`[124, 116, 104]`), `AdamW` (`backbone_lr=1e-4`, `classifier_lr=1e-3`, `weight_decay=1e-4`), weighted `CrossEntropyLoss` (`[2.6564, 0.7165, 1.2665, 0.6953]`), `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)` (halved LRs at Epoch `9`), `batch_size=16`, `num_workers=0`, `seed=42`.
- **Epochs Completed:** **`11`** (stopped cleanly by `patience=5` after no `val_macro_f1` gain past Epoch `6`).
- **Best Epoch (`6`):** `train_loss = 0.074745`, `val_loss = 0.687053`, **`val_macro_f1 = 0.85678`**, `val_accuracy = 0.87834`.
- **Learning Curves & History:** [`training_curves.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_1_Baseline_Training/training_curves.png), [`training_history.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_1_Baseline_Training/training_history.csv).

---

## 3. Single-Pass Untouched Test Set Results (`n = 756`)

Evaluated **once** after restoring Epoch `6` weights from RAM (`metrics_backend: "numpy_fallback"` due to WDAC block on `sklearn.metrics._dist_metrics`):

| Class / Metric | Support | Accuracy | Precision | Recall | F1-Score | OvR ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `bacterial_leaf_blight` | 75 | 0.73333 | 0.69620 | 0.73333 | **0.71429** | 0.92993 |
| `blast` | 276 | 0.85145 | 0.91440 | 0.85145 | **0.88180** | 0.96529 |
| `brown_spot` | 142 | 0.91549 | 0.88435 | 0.91549 | **0.89965** | 0.99050 |
| `normal` | 263 | 0.96198 | 0.92674 | 0.96198 | **0.94403** | 0.98921 |
| **Macro Average** | **756** | **0.89021** | **0.85542** | **0.86556** | **0.85994** | **0.96873** |
| **Weighted Average** | **756** | **0.89021** | **0.89140** | **0.89021** | **0.89018** | N/A |

- **Confusion Matrix (`4×4`, [`confusion_matrix.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_1_Baseline_Training/confusion_matrix.png)):**
  - True `BLB (75)`: `55 BLB`, `13 blast`, `5 brown_spot`, `2 normal`
  - True `blast (276)`: `20 BLB`, `235 blast`, `9 brown_spot`, `12 normal`
  - True `brown_spot (142)`: `0 BLB`, `6 blast`, `130 brown_spot`, `6 normal`
  - True `normal (263)`: `4 BLB`, `3 blast`, `3 brown_spot`, `253 normal`
- **Variety & QA Subgroups (`training_summary.json`):**
  - Balanced varieties: `ADT45` (`517`, `89.17%`), `KarnatakaPonni` (`95`, `98.95%`), `Ponni` (`75`, `100.00%`), `Zonal` (`25`, `100.00%`).
  - Unseen single-clump / low-count test varieties: `IR20` (`n=10`, single `BLB` physical clump isolated in `test`) scored **`0.00%`** (`0/10`), `AndraPonni` (`19`, `47.37%`), `Onthanel` (`10`, `40.00%`).
  - `CLEAN_NO_FLAG` (`752`, `89.36%`) vs `AMBIGUOUS_SYMPTOM_EXPERT_REVIEW` (`4`, `25.00%`).

---

## 4. Grad-CAM Explainability Summary

- Generated `12` test visualizations (`8` correct across all `4` classes + `4` high-confidence misclassified cases) inside [`gradcam_examples/`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_1_Baseline_Training/gradcam_examples/) and logged in [`gradcam_metadata.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_1_Baseline_Training/gradcam_metadata.csv).
- Visual review of sampled triptychs (`105823_triptych.png`, `100742_triptych.png`, `104686_triptych.png`, `104448_triptych.png`) shows zero Grad-CAM activation leakage onto the neutral `[124, 116, 104]` letterbox borders and strong spatial focus on symptomatic canopy blades; however, misclassified `IR20` `BLB` example `104448.jpg` confirms canopy overlap can trigger high-confidence `blast` confusion.
- **Explicit Disclaimer:** Grad-CAM visualizes spatial sensitivity relative to target logits only and does **not** prove causal reasoning or agronomic validity.

---

## 5. Weight-Retention & Asset-Protection Confirmation

- **Model Weight Lifecycle:** Best-epoch state (`5.8523 MB` in RAM) was evaluated once and released cleanly on exit; **`0`** `.pth`, `.pt`, `.onnx`, or `.safetensors` files exist in `CropSense_Rice_Stage4_1_Baseline_Training/`, and the temporary `IMAGENET1K_V1` cache directory was deleted (`temp_cache_removed: true`).
- **Zero Side Effects:** Zero cloud uploads, zero production integration, and zero changes to Stages `2.0–4.0`, frozen dataset, `.venv`, or Git history.
