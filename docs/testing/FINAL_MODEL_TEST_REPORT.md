# Final Model Test Report

## 1. Existing Shipping Production Models (`backend/weights/`) — **VERIFIED PASS**
- **Vision Model (`vision.onnx`, `16,004,631` B + `vision_head.npz` + `vision_meta.json` + `ood.npz`):**
  - Loads cleanly in torch-free `onnxruntime 1.29.0` (`CPUExecutionProvider`).
  - Preprocessing (`Resize(256) -> CenterCrop(224) -> RGB -> ImageNet mean/std`), temperature scaling (`T=0.9596`), threshold gating (`0.70`), and analytical NumPy Grad-CAM (`165,272`-char PNG verified) execute deterministically on real plant leaf photos.
  - Known held-out benchmark (`metrics.json`): PlantVillage lab `94.82%` (`n=1,042`), PlantDoc real field `57.63%` (`n=236`), Not-a-leaf gate `98.49%` leaf recall / `94.0%` ImageNet rejection (`n=615`).
- **Yield Model (`yield.joblib`, `2,740,670` B):**
  - Loads cleanly; `XGBoost` `structured` (`mode="structured_only"`, `t_ha=28.38`) & `TreeSHAP` (`10` grouped agronomic features) verified. **Synthetic-data disclaimer intact.**

## 2. 4-Class Rice Research Model (`MobileNetV3-Small`) — **PRIOR VALIDATION AUDITED / STAGE 4.9 & 5.2 BLOCKED**
- **Paddy Doctor RAM-only History:** Stage 4.1 Baseline (`test_acc=89.02%`, `test_macro_f1=85.99%`) & Stage 4.4 `EXP-4.3-P1` (`val_acc=91.04%`, `val_macro_f1=89.03%`, `AUC=0.97407`) independently verified in Stages `4.2` & `4.5`.
- **Stage 5.2 Persistent Checkpoint / Stage 4.9 External Evaluation:** **`BLOCKED`** (`0` persisted weights created due to Kaggle `Sec 7(B)` & Stage 5.1 external-dataset/leakage gates).
