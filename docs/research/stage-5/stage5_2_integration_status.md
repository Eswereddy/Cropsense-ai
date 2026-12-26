# Stage 5.2 — New Four-Class Rice Model Application Integration Status

**Stage 5.2 Decision:** **`BLOCKED — DEPENDS ON STAGE 5.0 / 5.1 AUTHORIZED CHECKPOINT`**

---

## 1. Integration Gate Outcome
- Because **Stage 5.0** did not grant persistent weight-release clearance for Paddy Doctor (`Sec 7(B)`) and **Stage 5.1** produced `0` authorized persistent 4-class `MobileNetV3-Small` checkpoints, the new 4-class Rice model was **NOT integrated** into the shipping FastAPI backend or React frontend.
- Per preservation rules: *"Do not claim integration if no valid checkpoint exists."*

## 2. Existing Production Rice Support Preserved (Clearly Disclosed)
- The shipping application (`backend/weights/vision.onnx`, `efficientnet_b0_timm`) continues serving its original `47`-class architecture intact, which includes three experimental rice disease classes (`Rice___Bacterial_leaf_blight`, `Rice___Blast`, `Rice___Brown_spot`, flagged `experimental: true` in API responses with **no** `Rice___Healthy` class).
- All existing quality checks, not-a-leaf gate (`threshold = 0.44`), confidence withholding (`threshold = 0.70`), Grad-CAM overlays, XGBoost yield estimates + TreeSHAP, Open-Meteo weather fill, and English/Telugu bilingual UI & guidance remain untouched and verified working.
