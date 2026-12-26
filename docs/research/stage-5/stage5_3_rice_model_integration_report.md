# Stage 5.3 — Rice Model Integration Report

**Stage 5.3 Status:** **`BLOCKED — DEPENDS ON AUTHORIZED STAGE 5.0 / 5.1 / 5.2 CHECKPOINT`**

- **Why New 4-Class Integration Was Held:** No authorized persistent `MobileNetV3-Small` checkpoint exists (`Stage 5.0/5.1/5.2` gates). Per Critical Preservation Rule 4 & Stage 5.3 instructions (*"Integrate the authorized final rice checkpoint... Do not claim integration if no valid checkpoint exists"*), the existing `EfficientNet-B0` ONNX production app was kept intact without speculative or placeholder swaps.
- **Verified Existing Application Rice Pathway:**
  - `backend/weights/vision.onnx` (`47`-class `efficientnet_b0_timm`) includes `3` experimental rice classes (`Rice___Bacterial_leaf_blight`, `Rice___Blast`, `Rice___Brown_spot`, `53` small-set rice test imgs = `88.68%`, `0` healthy rice class).
  - Properly flagged `EXPERIMENTAL_CROPS = {"Rice", "Cotton"}` (`advice.py`), issuing explicit `"experimental_crop"` warnings in English and Telugu (`pipeline.py` & `Results.jsx`) and withholding unsupported chemical treatment claims.
