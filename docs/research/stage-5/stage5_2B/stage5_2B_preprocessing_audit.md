# Stage 5.2B — Preprocessing, Pipeline & Label-Mapping Audit

**Audit Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2B_External_Failure_Analysis\`  
**Code Audited:** [`stage5_2A_retrain_and_eval.py`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/stage5_2A_retrain_and_eval.py), Stage 3.1 [`preprocessing.py`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage3_1_Pipeline_Implementation/preprocessing.py), Stage 2.7 manifest, and Stage 4.8 [`frozen_external_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/frozen_external_manifest.csv).

---

## 1. Verdict on Code, Label-Mapping & Format Integrity

**NO label-mapping bug, channel-order swap, EXIF rotation error, or RGBA transparency corruption caused the Stage 5.2A external failures.**

### 1.1 Exact Canonical Label Mapping Verification
Every canonical label index used during training, validation inference, and Track A / Track B evaluation was cross-checked across code and manifests ([`stage5_2B_confusion_analysis.json`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2B_External_Failure_Analysis/stage5_2B_confusion_analysis.json)):

| Index | Canonical Class | Paddy Doctor Label | Track A (`Sethy et al.`) Original Folder | Track B (`Mendeley 6A`) Original Folder | Status |
|---:|---|---|---|---|---|
| `0` | `bacterial_leaf_blight` | `bacterial_leaf_blight` | `Bacterialblight` (`96`) | *(Absent — `0`)* | **EXACT MATCH** |
| `1` | `blast` | `blast` | `Blast` (`185`) | `leaf_blast` (`1`) | **EXACT MATCH** |
| `2` | `brown_spot` | `brown_spot` | `Brownspot` (`402`) | `brown_spot` (`22`) | **EXACT MATCH** |
| `3` | `normal` | `normal` | *(Absent — `0`)* | `Healthy` (`95`) | **EXACT MATCH** |

**Empirical Proof Against Label Inversion:** Inside Track A itself, `BLAST_2` achieved **`91.67%` (`11 / 12`)** and `BLAST_4` achieved **`91.67%` (`11 / 12`)**, while `BLAST_1` achieved `32.50%` (`26 / 80`) and `BROWNSPOT_3` `12.50%` (`6 / 48`). A global label swap would invert accuracy consistently across all series of a class rather than scoring `91.67%` on specific capture series and `12.5%–32.5%` on others.

### 1.2 Pipeline Consistency Check Across All Three Datasets
| Pipeline Stage | PD Train (`3,379`) & Val (`748`) | Track A Odisha (`683`) | Track B Bangladesh (`118`) | Audit Finding |
|---|---|---|---|---|
| **EXIF Orientation Handling** | `ImageOps.exif_transpose()` (`0` rotated) | `ImageOps.exif_transpose()` (`0` rotated) | `ImageOps.exif_transpose()` (**`88 / 118` rotated properly**) | **PASS** — Portrait phone EXIF flags respected cleanly. |
| **Format & `PNG_RGBA` Handling** | `3,379` JPEG `RGB` | `623` JPEG `RGB` + `48` PNG `RGB` + `12` PNG `RGBA` (`min_alpha = 255`, **`0` alpha < 255**) | `118` JPEG `RGB` | **PASS** — `.convert("RGB")` had zero transparency distortion (`rgba_non255_alpha_count = 0`). |
| **Color Channel Order** | PIL `RGB` (`[0,1]`) -> ImageNet `[0.485,0.456,0.406]` / `[0.229,0.224,0.225]` | Identical | Identical | **PASS** — Zero RGB/BGR mismatch. |
| **Interpolation & Canvas** | `BILINEAR` into `224×224`, neutral `[124, 116, 104]` pad | Identical | Identical | **PASS** (Code identical, **geometric mismatch analyzed below**). |

---

## 2. Structural Preprocessing Mismatch (`Letterbox Shortcut + Scale Gap`)

Even though the code path is **100% consistent**, applying **aspect-preserving letterboxing with neutral `[124, 116, 104]` padding** uniformly interacts destructively with domains that differ in aspect ratio and field-of-view:

1. **Neutral Border Pad Confounder (`25.00%` vs `0.00%` vs `29.53%`):**
   - `99.88%` (`3,375 / 3,379`) of Paddy Doctor training images and `100%` (`748 / 748`) of validation images are fixed `480 × 640` portrait photos (`3:4` aspect). Under `224 × 224` letterboxing, every image becomes `168 × 224` flanked by **two constant `28 px`-wide `[124, 116, 104]` vertical bars (`25.00%` of input tensor pixels)**.
   - During training, `Exp43P1Augment` applied zoom `[0.80, 1.00]` (`p=0.50`) *after* letterboxing, which meant padding bars remained present in the vast majority of training batches and never exposed the network to full-bleed high-zoom lesion textures (`100%` non-padded leaf area).
   - **Track A (`300 × 300`, `1:1` square)** has **`0.00%` neutral padding pixels** on all `683` inputs — eliminating the exact `25%` border distribution the network expects.
   - **Track B** ranges from `25.00%` (`1200×1600`, `3:4`) up to **`63.39%` (`619×1600` / `9:16` `2160×3840`)** (`mean = 29.53%`), shrinking the actual leaf canopy into a narrow central strip on wide smartphone ratios (`13` landscape, `105` portrait).
2. **`58.4×` High-Frequency Sharpness Drop (`Track A` vs `Paddy Doctor`):**
   - Paddy Doctor `480 × 640` downsampled `0.35×` (`3.5×` supersampled relative to `168×224`) preserves high spatial frequency (`median Laplacian variance = 2,971.66`).
   - Track A `300 × 300` patches are already tightly cropped and pre-smoothed (`median Laplacian variance = 50.86`; `58.4×` lower than PD), yet `EXP-4.3-P1` trained with **zero downscale/blur augmentation**.
3. **Training Illumination Narrow-Band Confounder (`HSV Value` & `Saturation`):**
   - `EXP-4.3-P1` used narrow `brightness [0.85, 1.15]` and `contrast [0.85, 1.15]` on bright Tamil Nadu daytime fields (`mean HSV S = 162.0`, `V = 151.5`), leaving the model sensitive to desaturated Odisha lighting (`HSV S = 120.9`, `+40.5%` blue channel shift) and late-afternoon Bangladesh captures (`HSV V = 139.6`).

---

## 3. Required Preprocessing Redesign for Future Multi-Domain Training

1. **Train with `RandomResizedCrop` / Multi-Scale Aspect Augmentation (Eliminate Constant Side-Bar Memorization):** Train on both whole-leaf (`padding/letterbox`) and tight full-bleed lesion crops (`scale=(0.35, 1.0)`, `ratio=(0.75, 1.33)`) — or use **standard `Resize(256) -> CenterCrop(224)` vs `RandomResizedCrop(224)`** alongside **optional random letterbox exposure (`p=0.35`)** so neither `0%` pad (`Track A` / tight phone zoom) nor `25%–45%` pad (`PD` / `16:9` phones) acts as an OOD shock.
2. **Add Realistic Sensor Degradation Augmentation:** Include mild random JPEG/downscale blur (`RandomApply(GaussianBlur(3), p=0.25)` + random downsample-upsample `[0.5, 1.0]`) during training to bridge `2,972` vs `51–916` sharpness regimes.
3. **Widen Photometric Jitter Safely (Zero Hue Corruption):** Widen `brightness [0.70, 1.30]`, `contrast [0.75, 1.25]`, `saturation [0.75, 1.25]`, and mild `per-channel auto-contrast / gray-world white balance normalization` (or modest color-temperature shift) while keeping **hue jitter = 0** so yellow BLB halos vs dark brown necrotic spots stay physically distinct.
