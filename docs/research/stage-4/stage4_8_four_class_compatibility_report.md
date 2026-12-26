# Stage 4.8 — Four-Class Compatibility & Cross-Source Confounder Report

**Model Taxonomy:** `0: bacterial_leaf_blight` | `1: blast` | `2: brown_spot` | `3: normal`  
**Preprocessing Pipeline Under Audit (Stage 3.1 / 4.4):** Aspect-ratio-preserving bilinear resize + neutral RGB letterbox padding **`[124, 116, 104]`** to `224 × 224` -> ImageNet normalization.

---

## 1. Empirical Cross-Source Confounder Measurement (`224 × 224` Letterbox Bias)

Visual inspection of [`cross_source_letterbox_bias_sheet.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/visual_evidence/cross_source_letterbox_bias_sheet.png) and exact geometric statistics demonstrate why **pooling `Track A` (`Sethy et al.`) diseases with any available `Healthy` source creates a fatal `0%` vs `25%–31%` domain shortcut**:

| Source Pool | Classes Covered | Square (`1:1`) % | Dominant Dimensions | Mean `[124,116,104]` Pad Area in `224×224` | Framing & Capture Domain |
|---|---|---:|---|---:|---|
| **Sethy et al. (`10.17632/fwcj7stb8r.2`)** | `BLB`, `Blast`, `Brown_Spot` (`0` Healthy) | **`100.0%`** | `300 × 300` (`100%`) | **`0.00%`** (`0.0000`) | Close-up square lesion crops (Odisha, DSLR; `432` Photoshop CC) |
| **Mendeley Stage 6A (`10.17632/n8jpkpfz5p.1`)** | `Healthy` (`95`), `Brown_Spot` (`22`), `Blast` (`1`), `0 BLB` | **`0.0%`** | `1200×1600`, `3000×4000`, `2160×3840`, `3840×2160` | **`30.63%`** (`0.3063`) | Full-frame outdoor smartphone canopy/hand-held views (Bangladesh) |
| **ICAR `Rice_V1_Clean` Healthy** *(Excluded — Unresolved Lic)* | `Healthy` (`48`) | **`0.0%`** | `4000×3000`, `3468×4624`, `4624×3468` | **`25.54%`** (`0.2554`) | Full-frame outdoor paddy shots (unattributed India) |
| **Mendeley Stage 3 `FieldNatural` Healthy** *(Rejected)* | `Healthy` (`94`) | `51.06%` | `1600×1600` (`48`), `1600×1200` (`28`) | `12.79%` (`0.1279`) | **`50.0%` (`47/94`) mis-tagged white-paper studio detached leaves!** |

### Why Naive Pooling Invalidates Four-Class Metrics
1. **Letterbox Bar Confounder:** Under Stage 4.4's exact `224 × 224` preprocessing, **every single `Track A` disease image has `0%` neutral `[124, 116, 104]` border pixels**, while **`100%` (`95/95`)** of `Mendeley Stage 6A Healthy` images contain **`25%–63%` solid `[124, 116, 104]` padding bands** (mean `30.63%`).
2. **Scale & Crop Confounder:** `Track A` zooms closely onto single leaf lesions (`300 × 300`), whereas `Track B` shows multi-leaf field clumps, soil/paddy water, and human hands holding full leaves.
3. **Geography & Device Confounder:** Pooling Odisha disease tiles (`0` GPS) with Bangladesh smartphone Healthy scenes (`SM-M325F` / `Xiaomi M2101K7AG`) conflates country/camera/weather shifts with pathology.

---

## 2. Two-Track External Protocol Adopted (No Forced Four-Class Pooling)

Instead of forcing an invalid pooled 4-class evaluation:
- **Track A (`Track_A_Sethy_Odisha_Disease_3Class`, `683` canonical families):** Evaluates `bacterial_leaf_blight` (`96`), `blast` (`185`), and `brown_spot` (`402`) independently in Odisha India — testing **disease recall / missed-disease rate (`-> normal` false negatives)** and **3-disease macro confusion** without claiming 4-class specificity.
- **Track B (`Track_B_Mendeley6A_Bangladesh_Outdoor`, `118` images / `44` families):** Evaluates **`normal` (`95` imgs / `32` fam)** specificity (`false alarm rate`) plus out-of-country **`brown_spot` (`22` / `11` fam)** and **`blast` (`1`)** on genuine uniform-domain outdoor smartphone captures in Bangladesh (`BLB = 0`).
