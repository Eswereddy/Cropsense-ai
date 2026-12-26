# Stage 5.2D — Source/Class Confounding Analysis & Final Training Readiness Decision

**Output Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2D_Indian_Anchor\`  
**Confounding Dataset Evidence:** [`stage5_2D_source_class_confounding.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2D_Indian_Anchor/stage5_2D_source_class_confounding.csv), [`confounding_metrics.json`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2D_Indian_Anchor/confounding_metrics.json)

---

## 1. Empirical Source / Class Confounding Analysis (Task 3 — `5,978` Clean Stage 5.2C Images)

Evaluating all `956` unique `RiceLeafBD` images and all `5,022` clean single-label `RiceLeafDiseaseBD` images together reveals **total structural confounding (`I(Source; Class) = 0.2139 bits`, `NMI = 0.1209`)** across dataset identity, EXIF, resolution, Messenger compression, and brightness:

| Source × Class Cell | Clean Unique / Families | Share of Open Class Pool | Camera EXIF % | Messenger `*_n.jpg` % | Dominant Resolution & `224×224` Pad | Median KB (`Bytes/Pixel`) | RGB Mean (`[0,1]`) | Median Laplacian Sharpness |
|---|---:|---:|---:|---:|---|---:|---|---:|
| **`RiceLeafBD` × `bacterial_leaf_blight`** | `356 / 342` | **`100.00%`** | `0.0%` | **`79.21%`** | `1170×1560`, `1080×1440` (`30.43%` pad) | `117.95 KB` (**`0.0744`**) | `[0.373, 0.417, 0.221]` | `1,282.85` |
| **`RiceLeafBD` × `brown_spot`** | `348 / 345` | `13.91%` | `0.0%` | **`98.56%`** | `1147×2048`, `1080×1928` (`41.69%` pad) | `116.22 KB` (**`0.0736`**) | `[0.349, 0.386, 0.164]` | `651.00` |
| **`RiceLeafBD` × `normal` (`Healthy`)** | `252 / 251` | `13.83%` | **`100.0%` (`realme C21`)** | `0.0%` | `1200×1600`, `1600×1200` (`25.00%` pad) | **`729.56 KB` (`0.3891`)** | `[0.349, 0.526, 0.361]` | **`2,727.83`** |
| **`RiceLeafDiseaseBD` × `blast`** | `1,299 / 989` | **`100.00%`** | `0.0%` | `0.0%` | **`1024×1024` (`0.00%` pad)** | `330.08 KB` (**`0.3223`**) | `[0.458, 0.493, 0.288]` | `1,378.16` |
| **`RiceLeafDiseaseBD` × `brown_spot`** | `2,153 / 1,610` | `86.09%` | `0.0%` | `0.0%` | **`1024×1024` (`0.00%` pad)** | `331.29 KB` (**`0.3235`**) | `[0.459, 0.480, 0.264]` | `1,637.54` |
| **`RiceLeafDiseaseBD` × `normal`** | `1,570 / 1,411` | `86.17%` | `0.0%` | `0.0%` | **`1024×1024` (`0.00%` pad)** | `320.98 KB` (**`0.3135`**) | `[0.439, 0.502, 0.283]` | `1,077.85` |

### Three Critical Shortcuts Proven
1. **100% Source-Exclusive `BLB` vs `Blast` Split:** **`100%` (`356/356`)** of `bacterial_leaf_blight` sits exclusively in `RiceLeafBD` (`30.43%` letterbox pad, `0.0744 B/px`), while **`100%` (`1,299/1,299`)** of `blast` sits exclusively in `RiceLeafDiseaseBD` (`0.00%` pad, `0.3223 B/px`, `4.33×` denser JPEG bit-rate and `1.31×` brighter blue channel!).
2. **Intra-Source `RiceLeafBD` Healthy vs. Disease Confounder:** Inside `RiceLeafBD` alone, **every Healthy sample (`252/252`)** is a sharp `realme C21` camera photo (`2,727.83` Laplacian sharpness, `729.56 KB`), whereas **almost all diseased leaves (`624/704`)** are heavily compressed Facebook Messenger `*_n.jpg` images (`116–118 KB`, `0.074 B/px`, `41.69%` tall aspect padding on `brown_spot`).
3. **India Domain Absence Without Official Paddy Doctor:** Without an open `CC BY 4.0` Indian dataset containing BOTH `BLB` and `Blast` alongside `Brown Spot` and `Healthy`, any model trained only on `RiceLeafBD + RiceLeafDiseaseBD` learns Bangladesh Messenger compression vs `1024×1024` crop shortcuts and leaves Indian generalization completely unaddressed (`Track A` Odisha must stay held out).

---

## 2. Recommended Defensible Multi-Source Class Distribution (Post-Unblocking Target)

Once **official IEEE DataPort `10.21227/hz4v-af08` (`CC BY 4.0`, Tamil Nadu)** is acquired and verified against all held-out sets (keeping PD's `756`-image test split, `683` Odisha Track A families, and `118` Bangladesh Track B images strictly out of training):

| Canonical Class | Indian Anchor (`IEEE DataPort PD Clean Train+Val` Families / Imgs) | Open Bangladesh (`RiceLeafBD` Families) | Open Bangladesh (`RiceLeafDiseaseBD` Families) | **Target Family-Balanced Training Budget (Sampled Per Epoch)** | Rationale |
|---|---:|---:|---:|---|---|
| **`bacterial_leaf_blight`** | `~318+` (Tamil Nadu `train+val` / expanded `16k` IEEE orig) | `~275` (`80%` family split) | `0` | **Equalized `~550–650` fam / epoch** via domain-aware `WeightedRandomSampler` + aggressive JPEG/crop normalization | Breaks `RiceLeafBD`-only Messenger shortcut by anchoring `BLB` in Indian `CAT S62 Pro` imagery! |
| **`blast`** | `~1,179+` (Tamil Nadu) | `0` | `~790` (`80%` family split) | **Cap/downsample PD+RLDBD per epoch to `~700–800` fam** | Ensures BOTH Tamil Nadu `CAT S62 Pro` AND Gazipur `1024×1024` `Blast` teach cross-device morphology! |
| **`brown_spot`** | `~667+` (Tamil Nadu) | `~275` (`80%` family split) | `~1,288` (`80%` family split) | **Sample evenly across all 3 sources (`~700–800` fam)** | Directly bridges full clumps + `1024×1024` + variable crops across India & Bangladesh! |
| **`normal` (`Healthy`)** | `~1,215+` (Tamil Nadu) | `~200` (`80%` family split) | `~1,128` (`80%` family split) | **Sample evenly across all 3 sources (`~700–800` fam)** | Prevents Tamil Nadu luminance overfitting & teaches dusk/multi-phone healthy invariance! |

**Required Anti-Shortcut Preprocessing for Multi-Source Training:** Re-decode and apply uniform random JPEG compression (`quality=[55, 95]`), `RandomResizedCrop(224, scale=(0.35, 1.0))` mixed with `30%` aspect-letterbox views, random downscale-blur (`[0.5, 1.0]`), and widened brightness/contrast jitter (`[0.70, 1.30]`, `hue=0`) so `0.074 B/px` Messenger files vs `0.32–0.39 B/px` camera originals cannot be separated by JPEG artifacts!

---

## 3. Final Stage 5.2D Decision

> # **`BLOCKED — OFFICIAL ARCHIVE ACCESS`**

### Exact Evidence & Remaining Blocker
1. **Primary Remaining Blocker (`Official Archive Access`):** The official **IEEE DataPort `10.21227/hz4v-af08`** *Paddy Doctor* dataset (`CC BY 4.0`, Tamil Nadu) is **gated behind an IEEE DataPort subscriber login (`Subscription Required`)** and could not be downloaded programmatically without user credentials. Zero IEEE DataPort archives exist locally on disk.
2. **Why Alternatives Cannot Substitute Right Now:**
   - **Kaggle `paddy-disease-classification.zip`** (`DEFC373E...`) remains bound by **Kaggle Section 7(B)** (`sponsor_clarification_email.md` still unanswered), so matching origin metadata does **not** authorize persistent checkpoints, ONNX export, Colab training, or app integration.
   - **Other Indian open portals** (`ANGRAU`, `PJTSAU`, `ICAR-IIRR`, `KVK`, `AIKosh`, Mendeley `zfwkkdj6dk.2`/`z4hx2v3ywc.2`/`dwtn3c6w6p.1`) either host no public image datasets, have unresolved licenses, or lack collection-location proof; `Sethy et al.` (Odisha) is reserved strictly for external Track A evaluation.
   - **`RiceLeafBD` (`956`) + `RiceLeafDiseaseBD` (`5,022`)** alone exhibit **100% source-to-class confounding for `BLB` (`100%` Messenger-aspect `RiceLeafBD`) vs `Blast` (`100%` `1024×1024` `RiceLeafDiseaseBD`)**, making single-Bangladesh training without the Indian `CC BY 4.0` anchor scientifically unsafe.
3. **Preservation Verified:** `0` models trained, `0` checkpoints/ONNX created, `756`-image Paddy Doctor test split strictly untouched, [`vision.onnx`](file:///C:/Users/guruc/Desktop/cropsense-ai/Cropsense-ai/backend/weights/vision.onnx) untouched, and zero login/WDAC bypasses attempted.

### Next Step Required From User
Download **`paddy-doctor-diseases-medium.zip`** (`480×640`) or **`paddy-doctor-diseases.zip`** (`1080×1440`) using your authorized IEEE DataPort account from `https://ieee-dataport.org/documents/paddy-doctor-visual-image-dataset-automated-paddy-disease-classification-and-benchmarking` into `backend/data/raw_downloads/`, OR provide written Kaggle host clearance for [`sponsor_clarification_email.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/sponsor_clarification_email.md), then run archive SHA-256 verification and Stage 5.2E family-level split freeze.
