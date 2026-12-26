# Stage 5.1 — Final Four-Class Rice Model Status & Blocker Assessment

**Target Taxonomy:** `bacterial_leaf_blight`, `blast`, `brown_spot`, `normal`  
**Architecture Evaluated:** `MobileNetV3-Small` (`224 × 224` RGB letterboxed)  
**Stage 5.1 Decision:** **`BLOCKED — LICENSING & COMPATIBLE FOUR-CLASS DATASET GATE`**

---

## 1. Two Independent Reasons Persistent Final Model Training Is Blocked

### A. Licensing Gate on Paddy Doctor (`4,883`-Image 4-Class Benchmark)
- Stages `4.1` and `4.4` (`EXP-4.3-P1`) already demonstrated promising validation performance on the leakage-free Stage 2.7 split (`val_accuracy = 91.04%`, `val_macro_f1 = 89.03%`, `val_macro_roc_auc = 0.97407`), **strictly in RAM only**.
- Per **Stage 5.0** (`stage5_0_licensing_clearance.md`), Kaggle Paddy Disease Classification Section 7(B) restricts distribution/transmission of Competition Data and potentially derived competition artifacts pending sponsor clarification. Under Project Rules (`Save the final checkpoint only when licensing permits and storage is authorized`), persisting a final deployable Paddy Doctor checkpoint is **prohibited**.

### B. Incompatibility / Incompleteness Across Currently Cleared `CC BY 4.0` Rice Datasets
Every non-Paddy-Doctor dataset currently available on disk fails one or more Stage 5.1 four-class requirements:

| Candidate Source / Combination | Four Classes Present? | Outdoor Domain Consistency | License Cleared? | Why Blocked for Final Training |
|---|---|---|---|---|
| **Sethy et al. (`10.17632/fwcj7stb8r.2`) alone** | **No** (`BLB=96`, `Blast=185`, `Brownspot=402` families; **`Healthy = 0`**) | `100%` `300×300` cropped squares | Yes (`CC BY 4.0`) | Missing `Healthy / normal` (`0` images) |
| **Sethy et al. + Mendeley Stage 6A Healthy (`10.17632/n8jpkpfz5p.1`)** | Nominal 4 classes | **FATAL CONFOUNDER** (`100%` `300×300` `0%` pad Odisha diseases vs `0%` square `30.63%` pad Bangladesh full-frame Healthy) | Yes (`CC BY 4.0`) | Pooling creates letterbox/resolution/geography shortcut (`Stage 4.8` prohibited) |
| **Mendeley 10-Class Stage 3 (`n8jpkpfz5p.1`) alone** | Nominal 4 classes (`1,081` dev imgs) | **`76.04%` (`822/1,081`) white-paper studio** (`97.76%` of dev BLB is studio; only **`5`** outdoor BLB) | Yes (`CC BY 4.0`) | Severe studio-background shortcut (`Stage 6B` verified) |
| **ICAR `Rice_V1_Clean`** | **No** (`Blast = 0`) | Outdoor field (`48` Healthy) | **No (`UNRESOLVED`)** | Missing `Blast`, unresolved AIKosh license |

---

## 2. Work Completed & Preserved Instead of Training a Misleading Model
- Completed full **Stage 2.7** family-reconstructed Paddy Doctor splits (`4,883` images, `1,723` families, `0` leak).
- Completed **Stage 4.1** & **Stage 4.4 (`EXP-4.3-P1`)** reproducible CPU validation experiments (`85.68% -> 89.03%` val macro-F1), audited in Stages `4.2` & `4.5`.
- Completed **Stage 4.7** official Mendeley `.7z` + `SIFT-800` family audit (`683` canonical disease families).
- Completed **Stage 4.8** two-track external dataset audit (`frozen_external_manifest.csv`, `801` rows).
- Refused to fabricate a `Healthy` class, pool incompatible domains, or persist unauthorized weights.
