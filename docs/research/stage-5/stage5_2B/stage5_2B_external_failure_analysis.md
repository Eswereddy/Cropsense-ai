# Stage 5.2B — External Failure Analysis (`EXP-4.3-P1` Across Odisha & Bangladesh Domains)

**Audit Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2B_External_Failure_Analysis\`  
**Evidence Inputs:** Stage 5.2A [`stage5_2A_final_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/stage5_2A_final_report.md), [`external_evaluation_summary.json`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2A_Model_Recovery/external_evaluation_summary.json), [`stage5_2B_confusion_analysis.json`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2B_External_Failure_Analysis/stage5_2B_confusion_analysis.json), and `validation` / `Track A` / `Track B` prediction CSVs (`0` Paddy Doctor `test` images accessed).

---

## 1. Cross-Domain Performance & Calibration Overview

Despite reproducing Stage 4.4's strong in-domain validation accuracy (**`91.04%`**, macro-F1 **`0.89031`**, Epoch `24`) on Tirunelveli, Tamil Nadu Paddy Doctor imagery, the exact same `MobileNetV3-Small` weights suffer severe cross-domain collapse on both verified `CC BY 4.0` external tracks:

| Evaluation Domain | Support (`n`) | 4-Class Head Acc | Present Macro-F1 | NLL | Multi-Class Brier | 10-Bin ECE | Mean Conf (Correct / Error) | Errors `>= 0.75` / `>= 0.90` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **PD Validation (Tamil Nadu)** | 748 | **0.91043** | **0.89031** | 0.33055 | 0.14803 | **0.04457** | **0.89540** / `0.63245` | `17` / `6` |
| **Track A (`Sethy et al.`, Odisha, 3-Disease)** | 683 | **0.29136** | **0.21689** | **1.52456** | **0.89350** | **0.35530** | `0.59203` / **`0.65606`** *(inverted!)* | **`146`** / **`24`** |
| **Track B (`Mendeley 6A`, Bangladesh Outdoor)** | 118 | **0.51695** | **0.36281** | 1.30084 | 0.66249 | **0.18446** | `0.64926` / `0.58973` | `14` / `5` |

**Key Diagnostic Signal:** Calibration degrades **`8.0×`** on Track A (`ECE: 0.04457 -> 0.35530`) and **`4.1×`** on Track B (`0.04457 -> 0.18446`). On Track A, the model becomes **confidence-inverted** (`mean_confidence_errors = 0.65606 > mean_confidence_correct = 0.59203`): in the highest `[0.9, 1.0]` confidence bin (`26` images), accuracy is just **`7.69%` (`2 / 26`)** (calibration gap `+0.8486`).

---

## 2. Class-by-Class Failure Analysis

### 2.1 Bacterial Leaf Blight (`bacterial_leaf_blight`)
- **In-Domain Baseline (`PD Val`, `n = 75`):** `Recall = 0.74667` (`56 / 75`), `Precision = 0.91803`, `F1 = 0.82353`; `13` missed as `normal` (`mean prob = 0.5996`).
- **Track A Complete Recall Collapse (`n = 96`):** Only **`1 / 96` (`1.04%`)** correctly classified (`F1 = 0.02041`), and across all `683` Track A disease crops, the model predicted `BLB` only **`2` times** (`0.29%` prediction share)!
  - **Where True BLB Went:** **`60 / 96` (`62.50%`)** -> `brown_spot` (`mean assigned prob = 0.69842`, `max = 0.98115`), **`26 / 96` (`27.08%`)** -> `blast` (`mean prob = 0.57219`), **`9 / 96` (`9.38%`)** -> `normal`.
  - **Mean Predicted Probability Vector on True BLB:** `BLB = 0.09913`, `blast = 0.23730`, **`brown_spot = 0.51255`**, `normal = 0.15102`.
  - **Series Breakdown:** `BACTERAILBLIGHT_3` (`1 / 78` = `1.28%`), `BACTERAILBLIGHT_4` (`0 / 18` = `0.00%`).
- **Track B High False-Positive Attraction (`0` true BLB, `22` predicted BLB):** Despite zero true BLB cases in Track B, the model emitted **`22 / 118` (`18.64%`)** false `BLB` predictions — **`12`** on `normal` leaves, **`9`** on `brown_spot` (`mean prob = 0.82953`, `max = 0.98115`), and `1` on `blast` (`0.90648`).
- **Physical Cause:** On Paddy Doctor (`train n=318`), `BLB` images have **`95.84%` green canopy pixels** (full rice clumps with pale leaf-margin streaks). In contrast, Track A's `300×300` cropped `BLB` tiles zoom directly onto yellowed/tan necrotic borders (**`70.34%` green fraction**, blue channel elevated from `0.2202` -> `0.2916`), which mimics Paddy Doctor's browned/tan lesion textures (`brown_spot` and `blast`) rather than PD's green-clump `BLB` appearance. Conversely, darker/sunlit elongated streaks on wide Bangladesh smartphone scenes (`Track B`) trigger overweighted `BLB` logits (`weight = 1.4698`).

### 2.2 Rice Blast (`blast`)
- **In-Domain Baseline (`PD Val`, `n = 267`):** `Recall = 0.91386` (`244 / 267`), `Precision = 0.92776`, `F1 = 0.92075`.
- **Track A (`n = 185`) High Over-Prediction + High Within-Track Variance:**
  - `Recall = 0.43243` (`80 / 185`), **`Precision = 0.20942`** (`80 / 382`), `F1 = 0.28219`. More than half of Track A true `blast` (`98 / 185 = 52.97%`) was predicted as `brown_spot` (`mean prob = 0.64857`), while `blast` simultaneously absorbed **`276 / 402` (`68.66%`) of `brown_spot`** and **`26 / 96` of `BLB`**, making `blast` `55.93%` (`382 / 683`) of all Track A predictions.
  - **Smoking Gun Across Collection Series:** `BLAST_2` achieved **`91.67%` (`11 / 12`)** and `BLAST_4` achieved **`91.67%` (`11 / 12`)**, whereas `BLAST_1` got **`32.50%` (`26 / 80`)**, `BLAST_3` got **`30.77%` (`4 / 13`)**, `BLAST_8` got **`41.07%` (`23 / 56`)**, and `BLAST_9` got **`41.67%` (`5 / 12`)**. This proving variation stems from camera framing/lesion scale and stage differences across field bursts rather than label bugs.
- **Track B (`n = 1`):** `0 / 1` (classified `BLB` at `0.90648`), while `normal` leaves produced `20` false `blast` alarms (`mean prob = 0.56068`).

### 2.3 Brown Spot (`brown_spot`)
- **In-Domain Baseline (`PD Val`, `n = 143`):** `Recall = 0.84615` (`121 / 143`), `Precision = 0.91667`, `F1 = 0.88000` (largest PD validation error was `16 / 143 -> blast`).
- **Track A (`n = 402` — Largest External Disease Pool):**
  - `Recall = 0.29353` (`118 / 402`), `Precision = 0.42754`, `F1 = 0.34808`.
  - **Dominant Failure Mode:** **`276 / 402` (`68.66%`)** misclassified as **`blast`** (`mean assigned prob = 0.66965`, `max = 0.92017`; `48` errors at `>= 0.80` confidence!), with mean predicted probability vector favoring **`blast` (`0.54154`) over true `brown_spot` (`0.32450`)**. `BROWNSPOT_2` (`7/47 = 14.89%`) and `BROWNSPOT_3` (`6/48 = 12.50%`) suffered worst.
- **Track B (`n = 22` across `11` families):** `Recall = 0.31818` (`7 / 22`), `F1 = 0.36842` (`9 / 22 = 40.91%` -> `BLB` at `mean prob = 0.82953`, `5 / 22 -> blast`, `1 / 22 -> normal`).
- **Why `brown_spot <-> blast` Collapses Out-of-Domain:** In zoomed `300×300` patches (`58.4×` lower median Laplacian texture energy than Paddy Doctor `480×640`), oval brown lesions lose surrounding whole-leaf spatial context and scale relative to leaf width, collapsing directly into spindle/lesion `blast` textures learned on Paddy Doctor (where `blast` has `1,179` samples vs `667` `brown_spot`).

### 2.4 Healthy / Normal (`normal`)
- **In-Domain Baseline (`PD Val`, `n = 263`):** `Specificity (Recall) = 0.98859` (`260 / 263`), `Precision = 0.89041`.
- **Track B (`n = 95` images across `32` physical families):**
  - **Overall Specificity:** **`56.84%` (`54 / 95`)**, `Precision = 0.98182` (`54 / 55`), `F1 = 0.72000`.
  - **False Disease Alarm Burden:** **`41 / 95` (`43.16%`)** genuine healthy Bangladesh field captures triggered false disease diagnoses: **`20` `blast`** (`21.05%`), **`12` `BLB`** (`12.63%`), **`9` `brown_spot`** (`9.47%`). At physical-family granularity (`32` healthy families), only **`13 / 32` (`40.6%`)** were all-correct (`22 / 32` majority-correct).
  - **Critical Illumination & Device Stratification Inside Track B (`stage5_2B` verification):**
    - **Daytime GPS-Confirmed Subset (`samsung SM-M325F`, Sirajganj/Rajshahi):** **`12 / 14` (`85.71%`)** healthy specificity (`12 / 15` = `80.0%` overall).
    - **Late-Afternoon Co-Campaign Subset (`Xiaomi M2101K7AG`, Oct 2023 `~16:30–17:32`, `0` GPS):** **`42 / 81` (`51.85%`)** healthy specificity (`49 / 103` = `47.57%` overall)! Because `EXP-4.3-P1` was trained with narrow brightness `[0.85, 1.15]` on brighter Tamil Nadu daytime clumps (`HSV Value = 156.00` for PD `normal` vs `145.85` for PD `blast`), darker late-afternoon Bangladesh healthy canopy (`Track B HSV Value = 139.63`) shifts directly toward PD's darker `blast` luminance prior!
- **Track A False-Normal Rate (`0` Healthy GT, `n = 683` diseased):** `23 / 683` (`3.37%`) predicted `normal` (`9 BLB`, `8 brown_spot`, `6 blast`), acceptable specificity against diseased crops, though `BLB -> normal` (`9/96 = 9.38%`) mirrors Stage 4.5 validation behavior (`13/75 = 17.33%`).

---

## 3. Resolution, Scale, Illumination, Color & Class Imbalance Quantified

Direct pixel measurements from [`stage5_2B_confusion_analysis.json`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2B_External_Failure_Analysis/stage5_2B_confusion_analysis.json) (`4,127` PD `train+val` + `683` Track A + `118` Track B; `0` PD `test` touched):

| Domain Metric | PD Train (`3,379`) | PD Val (`748`) | Track A Odisha (`683`) | Track B Bangladesh (`118`) | Physical Failure Mechanism |
|---|---:|---:|---:|---:|---|
| **Dominant Dimensions** | `480×640` (`99.88%`) | `480×640` (`100%`) | `300×300` (`100%`) | `1200×1600` to `3840×2160` | Full clumps vs zoomed lesions vs wide multi-leaf fields |
| **Aspect / Orientation** | Portrait (`3,375/3,379`) | Portrait (`748/748`) | Square (`683/683`) | `105` portrait / `13` landscape | Fixed framing vs tight crop |
| **`224×224` `[124,116,104]` Pad** | **`25.00%`** constant | **`25.00%`** constant | **`0.00%`** (`0` side bars) | **`29.53%`** (`25%–63.4%`) | CNN relies on border framing / bar geometry |
| **Median Laplacian Sharpness** | **`2,971.66`** | **`2,963.16`** | **`50.86`** (`58.4×` lower!) | **`915.84`** (`3.2×` lower) | Smooth `300×300` crops erase fine PD edge cues |
| **RGB Mean (`[0,1]`)** | `[0.500, 0.592, 0.224]` | `[0.507, 0.610, 0.229]` | `[0.450, 0.568, 0.315]` | `[0.369, 0.545, 0.218]` | `+40.5%` Blue shift in Track A; darker canopy in Track B |
| **HSV Saturation / Value** | `162.02` / `151.50` | `163.79` / `156.08` | **`120.87`** / `147.09` | `156.65` / **`139.63`** | Desaturated Track A & dusk-dimmed Track B (`139.6 < PD blast 145.9`) |
| **Green Canopy Fraction** | **`0.9319`** (`BLB: 0.9584`) | **`0.9453`** | **`0.7900`** (`BLB: 0.7034`) | **`0.9512`** | Track A crops remove healthy canopy context around lesions |

### Effect of Class Imbalance & `EXP-4.3-P1` Loss Design
- PD training distribution is `BLB: 318 (9.41%)`, `brown_spot: 667 (19.74%)`, `blast: 1,179 (34.89%)`, `normal: 1,215 (35.96%)` with sqrt weights `[1.4698, 0.7633, 1.0149, 0.7520]` and `label_smoothing = 0.05`.
- Because `BLB` (`318`) represents far fewer distinct clump appearances under a single Tamil Nadu survey protocol, its learned `MobileNetV3-Small` decision boundary overfits to PD-specific full-clump framing while failing to capture cross-scale BLB lesions in Track A (`1.04%` recall), whereas `blast` (`1,179`) becomes the default out-of-distribution sink on both blurred lesions (`55.93%` of Track A outputs) and dark outdoor leaves (`20/41` Track B Healthy false alarms).
- Additionally, `label_smoothing = 0.05` calibrated in-domain predictions cleanly (`val ECE = 0.04457`), **without** protecting out-of-domain logits from miscalibration (`Track A ECE = 0.35530`, `Track B ECE = 0.18446`; Stage 5C temperature scaling was never fitted/applied here).

---

## 4. Conclusion of Failure Forensics

The external performance collapse from **`91.04%` (PD Val) -> `29.14%` (Track A Odisha) / `51.69%` (Track B Bangladesh)** is driven cleanly by **multi-factor physical domain shift**:
1. **Framing & Scale Mismatch (`58.4×` sharpness + `25%` vs `0%` padding + `0.958` vs `0.703` BLB greenness)** between full-clump `480×640` Paddy Doctor photos and zoomed smooth `300×300` Odisha lesion tiles.
2. **Illumination & Camera Tone Shift** (`+40.5%` Blue & desaturated HSV `120.9` in Odisha; dusk-dimmed `HSV V=139.6` late-afternoon `Xiaomi` fields causing `48.15%` false disease rate in Bangladesh Healthy).
3. **Single-Region, Imbalanced Training Exposure (`318` Tamil Nadu BLB samples)** without multi-domain, multi-scale, or OOD calibration defenses.
