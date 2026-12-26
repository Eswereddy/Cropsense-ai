# Stage 5.2B — AP/Telangana Dataset Audit & Multi-Domain Training Redesign

**Audit Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2B_External_Failure_Analysis\`  
**Sources Verified:** Stage 4.6/4.7/4.8/5.1 local registries, Mendeley Data API metadata (`Stage 4.8`), and `2026-12-23` live web checks across Mendeley Data, IEEE DataPort, Zenodo, Figshare, *Data in Brief*, ANGRAU, PJTSAU, and ICAR-IIRR.

---

## 1. Andhra Pradesh & Telangana Rice Field Dataset Availability Audit (Task 7)

**Empirical Finding:** Across all searched repositories and national research portals, **zero verified, openly licensed, provenance-documented Andhra Pradesh or Telangana outdoor rice-leaf field image datasets exist publicly.**

| Candidate / Institution | Origin Claim vs. Provenance Proof | License Status | 4-Class Scope | Audit Verdict |
|---|---|---|---|---|
| **ANGRAU (Maruteru / Bapatla), PJTSAU (Telangana), ICAR-IIRR (Rajendranagar)** | Institutions publish papers citing AP/Telangana pathology trials, but host **no public standalone `CC BY` leaf-image dataset repository** on Zenodo, Figshare, Mendeley, or institutional portals. | Not publicly licensed/hosted | `0` accessible open images | **NO PUBLIC DATASET AVAILABLE** |
| **Mendeley `10.17632/zfwkkdj6dk.2`** (*Shivaprasad Namala*, SR Univ., Warangal, Telangana; `8.67 GB`) | Author affiliation is Telangana, **but dataset metadata (`Stage 4.8` `mendeley_api_registry.json`) provides ZERO capture geography, camera, date, or field protocol**, uses generic boilerplate text, and mirrors Bangladesh 10-class folder taxonomy (`Neck Blast`, `Rice Hispa`, `Sheath Blight`). | Claims `CC BY 4.0` | Unverified; cannot treat author affiliation as Telangana proof | **REJECTED UNLESS COLLECTION PROVENANCE VERIFIED** |
| **ICAR `Rice_V1_Clean`** (`Rice_and_Maize_Dataset.zip` via AIKosh) | Indian origin (`ICAR`), `144` unique (`46 BLB`, `50 Brown Spot`, `48 Healthy`, `0 Blast`), **but `0` state/district/variety metadata, `0` GPS**, and login-gated AIKosh portal with zero ZIP license file. | **`UNRESOLVED`** (no license text; login-gated) | Missing `Blast` (`0`) | **EXCLUDED / ON HOLD** |
| **`Project-AgML` (`HuggingFace`)** | Falsely claims Aman 2025 Bangladesh iPhone 12 Pro captures. Stage 5.1 caught **`236` SIFT leaks vs Paddy Doctor** (`<= 756` inliers) + **`36` SIFT leaks vs Sethy et al.** | Disqualified (fabricated provenance) | Leaks train/eval benchmarks | **DISQUALIFIED** |
| **Paddy Doctor (`Kaggle` / `IEEE DataPort 10.21227/hz4v-af08`)** | Verified **Tirunelveli, Tamil Nadu, India** (`4,883` clean, `1,723` families). Zero AP/Telangana samples. | Kaggle Sec 7(B) restricted (`CC BY 4.0` on IEEE DataPort unverified locally) | All 4 targets (`BLB, Blast, Brown Spot, Normal`) | **TAMIL NADU ONLY (License/Retention Gated)** |
| **Sethy et al. (`10.17632/fwcj7stb8r.2`)** | Verified **Sambalpur & Bargarh, Odisha, India** (`683` SIFT families, `0` overlap vs PD). | **`CC BY 4.0`** Verified | `BLB (96), Blast (185), Brown Spot (402)` (`0 Normal`) | **ODISHA EXTERNAL BENCHMARK ONLY** |

### Verified Public International `CC BY 4.0` Multi-Domain Candidates (Non-Indian)
If authorized later for **cross-domain training diversity** (subject to user browser download + full Stage 4.7-grade SHA-256 + pHash + SIFT leakage deduplication against all held-out evaluation sets):
1. **`RiceLeafDiseaseBD` (`10.17632/86s4jzj2m4.3`)** — Gazipur, Dhaka, Bangladesh (`Summer 2025`, CMF Phone 2 Pro & Pixel 5, `1024×1024` outdoor RGB, `CC BY 4.0`, covers `Healthy`, `Blast`, `Brown Spot`; `0 BLB`, `5.63 GB`).
2. **`RiceLeafBD` (`10.17632/kx9rx8p2mz.1`)** — Sylhet & Dhaka, Bangladesh (`Amon` season, smartphone RGB, `CC BY 4.0`, `252 Healthy + 417 BLB + 356 Brown Spot`; `0 Blast`, `497.9 MB`).
3. **`Mendeley Stage 3` Clean Outdoor Subset (`10.17632/n8jpkpfz5p.1`)** — ONLY if strictly filtered by pixel/visual audit to remove the **`47 / 94` (`50%`) white-paper studio contaminants** caught in Stage 4.8 (leaves `5` outdoor BLB, `123` Blast, `37` Brown Spot, `~47` Healthy; keeps Stage 6A `118` strictly held out).

### Mandatory Primary Collection Plan for Real AP & Telangana Generalization
Because no open-access AP/Telangana dataset exists, true regional validation (and `IR20` / `BPT 5204 Samba Mahsuri` / `MTU 1010` / `RNR 15048` varietal generalization) requires a **controlled primary smartphone collection protocol**:
- **Target Districts:** East/West Godavari / Krishna (`AP`) + Nalgonda / Karimnagar / Warangal (`Telangana`), across Kharif & Rabi seasons, **supervised by ANGRAU / PJTSAU / KVK agronomists** for ground-truth disease confirmation (`BLB`, `Blast`, `Brown Spot`, `Healthy`).
- **Capture SOP (`Anti-Bias Rules`):** At least **2 lighting windows** (morning sun + overcast/late-afternoon `16:00–17:30`), **2 camera distances per clump** (full-clump view + close leaf/lesion macro view), embedded `EXIF GPS` + `device` + `variety` + `physical clump ID`, zero white-paper cutouts, and `>= 100` unique clumps per class (`>= 400` clumps total) split strictly by **physical field/clump** so test metrics are unconfounded.

---

## 2. Scientifically Justified Multi-Domain Training Redesign (Task 9)

Do **not** re-run single-source Tamil Nadu tuning (`EXP-4.3-A1` or `EXP-4.3-A2` alone) expecting Odisha/Bangladesh generalization — Stage 5.2A proved the bottleneck is **domain, framing, and illumination coverage**. Once licensing clearance is resolved, implement the following controlled **Stage 6.0 Multi-Domain Redesign**:

1. **Multi-Domain Source Partitioning (`Zero Benchmark Contamination`):**
   - **Preserve True Held-Out External Benchmarks:** Keep [`frozen_external_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/frozen_external_manifest.csv) `Track B` (`118` Bangladesh outdoor images / `44` families) and a **stratified family-held-out `50%` slice of `Track A` Odisha (`>= 340` families)** (OR keep all `683` Track A untouched if training uses `PD + IEEE DataPort/RiceLeafBD + RiceLeafDiseaseBD`) completely separate from training so external domain transfer remains honestly measurable.
   - **Deduplication Gate Before Any Merge:** Run Stage 4.7-grade `SHA-256 + D4 pHash + SIFT-800` across *every* combined source (`0` exact or physical-family cross-split leakage) and exclude `100%` of white-sheet studio captures.
2. **Scale- & Framing-Invariant Preprocessing Pipeline:**
   - Replace constant `25%` letterbox side bars during training with **mixed-view `RandomResizedCrop(224, scale=(0.35, 1.0), ratio=(0.75, 1.33))` (`p = 0.70`) + padded letterbox (`p = 0.30`)**, forcing `MobileNetV3-Small` (or `ConvNeXt-Tiny` / `EfficientNet-B0` comparison ablation) to learn both full-clump context and cropped `300×300`-scale lesions cleanly.
   - Add **multi-frequency & illumination robustness** during training: mild random downscale-upsample blur (`[0.5, 1.0]`, `p = 0.25`), wider `brightness [0.70, 1.30]`, `contrast [0.75, 1.25]`, `saturation [0.75, 1.25]`, and optional random RGB white-balance gain perturbation (`±10%`), while **preserving `hue_jitter = 0`**.
3. **Physical-Family-Balanced Sampling & Loss Calibration:**
   - Use **`WeightedRandomSampler` inversely proportional to `reconstructed_family_size × sqrt(class_count)`** + **source-domain balancing** so minority `BLB` (`9.4%` in PD) and smaller multi-domain sources are sampled evenly without burst-clump memorization.
   - Train with **CrossEntropyLoss (`label_smoothing = 0.05`) + backbone warmup / cosine decay**, followed by **mandatory post-hoc Temperature Scaling** on the multi-domain validation split (mirroring Stage 5C `T = 1.795764`) to eliminate overconfident OOD failures (`Track A ECE 0.355 -> target < 0.10`) plus an explicit **abstention / low-confidence OOD warning threshold**.
4. **Sealed Test Protection:**
   - Keep the **`756`-image Paddy Doctor `test` split locked and unaccessed** until ONE cleared multi-domain candidate surpasses `validation` criteria across multi-scale crops AND outdoor Healthy specificity (`>= 85%` target vs current `56.84%`).
