# Stage 4.6 — External Rice Dataset Discovery and Suitability Audit: Final Report

**Project:** CropSense-XAI — Rice Disease Classification (`MobileNetV3-Small`, 4-Class)  
**Target Classes:** `bacterial_leaf_blight` (`BLB`), `blast` (`Leaf_Blast`), `brown_spot` (`Brown_Spot`), `normal` (`Healthy`)  
**Audit Date:** 2026-12-21  
**Output Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage4_6_External_Dataset_Audit\`

---

## Final Audit Decision

> **`CANDIDATE IDENTIFIED — ADDITIONAL VERIFICATION REQUIRED`**

---

## 1. Executive Summary of Audit Evidence

1. **Zero Out-of-the-Box Complete 4-Class External Dataset Exists:**  
   Across all inventoried local raw archives (`backend/data/raw_downloads/` and `C:\Users\guruc\Downloads\`), curated audit workspaces (`Rice_V1_Mendeley_Stage3/`, `Rice_V1_Clean/`), and Stage 7A registry candidates, **no single independent, properly licensed dataset covers all four target classes under real-world outdoor RGB conditions**, and **zero public labeled datasets originate from Andhra Pradesh or Telangana** (`SRC-09`).
2. **Primary Multi-Disease Indian Candidate (`EXT-01` — Sethy et al. / `archive2.zip`):**  
   Offers **`3,486` exact-unique field patches** (`4,624` raw before removing `1,138` intra-archive duplicate copies) across **`BLB` (`1,326`), `Blast` (`960`), and `Brown Spot` (`1,200`)** collected in **Sambalpur and Bargarh, western Odisha, India** — with **`0` exact SHA-256 and `0` D4 pHash `<= 3` overlap against Paddy Doctor (`4,901`)**.  
   *Additional Verification Required before use:* (a) verify/download the official Mendeley v2 archive (`10.17632/fwcj7stb8r.2`, `CC BY 4.0`) because Kaggle `archive2.zip` lacks an internal `LICENSE` file and includes `156` `RGBA` files (`108` BLB, `48` Brown Spot); (b) run SIFT/perceptual family clustering across `300 × 300` patches so correlated same-leaf crops are not treated as independent observations; (c) enforce removal/reporting of `16` exact SHA-256 overlaps with Mendeley 10-Class if ever reported alongside Mendeley; and (d) account for **`Healthy = 0`**.
3. **Immediately Available Partial International OOD Track (`EXT-02` — Mendeley Stage 6A Provenance-Held-Out):**  
   Contains **`118` verified `field_natural` outdoor smartphone captures across `44` physical families** (`CC BY 4.0`, `0` overlap with Paddy Doctor `4,901`): **`95` `Healthy`, `22` `Brown_Spot`, `1` `Leaf_Blast`, and `0` `BLB`**, split between `15` EXIF GPS-confirmed Sirajganj/Rajshahi Bangladesh captures (`samsung SM-M325F`) and `103` co-campaign Bangladesh captures (`Xiaomi M2101K7AG`).  
   *Optional supplementary outdoor subset (`EXT-03`):* Mendeley Stage 3 `field_natural` (`259` images: `123` `Leaf_Blast`, `94` `Healthy`, `37` `Brown_Spot`, **`5` `BLB`**), strictly excluding its `822` `white_paper_studio` sheets (`97.76%` of Mendeley dev `BLB`). Even combining Stage 6A + Stage 3 `field_natural` yields only **`5` outdoor `BLB` images**.
4. **Excluded / Disqualified Sources:**  
   - **ICAR `Rice_V1_Clean` (`EXT-04`):** Missing `Leaf_Blast` (`0`), no state/district attribution, no SIFT clustering, and **unresolved AIKosh license** (login-gated).
   - **Paddy Doctor `test_images/` (`3,469`), `excluded_6_classes` (`5,461`), & IEEE DataPort Superset (`16,225`):** Same collection domain (`24` exact & `241` D4 `<= 3` overlaps inside `test_images/`).
   - **Kaggle Compilations (`archive (1).zip`, `archive4.zip`, `archive.zip`, `archive6.zip`):** High cross-archive duplication (`246` exact / `702` D4 `<= 4` overlaps between `archive (1).zip` and `archive2.zip`) and unverified licenses.
   - **Thermal IR (`archive5.zip`) & PlantDoc (`archive3.zip`):** Modality mismatch (`FLIR` thermal IR, `0` Brown Spot) or `0` Rice images.
   - **Studio White-Sheet Sets (`Prajapati UCI`, Mendeley `white_paper_studio`):** Severe domain shift (established in Stage 6B) unsuitable for outdoor field claims.

---

## 2. Deliverable Files Created (`CropSense_Rice_Stage4_6_External_Dataset_Audit/`)

1. `existing_dataset_inventory.md` — Read-only inventory of all local archives, curated directories, and Stage 7A registry datasets.
2. `external_dataset_candidates.csv` — Machine-readable comparison table across all 12 evaluated candidates (`EXT-01` through `EXT-12`).
3. `dataset_provenance_review.md` — Regional provenance verification (Odisha vs. Bangladesh GPS/co-campaign vs. Tamil Nadu vs. AP/Telangana gap).
4. `class_compatibility_report.md` — 4-class coverage matrix, `RGBA` format notes, studio vs. field separation, and composite domain-cue warnings.
5. `duplicate_and_leakage_risk_report.md` — SHA-256, D4 pHash, and SIFT family-clustering overlap audit against Paddy Doctor (`4,901`) and inter-archive duplicates.
6. `licensing_and_usage_review.md` — License and research-usage constraints (`CC BY 4.0`, Kaggle `archive2.zip` missing license, AIKosh unresolved, Paddy Doctor Sec 7(B) local-only rule).
7. `recommended_external_dataset.md` — Recommended two-track external protocol (`EXT-01` Odisha disease track pending verification + `EXT-02` Stage 6A outdoor specificity track) and explicit rejection list.
8. `stage4_6_final_report.md` — Consolidated Stage 4.6 summary and final audit decision.

---

## 3. Protection & Scope Compliance Confirmation

- **Strict Read-Only Discovery Audit:** Zero models trained, zero inference executed, zero persistent weights created (`0` checkpoints saved).
- **Zero Dataset or Code Mutation:** No ZIP archives were extracted, moved, renamed, or modified; `frozen_clean_baseline_4883_manifest.csv` (`D29BF9E8A2107B794A3209378593744732CA175DA03968ECD33D6218E03589C5`) and `paddy-disease-classification.zip` (`DEFC373E450DFF931459534E5E10E532A3C61336AB57C02972D6640D33156943`) remain untouched, the old `756`-image Paddy Doctor test split was not reopened or evaluated, and no production CropSense-XAI files or Git history were modified.
- **No External Validation Claimed:** Stage 4.6 establishes candidate readiness and pre-evaluation verification requirements only; actual external model validation remains pending future authorization.

---

## 4. Recommended Next Actions (Pending User Approval)

1. Verify / download the official Mendeley v2 archive for Sethy et al. (`10.17632/fwcj7stb8r.2`, `CC BY 4.0`), inspect `RGBA` files vs. Kaggle `archive2.zip`, and run read-only **SIFT physical-family clustering** on its `3,486` exact-unique patches to establish family-grouped Indian disease evaluation sets.
2. Confirm AIKosh login-gated license terms if ICAR `Rice_V1_Clean` (`BLB`, `Brown_Spot`, `Healthy`) is ever desired as a supplementary Indian institutional test.
3. For genuine **Andhra Pradesh & Telangana** validation (and `IR20 BLB` variety gap closure identified in Stage 4.2/4.3), plan a dedicated primary smartphone field collection protocol across AP/Telangana rice fields.
