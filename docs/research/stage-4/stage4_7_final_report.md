# Stage 4.7 — Official Odisha Dataset Verification: Final Report

**Project:** CropSense-XAI — Rice Disease Classification (`MobileNetV3-Small`, 4-Class)  
**Audit Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit\`  
**Execution Date:** `2026-12-21`

---

## Final Stage 4.7 Decision

> **`SOURCE VERIFIED WITH LIMITATIONS`**

*(Not `INCOMPLETE`, not `LICENSE OR PROVENANCE UNRESOLVED`, and not `LEAKAGE RISK IDENTIFIED`: the official Mendeley source and `CC BY 4.0` license are fully verified, all `5,932` files are byte-identical to `archive2.zip` with `0` corrupt files, and `0` cross-dataset leakage exists against Paddy Doctor `train+validation`; **however**, `0` Healthy images exist, target disease files are `100%` pre-cropped `300×300` patches including `156` PNG-in-`.jpg` `RGBA` files and `432` Photoshop-saved files, and SIFT clustering reveals `4,624` target disease files collapse to just **`683` SIFT image families** — **`96` `BLB`, `185` `Blast`, `402` `Brownspot`**.)*

---

## 1. Key Verification Outcomes

1. **Official Source & Hash Verification ([`official_source_verification.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/official_source_verification.md)):**
   - Verified `DOI: 10.17632/fwcj7stb8r.2` (*Rice Leaf Disease Image Samples*, Version 2, `2024-07-18`, Prabira Kumar Sethy, Sambalpur University; 2020 *Comput. Electron. Agric.* paper citing Sambalpur & Bargarh, Odisha).
   - Outer Mendeley download (`Rice Leaf Disease Image Samples.zip`, `179,406,894` B, `SHA-256: B15075716E917A5BB020F06F6FBEB6186913CF4F5C24639D51202F681DB76A48`) unpacked inner **`Rice Leaf Disease Images.7z`** (`179,355,409` B), matching the official Mendeley API checksum **`B2D5FBEF5A8EF6ADEFA04A83BE7EE5150091F412D40162ECDF9FD2B1B5E24AAF`** verbatim.
   - Outer archives (`.zip` containing `.7z` vs. Kaggle `archive2.zip`) are **not byte-identical**, **but all `5,932 / 5,932` extracted image files are 100% byte-identical (`same_sha=5932, diff_sha=0`)** to Kaggle `archive2.zip`.
2. **License & Usage ([`license_and_permissions_review.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/license_and_permissions_review.md)):**
   - Official Mendeley `data_licence` confirmed as **`CC BY 4.0`** (Creative Commons Attribution 4.0 International), permitting academic research, local evaluation, and attribution-compliant use.
3. **Integrity, Duplicates & Formats ([`archive_integrity_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/archive_integrity_report.md), [`image_quality_and_format_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/image_quality_and_format_report.md)):**
   - `5,932` total files, **`0` corrupt** (`4,624` target 3-disease files -> **`3,486` exact SHA-256 unique** + `1,138` exact duplicate copies; `1,308` non-target `Tungro`; **`0` `Healthy`**).
   - **Important Format Discovery:** **`156` `RGBA` files** (`108` `Bacterialblight`, `48` `Brownspot`) have **`89 50 4E 47` PNG magic bytes inside `.jpg` extensions** (`min_alpha = 255`), and `432` `Bacterialblight` files carry `Adobe Photoshop CC (Windows)` EXIF tags with **`0` embedded GPS coordinates**.
   - **Dimension Constraint:** `100%` (`4,624 / 4,624`) of the 3 target diseases are **`300 × 300`** crops.
4. **SIFT Image-Family Clustering ([`sift_matching_methodology.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/sift_matching_methodology.md), [`sift_cluster_visual_review.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/sift_cluster_visual_review.md)):**
   - Evaluated `85,323` candidate pairs (`D4 pHash <= 14` + same-batch index + `512`-word BoVW top-`15`/cross-class top-`5`) via `SIFT-800` + RANSAC Affine/Homography + `warped_ncc`.
   - Linked **`25,169` verified edges** (`22,975` transformed copies + `1,549` overlapping crops + `645` batch/leaf links; **`0` cross-class links**) collapsing **`4,794` SHA-256-unique files into `755` SIFT families** (`683` across target diseases: **`96` `BLB`**, **`185` `Blast`**, **`402` `Brownspot`**; max `54` variants of a single BLB leaf).
5. **Cross-Dataset Leakage Audit ([`cross_dataset_leakage_audit.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/cross_dataset_leakage_audit.md)):**
   - Checked strictly against Paddy Doctor `train` (`3,379`) + `validation` (`748`) = **`4,127` images** (`756` `test` images **strictly excluded and untouched**): **`0` exact SHA-256 overlaps**, minimum `D4 pHash = 10` (`0` pairs `<= 8`), and **`0` SIFT `>= 12` hits** across `22,462` evaluated cross-dataset candidate pairs (`max inliers = 6`, `max warped_ncc = 0.0`).

---

## 2. All Stage 4.7 Deliverables Created (`13` Required Reports + Visual Evidence)

1. [`official_source_verification.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/official_source_verification.md)
2. [`license_and_permissions_review.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/license_and_permissions_review.md)
3. [`archive_integrity_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/archive_integrity_report.md)
4. [`image_inventory.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/image_inventory.csv) (`5,932` rows)
5. [`image_quality_and_format_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/image_quality_and_format_report.md)
6. [`sift_matching_methodology.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/sift_matching_methodology.md)
7. [`sift_pairwise_match_evidence.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/sift_pairwise_match_evidence.csv) (`46,059` rows)
8. [`sift_image_family_mapping.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/sift_image_family_mapping.csv) (`5,932` rows)
9. [`sift_family_distribution.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/sift_family_distribution.csv) (`755` rows)
10. [`sift_cluster_visual_review.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/sift_cluster_visual_review.md) (+ `3` PNG contact sheets under `visual_evidence/`)
11. [`cross_dataset_leakage_audit.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/cross_dataset_leakage_audit.md) (+ `cross_dataset_top_candidates.csv`)
12. [`external_evaluation_suitability.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/external_evaluation_suitability.md)
13. [`stage4_7_final_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/stage4_7_final_report.md)

---

## 3. Protection Check & Transition to Stage 4.8

- **Safety & Protection Verification:** `0` persistent model weights created, `0` training/evaluation executed, `0` changes to `backend/data/raw_downloads/Rice Leaf Disease Image Samples.zip`, `0` changes to Stages `4.1–4.6` or CropSense-XAI source code, and the `756`-image Paddy Doctor `test` split remained untouched.
- **Stage 4.8 Dependency / Blocker:** Because Stage 4.7 confirmed `Healthy = 0` in `10.17632/fwcj7stb8r.2`, **Stage 4.8** must verify and incorporate an independent, legally usable outdoor RGB `Healthy` (`normal`) source (and resolve cross-source aspect/resolution compatibility and cross-source duplicates) before any external dataset can be frozen.
