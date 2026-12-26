# Stage 5.1 — Duplicate & Family Clustering Audit

Covers **both** our Stage 5.1 forensic inspection of `Project-AgML/rice_leaf_disease_classification_bd` *(audited and subsequently DISQUALIFIED)* **and** consolidated Stage 2.7 / 4.7 / 4.8 clean family records.

| Dataset Audited | Raw Target 4-Class Images | Corrupt Files | Exact `SHA-256` Unique | Intra-Dataset Duplicate Copies Removed | Reconstructed SIFT/EXIF Families | Disposition |
|---|---:|---:|---:|---:|---:|---|
| **Paddy Doctor (`Stage 2.7`)** | `4,946` | `0` | `4,901` (`4,883` QA-clean) | `45` exact + `18` QA outliers | **`1,723`** | Baseline RAM-only split (`3,379`/`748`/`756`); `Sec 7(B)` gated |
| **Sethy et al. (`Stage 4.7`)** | `4,624` *(3 diseases)* | `0` | `3,486` | `1,138` exact copies | **`683`** (`96` BLB, `185` Blast, `402` Brown_Spot) | Track A External (`CC BY 4.0`, `0` Healthy) |
| **Mendeley Stage 6A (`Stage 4.8`)** | `118` *(3 classes; `0` BLB)* | `0` | `118` | `0` | **`44`** (`32` Healthy, `11` Brown_Spot, `1` Blast) | Track B External (`CC BY 4.0`, `0` BLB) |
| **ICAR `Rice_V1_Clean` (`Healthy`)** | `50` (`48` clean `Healthy`) | `0` | `48` | `2` exact copies | **`46`** (`2` SIFT edges `14–15`) | Excluded (unresolved license; `0` Blast) |
| **Audited & Rejected `AgML_BD`** | `549` *(+ `224` non-target)* | `0` | `528` | `21` exact copies | **`443`** (`94` SIFT edges; `1` cross-class conflict) | **DISQUALIFIED** (`236` PD + `36` Sethy overlaps found) |
