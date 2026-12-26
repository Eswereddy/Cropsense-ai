# Stage 5.1 — Cross-Dataset Leakage & Provenance Forensic Audit

**Evidence Artifacts:** [`agml_cross_hits.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_1_Final_Dataset/visual_evidence/agml_cross_hits.png), [`check_agml_leakage.py`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_1_Final_Dataset/check_agml_leakage.py), `stage5_1_audit_summary.json`.

---

## 1. Forensic Rejection of `Project-AgML/rice_leaf_disease_classification_bd` (`IoT-RiceMobileNet`)

While its HuggingFace metadata claims self-collected `Aman 2025` Bangladesh `iPhone 12 Pro` photography under `CC BY 4.0`, our automated cross-source verification exposed heavy undisclosed reuse of Paddy Doctor and Sethy et al. imagery resized to `480 × 640`:

| Comparison Pair | `SHA-256` Exact Overlap | `D4 <= 6` Pairs | `D4 <= 12` Pairs | Verified `SIFT-800 >= 14` Geometric Matches | Max SIFT Inliers | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`AgML_BD` (`528`) vs. Paddy Doctor `train+val` (`4,127`)** | `0` *(re-encoded `480×640`)* | **`105`** | **`258`** | **`236`** | **`756`** (`D4 = 0`) | **SEVERE LEAKAGE — DISQUALIFIED** |
| **`AgML_BD` (`528`) vs. `Sethy et al.` Track A (`683`)** | `0` *(resized from `300×300` -> `480×640`)* | **`105`** | **`117`** | **`36`** | **`94`** (`D4 = 0`) | **SEVERE LEAKAGE — DISQUALIFIED** |

Representative verified examples visually inspected in `agml_cross_hits.png`:
- `BD25-0652` (`normal`) == Paddy Doctor `train_images/normal/101256.jpg` (`D4 = 0`, `756` SIFT inliers)
- `BD25-0547` (`normal`) == Paddy Doctor `train_images/normal/100253.jpg` (`D4 = 0`, `755` SIFT inliers)
- `BD25-0707` (`bacterial_leaf_blight`) == Paddy Doctor `train_images/bacterial_leaf_blight/109972.jpg` (`D4 = 0`, `753` SIFT inliers)
- `BD25-0696` (`bacterial_leaf_blight`) == Sethy Track A `EXT-TRKA-0002` (`D4 = 0`, `94` SIFT inliers)

*(Note: By contrast, our clean external Stage 4.8 tracks — `Track A Sethy` vs `Paddy Doctor train+val` and `Track B Mendeley Stage 6A` vs `Paddy Doctor train+val` — have `0` SIFT `>= 12` hits and `0` `D4 <= 8` matches.)*
