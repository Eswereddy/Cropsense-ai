# Stage 5.2D — Official IEEE DataPort vs. Local Kaggle Paddy Doctor Comparison

**Output Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2D_Indian_Anchor\`  
**Verification Date:** `2026-12-23`

---

## 1. Archive Availability Check on Disk

Scanned `C:\Users\guruc\Downloads\` and `C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\raw_downloads\` on `2026-12-23`:
- **Official IEEE DataPort `10.21227/hz4v-af08` files present locally:** **`0`** (no `paddy-doctor-diseases*.zip` downloaded or staged locally).
- **Existing Kaggle archive present locally:** `C:\Users\guruc\Downloads\paddy-disease-classification.zip` (`1,093,378,623` bytes, verified `SHA-256: DEFC373E450DFF931459534E5E10E532A3C61336AB57C02972D6640D33156943`).

---

## 2. Verified Specification Comparison (Metadata Observed vs. Unverified Archive Bytes)

| Comparison Dimension | Official IEEE DataPort (`10.21227/hz4v-af08`) | Local Kaggle Archive (`paddy-disease-classification.zip`) | Verification Status |
|---|---|---|---|
| **Originating Authors & Field Site** | Petchiammal A. et al., Tirunelveli, Tamil Nadu, India (`CAT S62 Pro`) | Same collection campaign (Kaggle competition subset) | Documented match (`dataset.md`, IEEE page) |
| **Declared Dataset License** | **`CC BY 4.0`** (`https://creativecommons.org/licenses/by/4.0/`) | Competition Rules **Sec 7(A)** + `CC BY 4.0` + **Sec 7(B) precedence** | **NOT legally equivalent** until official IEEE archive is downloaded directly under `CC BY 4.0` |
| **Portal Access Requirement** | **`Subscription Required`** (IEEE DataPort account login) | Kaggle Competition Rules acceptance | **IEEE archive NOT accessible without user login** |
| **Published Image Coverage** | `16,225` cleaned images (`13` classes) across `1080×1440` (`~4.7 GB`), `480×640` (`~1.24 GB`), `256×256` (`~323 MB`) | `10,407` labeled `train` (`10` classes, `480×640`) + `3,469` unlabeled `test_images/` (`4,883` clean 4-class baseline) | Published scope differs (`16,225` vs `10,407` + `3,469`) |
| **Outer Container SHA-256** | **Unavailable — Archive not downloaded** | `DEFC373E450DFF931459534E5E10E532A3C61336AB57C02972D6640D33156943` | **Pending user IEEE download** |
| **Image File-Level SHA-256 Overlap** | **Unavailable — Cannot compare without official archive** | Known `4,901` exact-unique 4-class images (`4,883` clean, `756` test **SEALED**) | **Pending user IEEE download** |
| **Dimension & Perceptual (D4/SIFT) Matching** | **Unavailable — Cannot compare without official archive** | Known `99.88%` `480×640` (`3,375/3,379` train, `748/748` val) | **Pending user IEEE download** |
| **Permissibility for Persistent Checkpoints / ONNX / Cloud** | Permitted with `CC BY 4.0` attribution *once legally acquired from IEEE DataPort* | **`Unclear; clarification required` / `Restricted`** under Kaggle Sec 7(B) | **Matching origin metadata does NOT clear Kaggle Sec 7(B)** |

---

## 3. Critical Legal Guardrail Preserved

- Even when the eventual file-level SHA-256 / D4 perceptual check confirms overlap between Kaggle `paddy-disease-classification.zip` and IEEE DataPort `10.21227/hz4v-af08`, **Kaggle Competition Rules explicitly state that Competition Rules take precedence over `CC BY 4.0` (`Section 7(A)`) for data obtained under the Competition**.
- Therefore, **do not bypass** Section 7(B) by re-labeling existing Kaggle-downloaded files as `CC BY 4.0`. Once the user supplies an authorized IEEE DataPort `10.21227/hz4v-af08` download, Stage 5.2E must hash every image, exclude any images that overlap the sealed `756`-image evaluation set (or verify clean non-overlapping `1080×1440` splits), and establish clean provenance before multi-domain training begins.
