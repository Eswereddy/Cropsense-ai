# Evidence Summary: Stages 4.7, 4.8, and 4.9

## 1. Stage 4.7 — Official Odisha Dataset Verification (`10.17632/fwcj7stb8r.2`)
- **Decision:** **`SOURCE VERIFIED WITH LIMITATIONS`** (`CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit\`)
- **Verified Official Source:** Extracted inner `Rice Leaf Disease Images.7z` (`179,355,409` B) from Mendeley wrapper `Rice Leaf Disease Image Samples.zip` (`179,406,894` B), matching the official Mendeley API checksum (`B2D5FBEF5A8EF6ADEFA04A83BE7EE5150091F412D40162ECDF9FD2B1B5E24AAF`) and `CC BY 4.0` license.
- **Archive Comparison vs. Kaggle `archive2.zip`:** Containers are not byte-identical (`.7z` vs `.zip`), **but `5,932 / 5,932` (`100%`) internal image files are byte-identical** (`same_sha=5932, diff_sha=0`).
- **Image Integrity & Discovery Findings:**
  - `5,932` total files, **`0` corrupt**, **`4,794` exact-unique SHA-256** (`1,138` intra-archive duplicate copies), **`0` `Healthy` (`normal`) images**.
  - Target 3 disease classes (`4,624` raw -> `3,486` unique SHA-256) are **`100%` `300×300` cropped squares**, containing **`156` PNG-header (`89 50 4E 47`) `RGBA` files inside `.jpg` extensions** (`108` BLB, `48` Brownspot; `min_alpha = 255`) and `432` BLB files with `Adobe Photoshop CC (Windows)` EXIF (`0` GPS tags anywhere).
  - **`SIFT-800` + RANSAC + Warped NCC (`85,323` pairs evaluated -> `25,169` verified edges, `0` cross-class links):** Collapses `4,794` unique images into **`755` SIFT families** (**`683`** across target diseases: **`96` `BLB`**, **`185` `Blast`**, **`402` `Brownspot`**; `max_size = 54` unique in `SETHY-FAM-0001`).
  - **Cross-Dataset Leakage vs. Paddy Doctor (`4,127` `train+val` only; `756` `test` untouched):** `0` SHA-256 overlap, minimum `D4 pHash = 10` (`0` pairs `<= 8`), and **`0` SIFT `>= 12` hits** across `22,462` pairs (`max inliers = 6`, `max warped_ncc = 0.0`).

---

## 2. Stage 4.8 — Complete External Dataset Preparation
- **Decision:** **`PARTIALLY READY`** (`CropSense_Rice_Stage4_8_External_Dataset_Preparation\`)
- **Why Not Full 4-Class Ready:**
  - Zero verified, open-licensed **Indian** outdoor `Healthy` dataset exists locally or publicly (`ICAR Rice_V1_Clean` `48` Healthy images remain on hold due to unresolved login-gated AIKosh license & `0` state metadata; Mendeley Stage 3 `field_natural` Healthy was **rejected** after visual/pixel inspection revealed `47 / 94` (`50.0%`) `1600×1600` white-paper studio detached leaves with border-replication artifacts).
  - Pairing `Sethy et al.` (`100%` `300×300` squares -> **`0.00%` `[124,116,104]` letterbox bars**, Odisha) with `Mendeley Stage 6A` (`0%` squares -> **`30.63%` mean `[124,116,104]` letterbox bars**, Bangladesh) creates a severe resolution, padding, scale, camera, and geography shortcut (`pooled_4class_eligible = False`).
- **Overlap & `16` Shared Mendeley Hashes Resolved:** All `16` shared SHA-256 hashes between `10.17632/fwcj7stb8r.2` and `10.17632/n8jpkpfz5p.1` reside exclusively in non-target `Tungro`, with `0` overlap in Stage 3 (`1,081`), Stage 6A (`118`), or Paddy Doctor (`4,127`).
- **Frozen Two-Track Partial Manifest (`frozen_external_manifest.csv`, `801` rows, `SHA-256: B7D287209AB61320FCC42533E5E9C0A32BD30C5CAD0C67BF4FB2A746E49433EB`):**
  - `Track_A_Sethy_Odisha_Disease_3Class`: `683` canonical SIFT-family images (`BLB=96`, `Blast=185`, `Brown_Spot=402`; `0` Healthy).
  - `Track_B_Mendeley6A_Bangladesh_Outdoor`: `118` outdoor captures / `44` families (`Healthy=95 / 32 fam`, `Brown_Spot=22 / 11 fam`, `Blast=1 / 1 fam`; `0` BLB).

---

## 3. Stage 4.9 — Independent External Model Evaluation & Downstream Status
- **Stage 4.9 Decision:** **`BLOCKED — MODEL CHECKPOINT REQUIRED`** (`CropSense_Rice_Stage4_9_External_Evaluation\`)
- **Blocker:** `0` persistent `MobileNetV3-Small` checkpoints exist from Stage 4.1 or Stage 4.4 (both RAM-only). Per project rules, random weights, ImageNet-only weights, the shipping 47-class `vision.onnx`, and earlier Mendeley V1 `.pth` files were **not** substituted, and zero external metrics were computed.
- **Pending Stages (`5.0–5.3`):** Formal Section 7(B) / weight-retention authorization & final Stage 5.0 checkpoint export (`EXP-4.3-P1`), Stage 4.9 two-track external evaluation, Stage 5.1 Rice 4-class UI/API integration, Stage 5.2 integrated end-to-end tests, and Stage 5.3 production release of the new Rice model remain pending future authorization.
