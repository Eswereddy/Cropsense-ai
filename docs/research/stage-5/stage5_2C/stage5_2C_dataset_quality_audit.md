# Stage 5.2C — Acquired Dataset Quality & Metadata Audit

**Output Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2C_Dataset_Acquisition\`  
**Manifests:** [`riceleafbd_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2C_Dataset_Acquisition/riceleafbd_manifest.csv), [`riceleafdiseasebd_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2C_Dataset_Acquisition/riceleafdiseasebd_manifest.csv)

---

## 1. Decode Integrity, Format, EXIF & Studio Contamination Summary

| Audit Metric | `RiceLeafBD` (`10.17632/kx9rx8p2mz.1`) | `RiceLeafDiseaseBD` (`10.17632/86s4jzj2m4.3`) |
|---|---:|---:|
| **Raw Target Files Extracted** | `1,030` (`BLB: 422, Brown Spot: 356, Healthy: 252`) | `5,079` (`Blast: 1,326, Brown Spot: 2,178, Healthy: 1,575`) |
| **Corrupt / Unreadable (`Image.verify()` + full decode)** | **`0 / 1,030`** (`0.0%`) | **`0 / 5,079`** (`0.0%`) |
| **Color Modes & File Formats** | `1,030 RGB` (`1,029` `.jpg` + `1` `.png`) *(in target 3 classes; nested ZIP verified `testzip=None`)* | `5,079 RGB` (`100%` JPEG, unannotated `Original images/`) |
| **Image Dimensions** | Diverse portrait/landscape: `1170×1560`, `1200×1600`, `1600×1200`, `1080×1440`, `1147×2048` | Uniform `1024 × 1024` (`5,079 / 5,079`), standardized from `1200×1600` / `3472×4624` originals |
| **White-Paper Studio Screening (`bright_neutral > 35%`)** | **`0 / 1,030` (`0.0%`)** (`mean bright frac: BLB 0.0032, Brown 0.0015, Healthy 0.0118`) | **`0 / 5,079` (`0.0%`)** *(EXIF stripped cleanly by `1024×1024` pipeline)* |
| **Camera EXIF / Metadata Asymmetry** | **CRITICAL ASYMMETRY FOUND:** `252 / 252` Healthy carry `realme C21` camera EXIF (`1200×1600`/`1600×1200`), whereas **`0 / 704`** unique BLB/Brown Spot carry camera EXIF (`624 / 704` = Facebook/Messenger `*_n.jpg` dimensions)! | Original phone metadata (`CMF Phone 2 Pro`, `Google Pixel 5`, original widths/heights, millisecond capture names) preserved in [`RiceLeafDiseaseBD_Dataset metadata.xlsx`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2C_Dataset_Acquisition/RiceLeafDiseaseBD_Dataset%20metadata.xlsx); EXIF stripped identically across all classes. |
| **Annotation & Label Quality** | Folder-level labels (`Bacterial Leaf Blight`, `Brown Spot`, `Healthy Leaf`; `Tungro Virus` excluded); zero cross-class visual SIFT conflicts (`0`). | V3 protocol (`Annotation_Protocol.pdf`, Cohen's kappa `0.82`, agricultural extension + BRRI validation). **Audit caught `14` cross-class SIFT families (`53` images)** (`12` `blast`/`brown_spot`, `2` `brown_spot`/`normal`) -> quarantined cleanly! |

---

## 2. Critical Intra-Source & Cross-Source Structural Findings

1. **`RiceLeafBD` Class-to-Device/Messenger Confounder:**
   - Inside `RiceLeafBD`, **every Healthy sample (`252/252`)** is a `1200×1600` or `1600×1200` JPEG from a `realme C21` (`camera = True`), while **every BLB (`356/356`) and Brown Spot (`348/348`)** unique image has stripped EXIF (`camera = False`) and variable Messenger-like dimensions (`1170×1560`, `1147×2048`, `1080×1928`; `342/348` Brown Spot and `282/356` BLB carry `*_n.jpg` filenames).
   - **Risk:** If `RiceLeafBD` were ever trained alone without cross-dataset `Healthy` (`RiceLeafDiseaseBD`) and uniform JPEG re-encoding / random resizing, a CNN can easily cheat by detecting Messenger resizing or `realme C21` quantization tables.
2. **Pool-Wide Class-to-Domain Shortcut Risk Without Indian Open Data:**
   - Across our two newly acquired `CC BY 4.0` Bangladesh collections:
     - `bacterial_leaf_blight` (`356` unique / `342` fam) comes **100% from `RiceLeafBD`** (variable portrait/Messenger sizes).
     - `blast` (`1,299` clean unique / `989` fam) comes **100% from `RiceLeafDiseaseBD`** (`1024×1024` uniform square).
   - **Risk:** Combining ONLY `RiceLeafBD + RiceLeafDiseaseBD` without adding **Indian `CC BY 4.0` `BLB` + `Blast`** (i.e., `IEEE DataPort 10.21227/hz4v-af08` once downloaded with subscriber access, or newly collected AP/Telangana data) would allow a classifier to distinguish `BLB` vs `Blast` via image aspect/source style (`RiceLeafBD` vs `RiceLeafDiseaseBD`) rather than leaf pathology!
