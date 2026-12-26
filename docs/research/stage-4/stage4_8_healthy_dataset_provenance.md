# Stage 4.8 — Healthy Rice-Leaf Dataset Discovery & Provenance Review

**Objective:** Identify independent, publicly available, outdoor RGB **Healthy (`normal`)** rice-leaf images capable of completing an unbiased 4-class external evaluation alongside Sethy et al. (`10.17632/fwcj7stb8r.2`, `bacterial_leaf_blight`, `blast`, `brown_spot`), with verified licenses and genuine collection provenance (never confusing author institutional affiliation with field collection geography).

---

## 1. Local Candidate Healthy Sources Audited

### Candidate A (`HSRC-01`): Mendeley 10-Class Stage 6A Provenance-Held-Out (`10.17632/n8jpkpfz5p.1`)
- **Verified Counts:** **`95` `Healthy` images across `32` SIFT/EXIF physical families** (part of `118` held-out outdoor images across `44` families).
- **Verified Provenance (Bangladesh — Subgroup Separation Preserved):**
  - `14` Healthy images (`SM-M325F` smartphone) carry direct embedded EXIF GPS (`24.26891–24.2698°N, 89.69285–89.69395°E`, **Sirajganj / Rajshahi, Bangladesh**).
  - `81` Healthy images (`Xiaomi M2101K7AG`) carry co-campaign camera EXIF (`0` GPS tags; metadata-associated Bangladesh campaign rather than GPS-confirmed).
- **Environment & License:** `100%` genuine outdoor field RGB (`0 / 95` white-sheet studio frames); **`CC BY 4.0`** (with all Stage 2 web-scraped inclusions already removed).
- **Limitation:** Collected in **Bangladesh**, not Odisha or Andhra Pradesh/Telangana, and uses full-frame multi-megapixel smartphone photos (`0%` square; `30.63%` neutral letterbox padding at `224×224`) incompatible with pooled `300×300` Sethy tiles.

### Candidate B (`HSRC-02`): ICAR `Rice_V1_Clean` (`Rice_and_Maize_Dataset.zip`)
- **Verified Counts:** `48` `Healthy` images -> `46` reconstructed SIFT families (`2` intra-ICAR pairs at `14–15` SIFT inliers).
- **Provenance & License Audit:** Institutional source is ICAR via **AIKosh** (`Rice_and_Maize_Dataset.zip` contains `0` non-image license/metadata files; `0` GPS tags; `0` camera model EXIF tags). No Indian state, district, variety, or capture year is documented, and the AIKosh portal requires login/registration (`license = UNRESOLVED`).
- **Disposition:** **EXCLUDED / ON HOLD** under Stage 4.8 rules prohibiting datasets with unresolved license terms (`0%` square, `25.54%` letterbox pad vs. `0%` in Sethy).

### Candidate C (`HSRC-03`): Mendeley 10-Class Stage 3 `field_natural` (`10.17632/n8jpkpfz5p.1`)
- **Verified Counts:** `94` images tagged `Healthy` + `field_natural` (`train: 66`, `val: 14`, `test: 14`).
- **CRITICAL VISUAL & PIXEL AUDIT DISCOVERY:** Visual review of [`cross_source_letterbox_bias_sheet.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/visual_evidence/cross_source_letterbox_bias_sheet.png) and quantitative background-brightness scoring proved **`47 / 94` (`50.0%`)** of its images (`bright_neutral > 35%`, `48 / 94` at `1600×1600`) are **white-paper studio detached-leaf images** — several with border-replication augmentation artifacts (`healthy566.jpg`, `healthy750.jpg`, `healthy986.jpg`) — mis-tagged as `field_natural`!
- **Disposition:** **REJECTED.** Cannot serve as an outdoor field Healthy evaluation source.

---

## 2. Publicly Discovered Non-Downloaded External Candidates

| Dataset & DOI | Verified Collection Location | License | Healthy / Class Scope | Audit Assessment |
|---|---|---|---|---|
| **`RiceLeafBD`** (`10.17632/kx9rx8p2mz.1`) | **Sylhet & Dhaka, Bangladesh** (`Amon` season) | `CC BY 4.0` | `252` Healthy + `417` BLB + `356` Brown Spot + `530` Tungro (`0` Blast) | Strongest untouched Bangladesh smartphone candidate (`497.9 MB`), lacks `Blast` & Indian origin |
| **`RiceLeafDiseaseBD`** (`10.17632/86s4jzj2m4.3`) | **Gazipur, Dhaka, Bangladesh** (Summer 2025, CMF Phone 2 Pro & Pixel 5) | `CC BY 4.0` | `9,769` `1024×1024` YOLO imgs inc. Healthy, Blast, Brown Spot (`0` BLB) | `1:1` aspect (`1024×1024`) avoids letterbox bias vs `300×300`, lacks `BLB` & Indian origin (`5.63 GB`) |
| **`RiceLeaf-06-2777`** (`10.17632/4sdw6gstgs.1`) | **Monirampur, Jashore, Bangladesh** (Feb–Mar 2026) | `CC BY 4.0` | `267` Healthy, `831` BLB, `517` Brown Spot, `505` `Blight` *(ambiguous)* | Bangladesh origin; generic `Blight` label ambiguity (`~6.0 GB`) |
| **`Rice Leaf Bacterial & Fungal`** (`10.17632/hx6f852hw4.2`) | **Sirajganj & Pabna, Bangladesh** (Jul–Oct 2023) | `CC BY 4.0` | `1,701` orig + `5,188` augs (mixed indoor/outdoor) | Mixed indoor backgrounds & heavy pre-augmentation |
| **`Shivaprasad Namala`** (`10.17632/zfwkkdj6dk.2`) | **Collection location UNDOCUMENTED** *(author: SR Univ., Warangal, Telangana ONLY)* | `CC BY 4.0` | `8.67 GB` ZIP mirroring 10-class taxonomy | **Rejected without origin proof:** author university does not prove Telangana image collection |
| **`PLANTHEAD Zenodo`** (`10.5281/zenodo.17175416`) | **Sierra Leone** (Univ. of Makeni / EWA-BELT) | Metadata API 403 | Healthy + diseases | Out of South Asian agro-climatic scope |
| **Indian Institutes (`ICAR-NRRI`, `IIRR`, `TNAU`, `AP/Telangana`, `Karnataka`, `Assam`)** | **Zero** open-licensed public outdoor `Healthy` rice leaf datasets discovered | N/A | `0` | **Primary Indian Healthy field dataset gap confirmed** |
