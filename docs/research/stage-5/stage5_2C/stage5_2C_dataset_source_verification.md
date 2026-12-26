# Stage 5.2C — Independent Dataset Source Verification

**Output Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2C_Dataset_Acquisition\`  
**Verification Date:** `2026-12-23`

---

## 1. Task 1 — Official Paddy Doctor Source Verification (`DOI: 10.21227/hz4v-af08`)

| Verification Attribute | Observed Evidence | Status |
|---|---|---|
| **Official Repository** | **IEEE DataPort** — [`10.21227/hz4v-af08`](https://ieee-dataport.org/documents/paddy-doctor-visual-image-dataset-automated-paddy-disease-classification-and-benchmarking) (`DATASETID: 14627`) | **VERIFIED METADATA** |
| **Authors & Institution** | Petchiammal A., Briskline Kiruba S., Murugan D., Pandarasamy Arjunan (`Manonmaniam Sundaranar University`, Tirunelveli, Tamil Nadu) | **VERIFIED** |
| **Collection Location & Device** | Real paddy fields near **Tirunelveli district, Tamil Nadu, India**; captured via **CAT S62 Pro** (`1080×1440` RGB + IR; `16,225` cleaned from `>30,000` initial images; agricultural officer verified; `dataset.md` on [`paddydoc/paddy-doctor-dataset`](https://github.com/paddydoc/paddy-doctor-dataset)) | **VERIFIED** |
| **Official License on IEEE DataPort** | **`CC BY 4.0`** (`https://creativecommons.org/licenses/by/4.0/` in IEEE page structured metadata) | **VERIFIED** |
| **Official GitHub Code Repository** | [`paddydoc/paddy-doctor-dataset`](https://github.com/paddydoc/paddy-doctor-dataset) (`Apache-2.0` code/notebooks ONLY — no full ZIP archives hosted on GitHub) | **VERIFIED (Code Only)** |
| **Download Access Gate** | IEEE DataPort HTML embeds `<div class="alert alert-info"><h4>Subscription Required</h4><p>This dataset requires an IEEE DataPort Subscription to access.</p>` and `HTTP 403` on non-session S3 PDF links (`Readme.pdf`). | **LOGIN / SUBSCRIPTION GATED** |
| **Archive Comparison vs. Kaggle (`DEFC373E...`)** | **Cannot be performed** without an authorized subscriber download of `paddy-doctor-diseases.zip` (`~4.7 GB`, `1080×1440`) or `paddy-doctor-diseases-medium.zip` (`~1.24 GB`, `480×640`) from IEEE DataPort. | **NOT DOWNLOADED (Paywalled)** |
| **Legal Permissibility Assessment** | **Do NOT treat Kaggle files as IEEE DataPort-licensed.** Even though `10.21227/hz4v-af08` carries `CC BY 4.0`, the locally cached [`paddy-disease-classification.zip`](file:///C:/Users/guruc/Downloads/paddy-disease-classification.zip) (`SHA-256: DEFC373E...`) was acquired under **Kaggle Competition Rules Section 7(A)/7(B)** (which take precedence over `CC BY 4.0` on conflict). Using Paddy Doctor with persistent weights/ONNX requires **either** sponsor reply **or** user-authenticated acquisition directly from IEEE DataPort (`10.21227/hz4v-af08`). | **BLOCKED UNTIL USER AUTH / SPONSOR CLEARANCE** |

*(Community HuggingFace mirror `techharry/paddy_disease_classification` indexed via AgML was noted in web search, NOT relied on as an official licensing override for Kaggle Section 7(B).)*

---

## 2. Task 2 — Acquired & Audited Open Alternative Datasets (`CC BY 4.0`)

### 2.1 `RiceLeafBD` (`DOI: 10.17632/kx9rx8p2mz.1`) — ACQUIRED & AUDITED
- **Authors & Institutions:** Sadia Afrin Rimi, Md Jalal Uddin Chowdhury (`Daffodil International University` & `Leading University`, Bangladesh).
- **Official Source & Access:** Mendeley Data (`https://data.mendeley.com/datasets/kx9rx8p2mz/1`), **`CC BY 4.0`** verified via Mendeley public API (`data_licence = CC BY 4.0`). Acquired cleanly via `HTTP 200` direct `public-api` endpoint (`0` CAPTCHA/Cloudflare/login bypass).
- **Local Downloaded Outer Archive:** `backend/data/raw_downloads/RiceLeafBD_10.17632_kx9rx8p2mz.1.zip` (`497,854,830` bytes, **`SHA-256: 056074FE36D8A82FBAD5811A8F8EB2F98500A3102201C1E2F0910BB574766F34`**).
- **Inner Archive:** `Original Images.zip` (`497,906,237` bytes, **`SHA-256: 3280CC176C2EE9F6EE4386E5728623FC7E8F9204B31C50F4EBB303EDC52D9C83`**), `1,565` entries (`testzip = None`), target classes: `Bacterial Leaf Blight (422)`, `Brown Spot (356)`, `Healthy Leaf (252)`, non-target excluded `Tungro Virus (530)`, **`Blast (0)`**.
- **Documented Collection Geography:** Real-field rice leaves from **Sylhet and Dhaka, Bangladesh** (`Amon` season; later versions cite Savar/Akran/Birulia).

### 2.2 `RiceLeafDiseaseBD` (`DOI: 10.17632/86s4jzj2m4.3`) — TARGET UNANNOTATED CLASSES ACQUIRED & AUDITED
- **Authors & Institution:** Mohammad Mehedi Hasan Munna et al. (`Independent University, Bangladesh`, 2026); agricultural extension officers & BRRI acknowledged.
- **Official Source & Access:** Mendeley Data (`https://data.mendeley.com/datasets/86s4jzj2m4/3`), **`CC BY 4.0`** verified via Mendeley API & `README.md`. Unannotated target `Original images/` (`Blast`, `Brown spot`, `Healthy` = **`5,079` files**, `1,638.34 MB` compressed) acquired directly via HTTP `206` Range against official Mendeley `public-api` presigned S3 ZIP (`total archive = 5,632,829,086` B, `26,158` entries; `Mendeley API sha256 = None`; CRC/sizes verified per local ZIP header + Pillow `verify()`).
- **Additional Official Files Inspected:** [`RiceLeafDiseaseBD_README.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2C_Dataset_Acquisition/RiceLeafDiseaseBD_README.md), [`RiceLeafDiseaseBD_Annotation_Protocol.pdf`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2C_Dataset_Acquisition/RiceLeafDiseaseBD_Annotation_Protocol.pdf) (expert-validated multi-stage QC, Cohen's kappa `0.82`), and [`RiceLeafDiseaseBD_Dataset metadata.xlsx`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2C_Dataset_Acquisition/RiceLeafDiseaseBD_Dataset%20metadata.xlsx) (`10,770` rows with original smartphone dimensions & millisecond filenames).
- **Documented Collection Geography & Devices:** **Gazipur, Dhaka, Bangladesh** (`~23.9184°N, 90.4227°E`, Summer 2025, `BRRI dhan28` & `BRRI dhan29`), captured outdoors using **CMF Phone 2 Pro (50 MP)** & **Google Pixel 5**, standardized to `1024×1024`. Covers `Blast (1,326)`, `Brown spot (2,178)`, `Healthy (1,575)` (`0 BLB`; non-targets `Leaf Smut 724`, `Rice Tungro 2,244`, `Sheath Blight 1,722` excluded).

### 2.3 Other Audited / Rejected Candidates
- **`Dhan-Shomadhan` (`10.17632/znsxdctwtt.1`) & `RiceLeaf-06-2777` (`10.17632/4sdw6gstgs.1`):** Returned `HTTP 403` on Mendeley download endpoint (`0` accessible files); `RiceLeaf-06-2777` also contains ambiguous `Blight` class.
- **`Mendeley 10-Class` (`10.17632/n8jpkpfz5p.1`):** `Track B` (`118` outdoor captures) remains **strictly separated for external evaluation**. Stage 3 dev split (`1,081`) contains `76.04%` (`822`) white-paper studio contaminants (`Stage 4.8`) and is excluded.
- **`Project-AgML` (`HuggingFace`):** Previously caught stealing `236 PD + 36 Sethy`, and Stage 5.2C caught it stealing **`176` images from `RiceLeafDiseaseBD` + `10` pairs (`9` images) from `RiceLeafBD`**. **PERMANENTLY DISQUALIFIED.**

---

## 3. Task 3 — India-Specific Institutional & AP/Telangana Sources

| Source / Portal | Geographic Scope | Official Portal / Hosting Check | Provenance & License Reality | Stage 5.2C Status |
|---|---|---|---|---|
| **ANGRAU (Maruteru MARS / Bapatla, AP)** | Andhra Pradesh | Research station trials & *J. Res. ANGRAU* papers | Publishes papers (`CC BY-NC-SA 4.0` articles/tables), **no public standalone open-access leaf-image dataset** on Zenodo/Figshare/Mendeley/portal. | **NO OPEN DATASET** |
| **PJTSAU (Rajendranagar, Telangana)** | Telangana | University research & papers | No standalone public `CC BY` rice-leaf image dataset repository located. | **NO OPEN DATASET** |
| **ICAR-IIRR (Hyderabad, Telangana)** | All-India / AICRIP / Hyderabad | `Rice Clinic`, `IIRR Aavishkar`, `RKMP` (`riceportal.in`) | Clinical decision apps & surveys; datasets shared via institutional request/MoU, **no public open-licensed ZIP download**. | **NO OPEN DATASET** |
| **KVK / `AIKosh` (`Rice_and_Maize_Dataset.zip`)** | Generic India (`0` state/district/GPS metadata) | `aikosh.indiaai.gov.in` (portal returned HTTP 200 HTML; actual dataset ZIP previously acquired via login-gated portal) | Local `Rice_V1_Clean` (`244` unique: `46 BLB`, `50 Brown Spot`, `48 Healthy`, `0 Blast`) has **`0` license text inside ZIP (`UNRESOLVED`)**, **`0` state/district proof**, and missing `Blast`. | **ON HOLD / EXCLUDED** |
| **Mendeley `10.17632/zfwkkdj6dk.2`** (*Shivaprasad Namala*, SR Univ.) | **Undocumented** *(Telangana author affiliation ONLY)* | Mendeley Data (`8.67 GB`) | API metadata uses boilerplate text (*"potential classes..."*), omits capture geography/cameras, and mirrors Bangladesh 10-class labels. Author affiliation does **not** prove Telangana field capture. | **REJECTED WITHOUT PROVENANCE PROOF** |
| **Sethy et al. (`10.17632/fwcj7stb8r.2`)** | **Sambalpur & Bargarh, Odisha, India** (`CC BY 4.0`) | Local `Rice Leaf Disease Images.7z` (`Stage 4.7`) | Verified `683` canonical disease families (`96 BLB`, `185 Blast`, `402 Brown Spot`, `0 Healthy`), `300×300` patches. **Reserved strictly separate as Track A Indian external benchmark.** | **RESERVED EXTERNAL EVAL ONLY** |
| **Prajapati UCI (`10.3233/IDT-170301`)** | Shertha, Gujarat, India | UCI | `120` white-paper studio detached leaves (`0 Blast`, `0 Healthy`); unverified license & studio-only. | **EXCLUDED** |

**India / AP-Telangana Conclusion:** Zero legitimate, openly licensed Andhra Pradesh or Telangana outdoor rice-leaf datasets exist publicly as of `2026-12-23`.
