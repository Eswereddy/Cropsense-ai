# Stage 5.2D — Indian Dataset Anchor Source Investigation Report

**Output Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2D_Indian_Anchor\`  
**Investigation Date:** `2026-12-23`  
**Continuation From:** Stage 5.2C ([`stage5_2C_final_dataset_decision.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2C_Dataset_Acquisition/stage5_2C_final_dataset_decision.md))

---

## 1. Executive Summary

- **Official IEEE DataPort Indian Anchor (`10.21227/hz4v-af08`):** Confirmed **`CC BY 4.0`**, **Tirunelveli, Tamil Nadu, India** collection (`CAT S62 Pro`, `16,225` cleaned images covering all four target classes), **but currently inaccessible without an IEEE DataPort subscriber login** (`Subscription Required`). Zero IEEE DataPort ZIP archives exist locally in `C:\Users\guruc\Downloads` or `backend\data\raw_downloads\`.
- **Indian Agricultural Universities & Institutions (`ANGRAU`, `PJTSAU`, `ICAR-IIRR`, `ICAR-NRRI`, `TNAU`, `KVK`):** Exhaustive repository checks found **zero standalone, openly licensed (`CC BY` / `CC0`), provenance-documented outdoor field rice-leaf datasets** ready for immediate training.
- **Additional Mendeley Candidates Audited (`2026-12-23`):** Three newly checked Mendeley DOIs (`10.17632/z4hx2v3ywc.2`, `10.17632/dwtn3c6w6p.1`, `10.17632/zfwkkdj6dk.2`) **fail collection-location provenance requirements** (`Institutions: []` or undocumented capture geography; author affiliation is never treated as proof of field location).
- **Reserved Odisha Anchor (`Sethy et al.`, `10.17632/fwcj7stb8r.2`):** Verified Sambalpur/Bargarh, Odisha (`CC BY 4.0`), `683` canonical `300×300` disease families (`0` Healthy) — **must remain separated as External Track A evaluation**.

---

## 2. Detailed Evaluation of Indian Candidate Sources (Task 2)

| Candidate / Institution | DOI / Portal | Declared License | Collection Location Proof | Target 4-Class Coverage | Suitability & Disposition |
|---|---|---|---|---|---|
| **Paddy Doctor (IEEE DataPort Official)** | [`10.21227/hz4v-af08`](https://ieee-dataport.org/documents/paddy-doctor-visual-image-dataset-automated-paddy-disease-classification-and-benchmarking) | **`CC BY 4.0`** | **VERIFIED:** Tirunelveli district, Tamil Nadu, India (`dataset.md`, `Petchiammal et al.`, `CAT S62 Pro`) | All 4 (`BLB, Blast, Brown Spot, Normal`) in `16,225` images | **IDEAL INDIAN ANCHOR — BLOCKED BY SUBSCRIBER LOGIN** (user must download & place archive locally). |
| **Paddy Doctor (Local Kaggle Archive)** | `paddy-disease-classification` (`DEFC373E...`) | Kaggle Sec 7(A) + `CC BY 4.0` + **Sec 7(B)** | **VERIFIED:** Tirunelveli, Tamil Nadu, India (`4,883` clean: `3,379` train + `748` val + `756` sealed test) | All 4 | **RESTRICTED FOR PERSISTENT WEIGHTS / ONNX / COLAB** under Kaggle Sec 7(B) (RAM-only local academic compute only). |
| **Sethy et al. (`Track A`)** | `10.17632/fwcj7stb8r.2` | **`CC BY 4.0`** | **VERIFIED (Paper + Inst.):** Sambalpur & Bargarh, Odisha (`300×300`, `0` GPS) | `BLB (96), Blast (185), Brown Spot (402)` (`0` Healthy) | **RESERVED EXTERNAL EVALUATION TRACK A ONLY** (cannot train on our Odisha benchmark). |
| **ICAR `Rice_V1_Clean` (`AIKosh`)** | `Rice_and_Maize_Dataset.zip` via `aikosh.indiaai.gov.in` | **`UNRESOLVED`** (`0` license file in ZIP; login portal) | Unattributed India (`0` state/district, `0` GPS, `0` variety) | `BLB (46), Brown Spot (50), Healthy (48)` (`0` Blast) | **ON HOLD / EXCLUDED** (unresolved license + unattributed state + missing `Blast`). |
| **ANGRAU / PJTSAU / ICAR-IIRR / KVK / TNAU / ICAR-NRRI** | University portals, *J. Res. ANGRAU*, `RKMP` (`riceportal.in`) | Papers `CC BY-NC-SA 4.0` / institutional MoU | AP, Telangana, Tamil Nadu, Odisha trial descriptions | No standalone open image ZIP repositories hosted | **NO PUBLIC REPOSITORY DATASET AVAILABLE.** |
| **Shivaprasad Namala** | `10.17632/zfwkkdj6dk.2` (`8.67 GB`) | `CC BY 4.0` (Mendeley) | **UNDOCUMENTED** *(SR Univ. Warangal Telangana author affiliation only; boilerplate text, mirrors 10-class Bangladesh labels)* | Unknown / unverified | **REJECTED WITHOUT ORIGIN PROOF.** |
| **Devchand Chaudhari** | `10.17632/z4hx2v3ywc.2` (`v2`) | `CC BY 4.0` (Mendeley) | **UNDOCUMENTED** (`Institutions: []`, description states only *"242 images of Rice Blast"*, `IMG_20230313_*_HDR.jpg` bursts `2–8s` apart) | Only `Blast` (`0 BLB, 0 Brown Spot, 0 Healthy`) | **REJECTED** (no provenance location, single class, burst-dense). |
| **Leo Prasanth Lourdu Antony** | `10.17632/dwtn3c6w6p.1` (`184 MB`) | `CC BY 4.0` (Mendeley) | **UNDOCUMENTED** (`Institutions: []`, mirrors classic UCI `BB/BS/LS` 3-class taxonomy) | `BLB, Brown Spot` + `Leaf Smut` (`0 Blast, 0 Healthy`) | **REJECTED** (undocumented origin & missing `Blast`/`Healthy`). |
| **Prajapati et al. (UCI)** | `10.3233/IDT-170301` | Unverified UCI terms | Shertha, Gujarat, India (`120` white-paper indoor detached leaves) | `BLB, Brown Spot` + `Leaf Smut` (`0 Blast, 0 Healthy`) | **EXCLUDED** (white-paper studio + missing `Blast`/`Healthy`). |
| **Community Mirrors** (`techharry`, `anthony2261` on HuggingFace) | Derived Kaggle subsets | Self-asserted repo cards | Derivative mirrors of Kaggle Paddy Doctor | Subset | **NOT AN AUTHORIZED LICENSE OVERRIDE FOR KAGGLE SEC 7(B).** |

---

## 3. Clear User Request for Official IEEE DataPort Archive (Task 1)

Because this workstation has **no authorized IEEE DataPort subscriber session** (and security policies prohibit bypassing login/paywall gates), **to unlock the legitimate `CC BY 4.0` Tamil Nadu Indian anchor (`10.21227/hz4v-af08`), the user must:**

1. Log into an authorized IEEE / IEEE DataPort account at:  
   `https://ieee-dataport.org/documents/paddy-doctor-visual-image-dataset-automated-paddy-disease-classification-and-benchmarking` (`DOI: 10.21227/hz4v-af08`)
2. Download **`paddy-doctor-diseases.zip`** (`~4.7 GB`, original `1080×1440`) and/or **`paddy-doctor-diseases-medium.zip`** (`~1.24 GB`, `480×640`) — avoiding pre-augmented packs (`augmented-26k` etc.) — and place the original downloaded ZIP inside:  
   `C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\raw_downloads\`  
   *(Alternatively, obtain and save a written Kaggle competition host response to [`sponsor_clarification_email.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/sponsor_clarification_email.md) explicitly authorizing persistent weights / multi-domain use of the Kaggle archive.)*
