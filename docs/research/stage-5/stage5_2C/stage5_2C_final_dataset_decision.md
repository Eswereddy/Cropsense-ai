# Stage 5.2C — Final Dataset Acquisition & Multi-Domain Training Decision

**Audit Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2C_Dataset_Acquisition\`  
**Audit Date:** `2026-12-23`

---

## 1. Total Verified Clean Unique Images Per Class

### A. Newly Acquired Clean `CC BY 4.0` Multi-Domain Outdoor Data (`RiceLeafBD` + `RiceLeafDiseaseBD`)
*(Zero overlap against Paddy Doctor, Odisha Track A, Bangladesh Track B, or ICAR; `14` cross-class SIFT families excluded.)*

| Canonical Class | `RiceLeafBD` (`10.17632/kx9rx8p2mz.1`) (`Unique / Families`) | `RiceLeafDiseaseBD` (`10.17632/86s4jzj2m4.3`) (`Clean Unique / Families`) | **Total Newly Acquired Clean (`SHA-Unique / SIFT Families`)** |
|---|---:|---:|---:|
| **`bacterial_leaf_blight`** | `356 / 342` | `0 / 0` | **`356 / 342`** |
| **`blast`** | `0 / 0` | `1,299 / 989` | **`1,299 / 989`** |
| **`brown_spot`** | `348 / 345` | `2,153 / 1,610` | **`2,501 / 1,955`** |
| **`normal` (`Healthy`)** | `252 / 251` | `1,570 / 1,411` | **`1,822 / 1,662`** |
| **TOTAL ACQUIRED OPEN `CC BY 4.0`** | **`956 / 938`** | **`5,022 / 4,010`** | **`5,978` unique (`4,948` families)** |

### B. Separate Protected / Held-Out / Gated Pools (Never Pooled Into Open Counts)
- **Existing Kaggle Paddy Doctor (`Tirunelveli, Tamil Nadu`, bound by Kaggle Section 7(B)):** `3,379` train (`BLB: 318, Blast: 1,179, Brown Spot: 667, Normal: 1,215`) + `748` validation (`75, 267, 143, 263`) = **`4,127` images (`1,475` families)**; **`756`-image test split remains strictly sealed**. Official `CC BY 4.0` IEEE DataPort `10.21227/hz4v-af08` archive download is gated by **`Subscription Required` login** (`0` files acquired from IEEE DataPort).
- **External Benchmark Track A (`Sethy et al.`, Odisha, `CC BY 4.0`):** **`683` SIFT families** (`BLB: 96, Blast: 185, Brown Spot: 402, Normal: 0`) — strictly separate evaluation benchmark.
- **External Benchmark Track B (`Mendeley Stage 6A`, Bangladesh Outdoor, `CC BY 4.0`):** **`118` images / `44` families** (`Healthy: 95, Brown Spot: 22, Blast: 1, BLB: 0`) — strictly separate evaluation benchmark.
- **India AP / Telangana Open Outdoor Sources:** **`0`** verified images.

---

## 2. Final Stage 5.2C Decision

> # **`BLOCKED`**
> *(Not `READY FOR MULTI-DOMAIN TRAINING` for an India + Bangladesh multi-domain model with authorized persistent weights, ONNX export, and target AP/Telangana regional validity)*

### Exact Reasons for `BLOCKED` Status

1. **Official Paddy Doctor `CC BY 4.0` Source (`10.21227/hz4v-af08`) Requires Subscriber Login / Unresolved Kaggle Section 7(B):**
   - IEEE DataPort enforces `"Subscription Required: This dataset requires an IEEE DataPort Subscription to access"` (`HTTP 403` on S3 docs), preventing automated clean `CC BY 4.0` acquisition of Paddy Doctor (`4,127+` Tamil Nadu images), while the local Kaggle archive remains governed by Section 7(B) (`sponsor_clarification_email.md` unanswered). Thus, **Indian data cannot legally be trained into persistent `.pth`/`.onnx` weights yet**.
2. **Severe Intra-Source Class Shortcut Inside the Acquired Bangladesh Open Pool Alone:**
   - Although `RiceLeafBD + RiceLeafDiseaseBD` provide `5,978` clean `CC BY 4.0` unique outdoor images (`BLB: 356, Blast: 1,299, Brown Spot: 2,501, Healthy: 1,822`), **`100%` (`356/356`) of open `BLB`** resides in `RiceLeafBD` (all EXIF-stripped Messenger-aspect captures), whereas **`100%` (`1,299/1,299`) of open `Blast`** resides in `RiceLeafDiseaseBD` (`1024×1024` squares). Without an independent `CC BY 4.0` Indian `BLB + Blast` anchor (`IEEE DataPort 10.21227/hz4v-af08` or primary AP/Telangana captures), training solely on `RiceLeafBD + RiceLeafDiseaseBD` embeds a direct dataset-to-disease shortcut AND lacks any Indian training diversity (`Sethy Track A` must stay held out for Odisha evaluation).
3. **Zero Verified Andhra Pradesh / Telangana Rice Field Data:**
   - Exhaustive checks of `ANGRAU`, `PJTSAU`, `ICAR-IIRR`, `KVK`, `AIKosh`, and Mendeley (`10.17632/zfwkkdj6dk.2` rejected due to absent capture provenance) found **`0` verified open-access AP/Telangana field images**.
4. **Local WDAC ONNX Serialization Restriction:**
   - Host Windows Defender Application Control still blocks unsigned `onnx_cpp2py_export.pyd`.

---

## 3. Exact Unblocking Path to `READY FOR MULTI-DOMAIN TRAINING`

1. **User Action A (Unlocks Indian `CC BY 4.0` Anchor):** Log into an authorized **IEEE DataPort** account at [`10.21227/hz4v-af08`](https://ieee-dataport.org/documents/paddy-doctor-visual-image-dataset-automated-paddy-disease-classification-and-benchmarking) and place `paddy-doctor-diseases-medium.zip` (`480×640`) or `paddy-doctor-diseases.zip` (`1080×1440`) under `backend/data/raw_downloads/` (**OR** obtain sponsor reply clearing Kaggle [`sponsor_clarification_email.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/sponsor_clarification_email.md)).
2. **Verify & Deduplicate:** Run SHA-256 + family mapping on the user-provided `IEEE DataPort` archive (confirming zero leakage against held-out Track A, Track B, `RiceLeafBD`, and `RiceLeafDiseaseBD`), unlocking **`~10,105` verified multi-domain unique images** across Tamil Nadu + Sylhet/Dhaka + Gazipur while keeping Odisha (`683`), Bangladesh Track B (`118`), and PD `756` test strictly separated.
3. **Close Regional Gap (Optional Before Release, Mandatory for AP/Telangana Claims):** Acquire primary agronomist-verified smartphone images in Andhra Pradesh / Telangana (`ANGRAU` / `PJTSAU` / `KVK` protocol from Stage 5.2B).
4. **Safeguards Verified in Stage 5.2C:** `0` training executed, `0` checkpoints saved, `756`-image PD test split untouched, [`vision.onnx`](file:///C:/Users/guruc/Desktop/cropsense-ai/Cropsense-ai/backend/weights/vision.onnx) untouched, and zero security/login/anti-bot bypasses performed.
