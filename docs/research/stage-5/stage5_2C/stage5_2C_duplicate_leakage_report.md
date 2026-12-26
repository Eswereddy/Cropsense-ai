# Stage 5.2C — Duplicate & Cross-Dataset Leakage Report

**Output Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2C_Dataset_Acquisition\`  
**Evidence Artifacts:** [`riceleafbd_audit_summary.json`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2C_Dataset_Acquisition/riceleafbd_audit_summary.json), [`riceleafdiseasebd_audit_summary.json`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2C_Dataset_Acquisition/riceleafdiseasebd_audit_summary.json)

---

## 1. Intra-Dataset Deduplication & Physical Family Reconstruction (`SHA-256 + D4 pHash + SIFT-800`)

| Dataset | Raw Target Images | Exact SHA-256 Dup Groups Removed | Exact SHA-Unique | Quarantined Cross-Class Families | Clean Usable SHA-Unique | SIFT Physical Families (`Clean`) | Class Breakdown (`Clean Unique / Families`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`RiceLeafBD`** (`10.17632/kx9rx8p2mz.1`) | `1,030` | `63` groups (`-74` files: `66` BLB, `8` Brown Spot) | **`956`** | `0` (`0` imgs) | **`956`** | **`938`** (`18` SIFT links) | `BLB: 356 / 342`, `Brown Spot: 348 / 345`, `Healthy: 252 / 251`, `Blast: 0` |
| **`RiceLeafDiseaseBD`** (`10.17632/86s4jzj2m4.3`) | `5,079` | `4` groups (`-4` files: `2` Blast, `2` Healthy) | **`5,075`** | `14` families (`-53` imgs: `12` `blast`/`brown_spot`, `2` `brown_spot`/`normal`) | **`5,022`** | **`4,010`** (`1,926` SIFT links incl. bursts) | `Blast: 1,299 / 989`, `Brown Spot: 2,153 / 1,610`, `Healthy: 1,570 / 1,411`, `BLB: 0` |
| **Combined Newly Acquired (`CC BY 4.0`)** | **`6,109`** | `67` groups (`-78` files) | **`6,031`** | `14` families (`-53` imgs) | **`5,978`** | **`4,948`** | **`BLB: 356 / 342` · `Blast: 1,299 / 989` · `Brown Spot: 2,501 / 1,955` · `Healthy: 1,822 / 1,662`** |

*(Exact `RiceLeafBD` ZIP SHA-256: outer `056074FE36D8A82FBAD5811A8F8EB2F98500A3102201C1E2F0910BB574766F34`, inner `Original Images.zip` `3280CC176C2EE9F6EE4386E5728623FC7E8F9204B31C50F4EBB303EDC52D9C83`.)*

---

## 2. Six-Dataset Cross-Leakage Verification Matrix

Checked every newly acquired SHA-256 unique image (`956` `RiceLeafBD` + `5,075` `RiceLeafDiseaseBD`) against all prior project datasets while keeping the **`756`-image Paddy Doctor `test` split strictly sealed** (only manifest SHA-256 digests from `frozen_clean_baseline_4883_manifest.csv` were checked for `test`, with `0` `test` images opened; full D4 pHash `<= 6` + SIFT-800 verification ran against all `4,127` PD `train+val` images and all other local collections):

| Reference Collection | Scope Checked | Overlap vs. `RiceLeafBD (956)` (`SHA` / `SIFT`) | Overlap vs. `RiceLeafDiseaseBD (5,075)` (`SHA` / `SIFT`) | Leakage Verdict |
|---|---|---:|---:|---|
| **1. Paddy Doctor** (`4,127 train+val` full + `756 test` SHA) | Tamil Nadu training + validation + sealed test hashes | **`0` SHA / `0` SIFT** | **`0` SHA / `0` SIFT** | **ZERO LEAKAGE** |
| **2. Sethy et al. Track A** (`5,932` raw SHA / `683` canonical SIFT) | Held-out Odisha 3-disease benchmark | **`0` SHA / `0` SIFT** | **`0` SHA / `0` SIFT** | **ZERO LEAKAGE** (Track A untouched) |
| **3. Bangladesh Mendeley 10-Class** (`Stage 3` + `Track B 118`) | Held-out `Track B` + Stage 3 dev | **`0` SHA / `0` SIFT** | **`0` SHA / `0` SIFT** | **ZERO LEAKAGE** (Track B untouched) |
| **4. ICAR `Rice_V1_Clean`** (`244` unique) | Excluded/hold Indian institutional set | **`0` SHA / `0` SIFT** | **`0` SHA / `0` SIFT** | **ZERO LEAKAGE** |
| **5. Cross-Pair (`RiceLeafBD` vs `RiceLeafDiseaseBD`)** | Between newly acquired datasets themselves | — | **`0` SHA / `0` SIFT** | **ZERO OVERLAP** |
| **6. `Project-AgML` (`549` imgs — DISQUALIFIED)** | Stage 5.1 caught fraud/mirror set | `0` SHA / **`10` SIFT hits (`9` distinct `brown_spot` `*_n.jpg`, `d4=0`, `ncc>=0.99`)** | `0` SHA / **`176` SIFT hits (`blast`, `d4<=6`, `ncc>=0.99`)** | **CONFIRMS `AgML` SCRAPED FROM BOTH PRIMARY DATASETS** |

### Forensic Proof Regarding `Project-AgML`
Cross-dataset SIFT auditing proved that **`Project-AgML` (`PLOS ONE e0356383`) is an unattributed derivative mosaic** combining images from Paddy Doctor (`236` hits, Stage 5.1), Sethy et al. (`36` hits, Stage 5.1), **`RiceLeafDiseaseBD` (`176` Blast hits at `ncc = 0.99+`)**, and **`RiceLeafBD` (`9` Brown Spot hits at `ncc = 0.99+`)**. `RiceLeafBD` and `RiceLeafDiseaseBD` themselves remain **100% mutually independent** and **100% disjoint from Paddy Doctor, Odisha Track A, Bangladesh Track B, and ICAR**.
