# Stage 5.1 — Final Four-Class Rice Dataset Audit

**Output Directories:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_1_Final_Dataset\` & `C:\Users\guruc\Downloads\CropSense_XAI_Final_Submission\`  
**Stage 5.1 Decision:** **`BLOCKED — NO COMPATIBLE, LICENSE-CLEARED, LEAKAGE-FREE 4-CLASS DATASET AVAILABLE TO FREEZE`**

---

## 1. Summary of Candidate Investigation

We searched local archives, Mendeley Data API (`CC BY 4.0`), Zenodo/Figshare/GitHub, IEEE DataPort (`10.21227/hz4v-af08`), and HuggingFace (`Project-AgML`) for a genuinely open-licensed (`CC BY 4.0`), domain-consistent, outdoor four-class rice dataset (`bacterial_leaf_blight`, `blast`, `brown_spot`, `normal`):

1. **Paddy Doctor (`paddy-disease-classification.zip`, Tamil Nadu, India, `4,883` clean images):** Scientifically cleanest outdoor dataset, **held back by Kaggle Competition Rules `Section 7(B)`** regarding weight distribution / external app release (`Stage 5.0`).
2. **Mendeley `Sethy et al.` (`10.17632/fwcj7stb8r.2`, Odisha, India, `CC BY 4.0`):** Cleared for external disease use (`683` SIFT families), **`0` `Healthy` (`normal`) images** and `100%` `300×300` cropped squares (`0%` letterbox padding) — incompatible for naive pooling with full-frame outdoor `Healthy` photos (`30.63%` padding in Bangladesh Stage 6A).
3. **Mendeley `10-Class` (`10.17632/n8jpkpfz5p.1`, `CC BY 4.0`):** Curated dev splits (`1,081`) are **`76.04%` white-paper studio** (`97.76%` of BLB is studio; `50.0%` of `field_natural` Healthy was also exposed as white-paper studio in Stage 4.8); clean Stage 6A held-out (`118`) has **`0` `BLB`** and **`1` `Blast`**.
4. **Forensic Audit Discovery — `Project-AgML/rice_leaf_disease_classification_bd` (`eimran/IoT-RiceMobileNet`, `PLOS ONE e0356383`):**  
   - Downloaded (`90,205,016` B parquet, `SHA-256: 136517989CA4DFAFB5E14A6358DAC01CC4C9406CFD672C779E2D0BC326007E13`) after its HuggingFace card claimed `CC BY 4.0` self-collected *"Aman 2025 Bangladesh iPhone 12 Pro"* field photography across all 4 target classes (`549` imgs).
   - **Independent pixel/hash/SIFT verification caught severe provenance fabrication:**
     - `549 / 549` images are **`480 × 640`** with **EXIF stripped (`NONE: 549`)**, matching Paddy Doctor's exact resolution rather than iPhone 12 Pro native frames.
     - Cross-matching against `Paddy Doctor train+val` (`4,127`) revealed **`236` SIFT-verified (`>= 14` inliers) matches up to `756` inliers at `D4 pHash = 0`** (`BD25-0652` = `PD:normal:101256.jpg` `756` inliers; `BD25-0707` = `PD:BLB:109972.jpg` `753` inliers)!
     - Cross-matching against `Sethy et al.` Track A revealed **`36` SIFT-verified matches up to `94` inliers at `D4 = 0`** (`BD25-0696` = `EXT-TRKA-0002` `94` inliers)!
     - Visual verification ([`agml_cross_hits.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_1_Final_Dataset/visual_evidence/agml_cross_hits.png)) confirmed pixel-for-pixel duplication. **Dataset immediately DISQUALIFIED (`0` images approved).**
5. **ICAR (`Rice_and_Maize_Dataset.zip`) & Undownloaded Mendeley Candidates (`RiceLeafBD`, `RiceLeafDiseaseBD`, `RiceLeaf-06-2777`):** ICAR lacks `Blast` + unresolved AIKosh license; `RiceLeafBD` lacks `Blast`; `RiceLeafDiseaseBD` lacks `BLB`; `RiceLeaf-06-2777` sits behind Mendeley Cloudflare with ambiguous `Blight` label.

---

## 2. Why No Final Four-Class Training Manifest Was Frozen
Per Mandatory Rule 5 & Section 5 (*"Do not pool datasets with severe domain differences merely to obtain four classes. Freeze the final dataset only when all four classes have sufficient, compatible, documented samples"*), [`stage5_1_final_dataset_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_1_Final_Dataset/stage5_1_final_dataset_manifest.csv) records **`0` approved training rows** and preserves the exact blocker status instead of training a misleading or improperly licensed classifier.
