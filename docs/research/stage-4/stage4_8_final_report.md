# Stage 4.8 — Complete External Dataset Preparation: Final Report

**Project:** CropSense-XAI — Rice Disease Classification (`MobileNetV3-Small`, 4-Class)  
**Output Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage4_8_External_Dataset_Preparation\`  
**Execution Date:** `2026-12-22`

---

## Final Stage 4.8 Decision

> **`PARTIALLY READY`**

*(Not `READY FOR INDEPENDENT FOUR-CLASS EVALUATION`, and not fabricated into a single pooled 4-class set: **zero** verified, open-licensed **Indian** outdoor `Healthy` dataset exists to complete `Sethy et al.` (`10.17632/fwcj7stb8r.2`), and pairing `Sethy et al.` `300×300` cropped square Odisha disease patches (`0%` neutral letterbox padding) with `Mendeley Stage 6A` Bangladesh full-frame outdoor `Healthy` photos (`30.63%` neutral letterbox padding) introduces severe resolution, crop-scale, camera, and geographic confounding. However, two clean, hash-disjoint, `CC BY 4.0`-licensed external tracks **are** independently ready without forcing naive 4-class pooling.)*

---

## 1. Summary of Empirical Stage 4.8 Findings

1. **Healthy Dataset Discovery & Provenance (`healthy_dataset_provenance.md`, `external_dataset_source_registry.csv`):**
   - **Track B Verified (`HSRC-01` — `Mendeley Stage 6A`, `10.17632/n8jpkpfz5p.1`):** `95` `Healthy` (`32` SIFT/EXIF families) + `22` `Brown_Spot` (`11` families) + `1` `Leaf_Blast` (`1` family) + `0` `BLB` = `118` outdoor smartphone captures (`CC BY 4.0`; `15` EXIF GPS Sirajganj/Rajshahi Bangladesh + `103` co-campaign `Xiaomi M2101K7AG` without GPS). **`0 / 95` white-sheet studio frames.**
   - **ICAR `Rice_V1_Clean` (`HSRC-02`):** `48` outdoor `Healthy` images (`46` SIFT families, `0` studio frames), **EXCLUDED / ON HOLD** because the AIKosh portal requires login and zero local license metadata exists (`UNRESOLVED`), plus `0` state/district metadata.
   - **Mendeley Stage 3 `field_natural` (`HSRC-03`):** **REJECTED** after visual and pixel audit ([`cross_source_letterbox_bias_sheet.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/visual_evidence/cross_source_letterbox_bias_sheet.png)) caught **`47 / 94` (`50.0%`)** white-paper studio detached leaves (including border-replication augmentation artifacts `healthy566.jpg`, `healthy750.jpg`, `healthy986.jpg`) mis-tagged as `field_natural`.
   - **Discovered Non-Downloaded Mendeley Candidates (`CC BY 4.0`):** `RiceLeafBD` (`10.17632/kx9rx8p2mz.1`, `252` Healthy, Sylhet/Dhaka Bangladesh, `0` Blast), `RiceLeafDiseaseBD` (`10.17632/86s4jzj2m4.3`, `1024×1024` Gazipur Bangladesh, `0` BLB), `RiceLeaf-06-2777` (`10.17632/4sdw6gstgs.1`, Jashore Bangladesh). `Shivaprasad Namala` (`10.17632/zfwkkdj6dk.2`) remains **rejected without provenance proof** (SR Univ. Warangal author affiliation does not document collection origin and mirrors the 10-class Bangladesh taxonomy). **Zero** verified open-licensed Indian regional (`Odisha / AP / Telangana / Karnataka / Tamil Nadu`) outdoor `Healthy` datasets were found.
2. **Resolution of `16` Shared Mendeley Hashes & Overlap Checks (`cross_source_leakage_report.md`):**
   - Verified **`16 / 16` exact SHA-256 overlaps** between official `10.17632/fwcj7stb8r.2` (`Sethy et al.`) and `10.17632/n8jpkpfz5p.1` raw ZIP reside exclusively in **non-target `Tungro` (`TUNGRO1_*`, `TUNGRO2_*`)**, with **`0` overlap** against Stage 3 (`1,081`), Stage 6A (`118`), or Paddy Doctor (`4,127` `train+val`).
   - Cross-source `SIFT-800` + visual review ([`cross_source_sift_hits_check.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/visual_evidence/cross_source_sift_hits_check.png)) confirmed `0` true image overlaps between Stage 6A `Healthy` and `Sethy et al.` (the `2` flagged pairs on `Healthy_rice_leaf (47).jpg` were parallel leaf-vein homography false positives).
3. **Cross-Source Confounder Proof (`four_class_compatibility_report.md`):**
   - `Track A` (`Sethy et al.`, `683` canonical SIFT families): `100.0%` are `300 × 300` square lesion crops (**`0.00%` neutral `[124,116,104]` letterbox bars**).
   - `Track B` (`Mendeley Stage 6A`, `95` `Healthy` / `118` total): `0.0%` are square (**`30.63%` mean `[124,116,104]` letterbox bars** on `Healthy`, full-frame smartphone canopy scenes, Bangladesh).
   - Pooling `Track A` and `Track B` into one naive 4-class score is explicitly prohibited (`pooled_4class_eligible = False` in [`frozen_external_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/frozen_external_manifest.csv)).

---

## 2. Two-Track Partial Manifest Frozen (`frozen_external_manifest.csv`)

Manifest SHA-256: **`B7D287209AB61320FCC42533E5E9C0A32BD30C5CAD0C67BF4FB2A746E49433EB`** (`801` rows total):
- **`Track_A_Sethy_Odisha_Disease_3Class` (`683` SIFT-family canonical images / `683` families, India — Odisha, `CC BY 4.0`):** `bacterial_leaf_blight = 96`, `blast = 185`, `brown_spot = 402` (`0` `normal`).
- **`Track_B_Mendeley6A_Bangladesh_Outdoor` (`118` images / `44` families, Bangladesh, `CC BY 4.0`):** `normal = 95` (`32` fam), `brown_spot = 22` (`11` fam), `blast = 1` (`1` fam), `bacterial_leaf_blight = 0`.

---

## 3. All Stage 4.8 Deliverables Created

1. [`external_dataset_source_registry.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/external_dataset_source_registry.csv)
2. [`healthy_dataset_provenance.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/healthy_dataset_provenance.md)
3. [`four_class_compatibility_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/four_class_compatibility_report.md)
4. [`image_quality_audit.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/image_quality_audit.md)
5. [`duplicate_and_family_audit.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/duplicate_and_family_audit.md)
6. [`cross_source_leakage_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/cross_source_leakage_report.md)
7. [`frozen_external_manifest.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/frozen_external_manifest.csv)
8. [`external_dataset_hash_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/external_dataset_hash_report.md)
9. [`stage4_8_final_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/stage4_8_final_report.md)

*(Supporting artifacts: `query_mendeley_candidates.py`, `mendeley_api_registry.json`, `audit_local_healthy.py`, `local_healthy_candidates_inventory.csv`, `local_healthy_summary.json`, `analyze_healthy_and_bias.py`, `healthy_overlap_and_sift_report.json`, `build_partial_external_manifest.py`, and `visual_evidence/*.png`.)*

---

## 4. Gate & Transition Notice for Stage 4.9

- **Safety & Protection Verification:** `0` persistent model weights created, `0` models trained/evaluated, `0` datasets altered, and Paddy Doctor's `756`-image `test` split remained strictly untouched.
- **Stage 4.9 Pre-Check (Explicit Gate):** Stage 4.9 requires an authorized, persisted compatible 4-class `MobileNetV3-Small` checkpoint. Because **no persistent trained checkpoint exists** from RAM-only Stages 4.1 / 4.4 (and persistent checkpoint creation / release is gated under **Stage 5.0** and Paddy Doctor Competition Rules Section 7(B)), **Stage 4.9 cannot execute live external inference without first addressing the missing checkpoint gate (or recording `BLOCKED — MODEL CHECKPOINT REQUIRED` cleanly under Stage 4.9 rules)**.
