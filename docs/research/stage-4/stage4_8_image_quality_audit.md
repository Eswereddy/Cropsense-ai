# Stage 4.8 — Image Quality, Format & Contamination Audit

**Inventory Ledger:** [`local_healthy_candidates_inventory.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/local_healthy_candidates_inventory.csv) (`237` local Healthy candidates audited) + [`Stage 4.7 image_inventory.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit/image_inventory.csv) (`5,932` Sethy et al. images).

---

## 1. Decode Integrity, Color Mode & EXIF Metadata

| Candidate Pool | Count | Corrupt / Unreadable | Color Modes | EXIF Camera / GPS | High White-Sheet Studio (`>35%` Bright Neutral) | Quality Decision |
|---|---:|---:|---|---|---:|---|
| **`Sethy et al. (Track A)`** *(3 target diseases, canonical families)* | `683` *(from `3,486` unique / `4,624` raw)* | **`0`** | `RGB` + `156` PNG-in-`.jpg` `RGBA` (`min_alpha=255`) | `0` Camera Model, `0` GPS (`432` raw BLB have `Adobe Photoshop CC`) | Field lesion crops (see Stage 4.7) | **APPROVED (Track A)** with Pillow `.convert("RGB")` normalization |
| **`Mendeley Stage 6A Healthy (Track B)`** | **`95`** *(32 fam)* | **`0`** | `95 RGB` (`100%`) | `81` `Xiaomi M2101K7AG` + `14` `samsung SM-M325F` (`14` GPS Bangladesh; `68` EXIF flags) | **`0 / 95` (`0.0%`)** | **APPROVED (Track B)** genuine outdoor captures |
| **`Mendeley Stage 3 FieldNatural Healthy`** | `94` | `0` | `94 RGB` | `0` Camera Model, `0` GPS | **`47 / 94` (`50.0%`)** *(48 at `1600×1600`)* | **REJECTED** (Studio contamination + border-replication augs) |
| **`ICAR Rice_V1_Clean Healthy`** | `48` *(46 fam)* | `0` | `48 RGB` | `0` Camera Model, `0` GPS | **`0 / 48` (`0.0%`)** *(1 wide canopy/sky panicle frame)* | **ON HOLD** (Unresolved AIKosh license) |

---

## 2. Critical Quality Findings Discovered During Stage 4.8

1. **White-Sheet Studio Mislabeling Inside `Mendeley Stage 3 field_natural` (`47 / 94` Images):**  
   Visual inspection ([`cross_source_letterbox_bias_sheet.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/visual_evidence/cross_source_letterbox_bias_sheet.png) Row 3; [`cross_source_sift_hits_check.png`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_8_External_Dataset_Preparation/visual_evidence/cross_source_sift_hits_check.png) Rows 1–2, 5–8) and bright-neutral scoring caught `47 / 94` white-paper studio detached leaves — including **border-replication edge artifacts (`healthy566.jpg`, `healthy750.jpg`, `healthy986.jpg`)** — inside the Stage 3 `field_natural` `Healthy` subset. Rejecting this pool preserves external benchmark integrity.
2. **Stage 6A (`Track B`) Clean Outdoor Confirmation (`0 / 95` Studio Contamination):**  
   All `95` `Healthy` captures (`+ 23` disease captures in `Track B`) have `0 / 95` bright-neutral studio dominance and preserve genuine outdoor lighting, varied foliage angles, and smartphone EXIF metadata.
3. **`Track A` Format Handling (`156` PNG-in-`.jpg` `RGBA`):**  
   Every `RGBA` image in `Sethy et al.` has `alpha == 255` everywhere (`min_alpha = 255`), so Pillow `.convert("RGB")` yields zero transparency distortion.
