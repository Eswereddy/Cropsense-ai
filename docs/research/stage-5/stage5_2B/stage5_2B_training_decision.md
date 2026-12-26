# Stage 5.2B — Sponsor Clarification Status & Training Readiness Decision

**Audit Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2B_External_Failure_Analysis\`  
**Audit Date:** `2026-12-23`

---

## 1. Pending Sponsor Clarification & Licensing Status Check (Task 8)

All project, download, backup, and audit folders (`C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai` and `C:\Users\guruc\Downloads\CropSense_*`) were scanned on `2026-12-23` (`*sponsor*`, `*reply*`, `*approval*`, `*clearance*`):

1. **Kaggle Paddy Doctor Sponsor Clarification (`paddy-disease-classification.zip`):**
   - Only the **unsent drafts** prepared earlier exist on disk: [`sponsor_clarification_email.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/sponsor_clarification_email.md) (`Stage 2.2`) and [`sponsor_clarification_questions.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage3_2B_Execution_Assessment/sponsor_clarification_questions.md) (`Stage 3.2B`).
   - **`0` sent email confirmations, `0` sponsor responses, and `0` written authorization files exist.** Approval is **NOT** present and has not been assumed or invented.
   - Consequently, Kaggle Competition Rules **Section 7(B)** restrictions remain active for the local Kaggle archive:
     - Local CPU RAM-only academic research/training (`0` disk weights): permitted (`Section 7(A)`).
     - **Persistent `.pth` / `.onnx` checkpoint retention, Google Drive / Colab uploads, public weight distribution, and production serving:** remain **`Unclear; clarification required` / `Restricted`**.
2. **IEEE DataPort Alternative (`DOI: 10.21227/hz4v-af08`):**
   - Live web verification on `2026-12-23` confirms *Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease Classification and Benchmarking* (`Petchiammal et al., 2022`, `10.21227/hz4v-af08`) is published on **IEEE DataPort** under **Creative Commons Attribution 4.0 International (`CC BY 4.0`)**.
   - **Important Legal Distinction:** While the IEEE DataPort release carries `CC BY 4.0`, the files currently audited locally in `paddy-disease-classification.zip` (`DEFC373E...`) were obtained via **Kaggle**, whose Rules explicitly state they take precedence over `CC BY 4.0` on conflict (`Section 7(A)` / `7(B)`). Switching away from Kaggle Section 7(B) requires either **(a)** a sponsor clarification reply, OR **(b)** an explicit user download & SHA-256 provenance verification directly from IEEE DataPort `10.21227/hz4v-af08` under `CC BY 4.0` (creating an uncontaminated non-Kaggle source manifest).

---

## 2. Final Stage 5.2B Decision

> # **`BLOCKED`**
> *(Not `READY FOR IMPROVEMENT TRAINING` for persistent multi-domain training, weight retention, ONNX export, or production integration)*

### Exact Reasons Blocking Improvement Training Now

1. **Unresolved Dataset & Weight-Retention Licensing Blocker (Critical):**
   - Zero sponsor response has been received for [`sponsor_clarification_email.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/sponsor_clarification_email.md), and no directly downloaded IEEE DataPort `10.21227/hz4v-af08` (`CC BY 4.0`) archive has been verified locally. Without resolving this gate, any new improvement model trained on Kaggle `paddy-disease-classification.zip` **cannot legally save reusable `.pth` checkpoints, export `.onnx`, train on Colab GPU, or integrate into CropSense-XAI**.
2. **Missing Multi-Domain & AP/Telangana Field Datasets Locally (Scientific Blocker):**
   - Running another single-source Paddy Doctor improvement training right now cannot fix the root empirical failures exposed in Stage 5.2A/5.2B (`29.14%` Odisha accuracy, `1.04%` Odisha BLB recall, `56.84%` Bangladesh Healthy specificity, `51.85%` afternoon Xiaomi specificity, `0` Andhra Pradesh / Telangana outdoor samples).
   - Multi-domain candidates (`RiceLeafBD` `10.17632/kx9rx8p2mz.1`, `RiceLeafDiseaseBD` `10.17632/86s4jzj2m4.3`) are **not downloaded or SIFT-audited**, `Mendeley 10.17632/zfwkkdj6dk.2` (*Shivaprasad Namala*) lacks collection-location proof, ICAR `Rice_V1_Clean` has an `UNRESOLVED` AIKosh license and zero `Blast`, and **no open AP/Telangana outdoor dataset exists**.
3. **Host WDAC ONNX Serialization Block (`Technical Blocker`):**
   - Local `CropSense_XAI_TestEnv\.venv` cannot import `onnx` (`onnx_cpp2py_export.pyd` is `NotSigned`, blocked by Windows Defender Application Control). Any future ONNX export after licensing clearance must execute inside an environment allowed to serialize ONNX without bypassing host security.
4. **Sealed Benchmark & Production Preservation:**
   - The `756`-image Paddy Doctor `test` split remains **strictly sealed (`0` reads)** and production [`vision.onnx`](file:///C:/Users/guruc/Desktop/cropsense-ai/Cropsense-ai/backend/weights/vision.onnx) remains untouched; spending the `756` test split on another single-source run would waste evaluation integrity.

---

## 3. Exact Prerequisites to Transition from `BLOCKED` -> `READY FOR IMPROVEMENT TRAINING`

| Gate | Required Action (Owner) | Unblock Condition |
|---|---|---|
| **Gate 1 — Legal Clearance** | Send [`sponsor_clarification_email.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/sponsor_clarification_email.md) to Kaggle / Paddy Doctor authors **OR** manually download the official **IEEE DataPort `10.21227/hz4v-af08`** dataset (`CC BY 4.0`) + verify its license/ZIP SHA-256 locally. | Written sponsor clearance for checkpoints/Colab **OR** verified local `CC BY 4.0` IEEE DataPort source replacing Kaggle-restricted files. |
| **Gate 2 — Multi-Domain Data Acquisition & SIFT Audit** | Manually download clean `CC BY 4.0` multi-domain sources (e.g., `RiceLeafBD`, `RiceLeafDiseaseBD`, optional curated AP/Telangana primary captures) into `raw_downloads/`, then run SHA-256 + D4 pHash + SIFT clustering against all held-out evaluation tracks (`Track B`, sealed PD `test`, held-out Odisha). | `0` cross-split family leaks, `0` white-paper studio contaminants, verified non-overlapping held-out multi-domain validation tracks. |
| **Gate 3 — Scale & Illumination Redesign Ready** | Implement the Stage 5.2B multi-domain runner (`RandomResizedCrop` + blur + wider brightness/contrast + family-balanced sampling + validation temperature scaling) — keeping production `EfficientNet-B0` isolated until external benchmarks pass safety gates (`Track A BLB recall` & `Track B Healthy specificity >= 85%`). | Pre-run dry-run pass without touching sealed PD `test`. |

---

## 4. Deliverables Summary (`C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2B_External_Failure_Analysis\`)

1. [`stage5_2B_external_failure_analysis.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2B_External_Failure_Analysis/stage5_2B_external_failure_analysis.md)
2. [`stage5_2B_confusion_analysis.json`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2B_External_Failure_Analysis/stage5_2B_confusion_analysis.json)
3. [`stage5_2B_preprocessing_audit.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2B_External_Failure_Analysis/stage5_2B_preprocessing_audit.md)
4. [`stage5_2B_dataset_recommendations.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2B_External_Failure_Analysis/stage5_2B_dataset_recommendations.md)
5. [`stage5_2B_training_decision.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2B_External_Failure_Analysis/stage5_2B_training_decision.md)
*(Supporting read-only script: [`analyze_stage5_2B.py`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage5_2B_External_Failure_Analysis/analyze_stage5_2B.py))*
