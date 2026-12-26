# Stage 3.2B — Licensing & Execution Permission Matrix

**Evidence Reviewed:**
- [`stage2_2_decision_matrix.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/stage2_2_decision_matrix.md)
- [`license_review_v2_2.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/license_review_v2_2.md)
- [`sponsor_clarification_email.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/sponsor_clarification_email.md) *(Draft ready to send — **clarification has NOT been sent or received yet**)*
- [`licensing_and_execution_gate.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage3_0_Training_Design/licensing_and_execution_gate.md)

**Controlling Precedence Rule (Stage 2.2):** Under Kaggle Competition Rules **Section 7(A)**, academic research and education are explicitly permitted and `CC BY 4.0` is incorporated, **with Competition Rules taking precedence over `CC BY 4.0` in case of conflict**. Permission to train locally **does not** grant automatic permission for cloud upload or public release of derived weights.

---

## Complete Stage 3.2B Decision Matrix

| # | Activity / Artifact | Permission Status | Controlling Rule(s) | Operational Boundary & Technical Notes |
|---|---|---|---|---|
| 1 | **Local academic training** *(compute on participant's secured PC using local archive)* | **`Explicitly permitted`** | Section 7(A), Section 7(B), `CC BY 4.0` | Permitted for the rule-accepting researcher locally, keeping `paddy-disease-classification.zip` and `extracted_4class_raw/` private with reasonable security controls and full academic attribution. |
| 2 | **Temporary local checkpoint creation** *(transient best-epoch weights during an active local session)* | **`Unclear; clarification recommended`** *(Conditional / In-Memory Alternative Safe)* | Section 7(A), Section 7(B) | Transient state strictly inside a private secured PC for immediate single-pass evaluation is part of normal local ML workflow, but Stage 3.1's `train.py` currently blocks disk `.pth` writes (`derived_weight_retention` gate). Retaining weights purely in RAM (`best_epoch_weights` dict) for single-session evaluation avoids creating persistent `.pth` files altogether. |
| 3 | **Long-term local checkpoint retention** *(persisting `.pth` / `.onnx` post-experiment)* | **`Unclear; clarification required`** | Section 7(A), Section 7(B) | Supplied rules summary does not explicitly define indefinite local retention of checkpoints trained on Competition Data. Kept gated pending sponsor response or IEEE DataPort (`10.21227/hz4v-af08`) verification. |
| 4 | **Google Colab upload and processing** *(uploading curated images, manifests, or ZIP)* | **`Unclear; clarification required`** | Section 7(B), Section 7(A) precedence | Section 7(B) bars transmitting, duplicating, or making Competition Data available on third-party infrastructure; **BLOCKED** pending sponsor clarification. |
| 5 | **Google Drive storage** *(private personal Drive staging of Competition Data)* | **`Unclear; clarification required`** | Section 7(B), Section 7(A) precedence | Same third-party cloud storage/duplication boundary under Section 7(B); **BLOCKED** pending sponsor clarification. |
| 6 | **Derived model-weight distribution** *(releasing `.pth` / `.onnx` publicly or to third parties)* | **`Unclear; clarification required`** | Sections 7(A), 7(B), 8, A.1 | Section A.1 open-source winner clause does not force release on non-winning academic models, but distributing trained weights outside competition participation still requires sponsor clearance. |
| 7a | **Public GitHub publication — training/audit source code & aggregate metrics ONLY** *(zero Competition Data images, zero weights)* | **`Explicitly permitted`** | Section 8, Section 7(B) | Permitted under Section 8 conditions when strictly excluding Competition Data images and unapproved checkpoints. |
| 7b | **Public GitHub publication — Competition Data images, splits, or derived weights** | **`Restricted`** *(images)* / **`Unclear; clarification required`** *(weights)* | Section 7(B), Section 7(A) | Raw/curated Competition Data images must **never** be committed or published (`Restricted`). Weights remain pending sponsor clearance. |
| 8 | **Production application integration** *(deploying into CropSense-XAI backend/frontend)* | **`Restricted / Not applicable`** *(Currently Prohibited)* | Stage 2.2 Gate + Project Scope | Both legally uncleared (derived weight retention/release unresolved; commercial/production serving requires clear IP terms) and explicitly prohibited by Stage 3.0–3.2B scope (47-class production system remains isolated). |
