# Stage 3.2B — Unanswered Sponsor Clarification Questions

**Draft Reference:** [`sponsor_clarification_email.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage2_2_Licensing_Clarification/sponsor_clarification_email.md)  
**Current Status:** Draft prepared in Stage 2.2 — **NOT yet sent and NO sponsor reply received as of 2026-12-21.**

---

## Exact Unanswered Questions Blocking Cloud & Checkpoint Retention

1. **Private Single-User Cloud Compute & Storage (`Section 7(B)` vs. `Section 7(A)`):**
   - May the rule-accepting academic participant upload the locally downloaded Paddy Doctor Competition Data (specifically the `4,883`-image four-class clean baseline subset, kept strictly `Restricted` / private to a single personal Google account with zero collaborators or public links and deleted post-training) to **personal Google Drive / Google Colab** solely for GPU training?
   - Or does Section 7(B)'s prohibition against *transmitting, duplicating, or making Competition Data available* bar uploading any Kaggle archive files onto third-party cloud platforms altogether?

2. **Long-Term Retention of Derived Model Weights (`Section 7(A)` & `Section 7(B)`):**
   - After local (or authorized) training finishes, may the researcher **retain trained model weight files** (e.g., `MobileNetV3-Small` `.pth` / `.onnx` checkpoints containing learned weights and zero original Competition Data images) locally in their academic final-year project archive?

3. **Academic / Public Release of Derived Model Weights (`Sections 7(A), 7(B), 8, A.1`):**
   - Assuming zero Competition Data images or metadata rows are included and full `CC BY 4.0` / *Petchiammal et al.* attribution is provided, may **derived model weights** be released publicly (e.g., for IEEE paper reproducibility), or must weights remain strictly unpublished?

---

## Alternative Verification Path (IEEE DataPort Source)

Because the dataset authors also published the *Paddy Doctor* dataset independently on **IEEE DataPort (`DOI: 10.21227/hz4v-af08`, CODS-COMAD 2023 `arXiv:2205.11108`)**, an alternative legal path is to verify directly on IEEE DataPort whether an independent non-Kaggle download carries clean `CC BY 4.0` terms without Kaggle Section 7(B) cloud-transmission restrictions. Until either the Kaggle sponsor replies OR IEEE DataPort terms are independently verified and logged, Kaggle Competition Data remains bound by Section 7(B).
