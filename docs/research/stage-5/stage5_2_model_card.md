# Stage 5.2 — 4-Class Rice Model Card

- **Target Model:** `MobileNetV3-Small` (`bacterial_leaf_blight`, `blast`, `brown_spot`, `normal`)
- **Stage 5.2 Status:** **`BLOCKED — NO AUTHORIZED PERSISTENT CHECKPOINT CREATED`**
- **Reason:** Stage 5.0 Kaggle Section 7(B) derived-weight release remains restricted on `paddy-disease-classification.zip`, and no compatible, leakage-free `CC BY 4.0` four-class alternative passed Stage 5.1 forensic auditing (`AgML_BD` caught laundering Paddy Doctor + Sethy images).
- **Prior Unpersisted Reference (`Stage 4.4 EXP-4.3-P1`, RAM-only):** Validation accuracy `91.04%` (`681/748`), validation macro-F1 `89.03%`, validation macro ROC-AUC `0.97407`. **Not saved on disk and not integrated.**
