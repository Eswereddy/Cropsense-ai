# Stage 5.2 — Final MobileNetV3-Small Training Report

**Stage 5.2 Verdict:** **`BLOCKED — PREREQUISITES STAGE 5.0 / 5.1 NOT CLEARED`**  
*(Zero unauthorized checkpoints were trained or saved in Stage 5.2. Prior RAM-only Paddy Doctor validation experiments `Stage 4.1` and `Stage 4.4` are preserved below separately from any persistent release claim.)*

---

## 1. Exact Blocker Statement
- Per Master Execution Rule 5 & Stage 5.2 prerequisites (*"After Stage 5.0 and Stage 5.1 pass: Train MobileNetV3-Small... Save the best model checkpoint only when authorized"*):
  1. **Stage 5.0** did not clear derived-weight retention/distribution for Kaggle `paddy-disease-classification.zip` (`Sec 7(B)`).
  2. **Stage 5.1** confirmed that no alternative `CC BY 4.0` dataset currently provides a compatible, non-leaked, non-studio four-class outdoor rice collection (`AgML_BD` was caught laundering Paddy Doctor/Sethy images and rejected).
- Accordingly, **Stage 5.2 persistent training and checkpoint export did not run** (`stage5_2_training_history.csv` and `stage5_2_evaluation_metrics.json` report `BLOCKED`, never fabricated results).

---

## 2. Preserved Prior Research Experiment Results (Paddy Doctor RAM-Only, `Stage 4.1` & `Stage 4.4`)
- **Stage 4.1 Baseline (`MobileNetV3-Small`, `seed=42`, `Epoch 6/11`):**
  - Validation (`n=748`): `val_macro_f1 = 85.68%` (`0.85678`), `val_acc = 87.83%` (`0.87834`).
  - Sealed `756`-image test (single pass): `test_acc = 89.02%` (`0.89021`), `macro_f1 = 85.99%` (`0.85994`), `BLB F1 = 71.43%` (`0.71429`), `macro_roc_auc = 0.96873` (`IR20 BLB` `0/10`). Weights discarded from RAM.
- **Stage 4.4 `EXP-4.3-P1` (`MobileNetV3-Small`, `seed=42`, `dropout=0.35`, `Epoch 24/30`, `756`-test sealed):**
  - Validation (`n=748`, independently audited in Stage 4.5): `val_acc = 91.04%` (`0.91043`), **`val_macro_f1 = 89.03%` (`0.89031`)**, `weighted_f1 = 90.89%`, `macro_roc_auc = 0.97407` (`BLB F1 = 82.35%`, `blast F1 = 92.08%`, `brown_spot F1 = 88.00%`, `normal F1 = 93.69%`). Weights discarded from RAM.
