# Stage 4.3 — Baseline Improvement Experiment Design Final Report

**Design Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage4_3_Experiment_Design\`  
**Execution Status:** Planning & read-only `train`+`validation` inspection only — **zero training started, zero weights downloaded or created, zero test-set peeking.**

---

## 1. Final Stage 4.3 Decision

**`READY WITH DOCUMENTED RESTRICTIONS`**

### Rationale
- The primary controlled experiment (`EXP-4.3-P1`) and two single-variable controlled ablations (`EXP-4.3-A1`, `EXP-4.3-A2`) are completely specified in [`proposed_experiment_configuration.yaml`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_3_Experiment_Design/proposed_experiment_configuration.yaml), directly addressing Stage 4.2's documented issues (`BLB F1 = 0.71429`, `BLB↔blast = 33/83` errors, Epochs `7–11` overfitting, `3.82:1` image skew, `67–69`-image burst skew, and high-confidence errors) using strictly `train` + `validation` evidence.
- **Documented Restrictions Carrying Forward:**
  1. **Unseen Variety Data Gap (`IR20 BLB = 0` in `train`/`val`):** Because `train` contains `22/22` `IR20` images solely under `blast` and `0` under `BLB`, no hyperparameter/loss change on the frozen split can supply unseen `IR20 BLB` variety features — new multi-variety `BLB` field data is required later.
  2. **Stage 2.2 Weight & Cloud Restrictions:** Execution remains strictly local CPU (`batch=16`, `workers=0`), **RAM-only** weight retention (`0` `.pth`/`.onnx` files saved; no crash recovery), zero cloud uploads, and explicit user approval required before running `EXP-4.3-P1` or downloading `IMAGENET1K_V1`.

---

## 2. Deliverables Created (`7` Files)

1. [`training_data_analysis.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_3_Experiment_Design/training_data_analysis.md)
2. [`class_imbalance_review.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_3_Experiment_Design/class_imbalance_review.md)
3. [`improvement_strategy_comparison.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_3_Experiment_Design/improvement_strategy_comparison.md)
4. [`proposed_experiment_configuration.yaml`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_3_Experiment_Design/proposed_experiment_configuration.yaml)
5. [`validation_protocol.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_3_Experiment_Design/validation_protocol.md)
6. [`resource_feasibility.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_3_Experiment_Design/resource_feasibility.md)
7. [`stage4_3_final_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_3_Experiment_Design/stage4_3_final_report.md)
