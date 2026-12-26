# Stage 4.2 — Training Results & Error Analysis Final Audit Report

**Audit Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage4_2_Results_Analysis\`  
**Audited Experiment:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage4_1_Baseline_Training\`

---

## 1. Final Stage 4.2 Decision

**`VERIFIED WITH DOCUMENTED LIMITATIONS`**

### Supporting Evidence
1. **Complete Artifact & Integrity Verification ([`input_integrity_audit.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/input_integrity_audit.md)):** All `12` Stage 4.1 deliverables + `36` Grad-CAM PNGs exist and match checksums; all `756` rows of `test_predictions.csv` match the Stage 2.7 frozen manifest `1:1`; `0` model weights exist on disk.
2. **Independent Metric Verification ([`metric_verification_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/metric_verification_report.md)):** Pure-NumPy recomputation from `test_predictions.csv` matches **all discrete metrics identically (`0.00000` diff)**: `accuracy = 0.89021` (`673/756`), `macro_f1 = 0.85994`, `weighted_f1 = 0.89018`, `4×4` confusion matrix, and per-class F1 (`BLB: 0.71429`, `blast: 0.88180`, `brown_spot: 0.89965`, `normal: 0.94403`). `OvR ROC-AUC` differs by only `1e-5`–`4e-5` due to 6-decimal probability serialization rounding in `test_predictions.csv`.
3. **Training Dynamics & Error Analysis ([`training_curve_analysis.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/training_curve_analysis.md), [`class_wise_error_analysis.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/class_wise_error_analysis.md)):** Early stopping at Epoch `11` (`best_epoch = 6`) properly avoided late-epoch overfitting (`Epochs 7–11`); `83` test errors consist of `53` (`63.86%`) inter-disease confusions (`blast ↔ BLB = 33`), `20` (`24.10%`) missed diseases (`-> normal`), and `10` (`12.05%`) `normal -> disease` false alarms, heavily clustered in unseen/rare variety clumps (`IR20 = 10/10` errors, `AndraPonni = 10/19`, `Onthanel = 6/10`).
4. **Grad-CAM & Limitations ([`gradcam_review.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/gradcam_review.md), [`limitations_and_risks.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/limitations_and_risks.md)):** `12 / 12` Grad-CAM maps show zero letterbox padding leakage and credible lesion focus on clear correct cases, while misclassified cases reflect sunlit glare, canopy occlusion, and edge-streak ambiguity. Model is **not** production-ready, and weights were released from RAM.

---

## 2. Deliverables Created (`9` Files)

1. [`input_integrity_audit.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/input_integrity_audit.md)
2. [`metric_recalculation.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/metric_recalculation.csv)
3. [`metric_verification_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/metric_verification_report.md)
4. [`training_curve_analysis.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/training_curve_analysis.md)
5. [`class_wise_error_analysis.csv`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/class_wise_error_analysis.csv)
6. [`class_wise_error_analysis.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/class_wise_error_analysis.md)
7. [`gradcam_review.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/gradcam_review.md)
8. [`limitations_and_risks.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/limitations_and_risks.md)
9. [`stage4_2_final_report.md`](file:///C:/Users/guruc/Downloads/CropSense_Rice_Stage4_2_Results_Analysis/stage4_2_final_report.md)

*(Read-only audit complete. Did NOT proceed to Stage 4.3, retrain any model, modify Stage 4.1 or production files, or upload any data.)*
