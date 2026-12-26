# Stage 4.4 — Weight Retention & Test-Isolation Compliance Report

**Run Directory:** `C:\Users\guruc\Downloads\CropSense_Rice_Stage4_4_EXP_4_3_P1_Training\`

---

## 1. Strict Weight-Retention Compliance

| Control | Verification Result |
|---|---|
| **Trained Model Lifecycle** | Best-epoch `state_dict` (`5.8523 MB` in CPU RAM at Epoch `24`) restored once solely for `validation` (`n=748`) evaluation, then released cleanly via `memory_manager.release()`, `del model, optimizer, scheduler`, and `gc.collect()` (`snapshot_ram_mb_after_release = 0.0`). |
| **Persistent Weight Scan (`.pth`, `.pt`, `.onnx`, `.safetensors`, `.ckpt`, `.bin`)** | **`0`** files found anywhere inside `CropSense_Rice_Stage4_4_EXP_4_3_P1_Training/`. |
| **Isolated Pretrained Cache Cleanup** | Temporary `TORCH_HOME` directory removed immediately after RAM loading (`temp_cache_removed: true`). |
| **Cloud / Production Policy** | `0` cloud uploads (`local CPU only`), `0` production code/model edits. |

---

## 2. Sealed Test-Set Verification

- **`test_images_accessed: 0`** — No `test` DataLoader was constructed, no `test` images (`756`) were opened or decoded, no `test` predictions or metrics were calculated, and no `test` Grad-CAM was run. All metrics and CSVs inside Stage 4.4 apply strictly to `train` (`3,379`) or `validation` (`748`).
