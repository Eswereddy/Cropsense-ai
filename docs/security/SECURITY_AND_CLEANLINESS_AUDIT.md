# Security, Credential & Submission Cleanliness Audit

**Audit Scope:** `C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\` -> Clean Submission Archive `CropSense_XAI_Clean_Source_Submission.zip` (`16,077,554` bytes, `SHA-256: 3DAF7616C378C372E6C28DE6173EBF9623BCAFCFC1E1ECA960EF3A0DEC14444E`)

---

## 1. Credential & Runtime File Scan (`0` Secret Values Printed or Packaged)

| File / Category Scanned | Repository Path | Risk Category | Action Taken for Submission Package |
|---|---|---|---|
| **Local Environment Config** | `backend/.env` (`1,139` B; verified `AUTH_SECRET=SET`, `ADMIN_TOKEN=EMPTY`, `DATABASE_URL=EMPTY`, `WHATSAPP_*=EMPTY`) | Local secrets (`AUTH_SECRET`) | **EXCLUDED** from both `backup_project_snapshot/` and `CropSense_XAI_Clean_Source_Submission.zip` (only sanitized `.env.example` included) |
| **Frontend Env Template** | `frontend/.env.example` (`115` B) | Safe template | **INCLUDED** |
| **Backend Env Template** | `backend/.env.example` (`1,075` B) | Safe template | **INCLUDED** |
| **Runtime SQLite DBs & Request Log** | `backend/logs/accounts.db` (`24,576` B), `backend/logs/feedback.db` (`12,288` B), `backend/logs/requests.jsonl` | Local account hashes / feedback / metadata logs | **EXCLUDED** (`0` `.db` files in submission ZIP) |

---

## 2. Large Artifacts & Temporary Clutter Scan

| File / Folder Excluded | Size / Count | Reason Excluded From Clean Source Submission |
|---|---|---|
| `backend/data/` (`raw_downloads/`, `audit_workspace/`) | Multi-GB raw & intermediate datasets + Colab ZIPs + earlier Mendeley `.pth` checkpoints | Raw datasets (`PlantVillage`, `PlantDoc`, `Mendeley`, `ICAR`, etc.) and Colab artifacts must not bloat source submission or violate competition non-redistribution (`Sec 7(B)`) |
| `backend/.venv/`, `frontend/node_modules/`, `frontend/dist/` | `77k+` installed dependencies / build output | Reproducible cleanly from `requirements.txt`, `requirements-serve.txt`, and `frontend/package-lock.json` |
| Root temporary ZIP clutter (`files.zip`, `cropsense-rice-experiments.zip`, `cropsense-rice-experiments-v2.zip`) | `104,535` B combined | Unnecessary temporary archives excluded from clean submission |
| `.git/`, `__pycache__/`, `.pytest_cache/`, `*.pyc` | Repo metadata & bytecode caches | Clean source delivery only |

## 3. Clean Submission ZIP Verification (`98` Files Verified)
- **`zipfile.ZipFile.testzip()`:** Clean (`None`, `0` corrupt entries).
- **Secrets / Temp Clutter Check Inside ZIP:** `0` `.env`, `0` `.db`, `0` `node_modules`, `0` `.venv`, `0` `raw_downloads` entries (`FORBIDDEN_MATCHES: []`).
- **Required Production Weights Included (`backend/weights/`):** `vision.onnx` (`16,004,631` B), `vision_head.npz`, `vision_meta.json`, `yield.joblib` (`2,740,670` B).
