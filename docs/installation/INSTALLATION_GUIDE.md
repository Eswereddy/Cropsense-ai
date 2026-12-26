# Installation Guide (CropSense-XAI)

## Prerequisites
- **Python:** `3.11+` (`3.14.4` verified on Windows)
- **Node.js & npm:** Node `18+` with `npm` (`vite v5.4.21` verified)

## 1. Extract Clean Submission Package
Unzip `CropSense_XAI_Clean_Source_Submission.zip` cleanly. Application source sits under `Cropsense-ai/`.

## 2. Backend Serving Setup (Recommended Lightweight Environment)
Fits 512 MB RAM servers via torch-free ONNX Runtime + XGBoost:
```powershell
cd Cropsense-ai\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-serve.txt
copy .env.example .env
# Generate local secrets (example: python -c "import secrets; print(secrets.token_hex(32))")
# Set AUTH_SECRET and ADMIN_TOKEN in .env before running in shared environments
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Verify: Open `http://localhost:8000/api/health` -> expects `{"ok": true, "vision": {"loaded": true, "runtime": "onnx", "classes": 47}, ...}`.

## 3. Frontend Setup & Production Build
```powershell
cd Cropsense-ai\frontend
npm install
npm run build   # Verifies production assets in dist/
npm run dev     # Starts local UI at http://localhost:5173 (proxies /api -> :8000)
```

## 4. Isolated Pytest Environment (Optional Dev/QA)
Keep `backend\.venv` torch-free. Install full test/training deps (`requirements.txt`) in a separate venv:
```powershell
python -m venv C:\path\to\CropSense_XAI_TestEnv\.venv
C:\path\to\CropSense_XAI_TestEnv\.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
C:\path\to\CropSense_XAI_TestEnv\.venv\Scripts\pip install -r Cropsense-ai\backend\requirements.txt
cd Cropsense-ai\backend
C:\path\to\CropSense_XAI_TestEnv\.venv\Scripts\python -m pytest -v --ignore=tests/test_onnx.py tests
```
*(Note: On Windows devices enforcing WDAC on unsigned `.pyd` extensions, `tests/test_onnx.py` collection is blocked at `onnx_cpp2py_export.pyd`, while `test_api.py`, `test_core.py`, `test_tier1.py`, and serving `onnxruntime` run cleanly.)*
