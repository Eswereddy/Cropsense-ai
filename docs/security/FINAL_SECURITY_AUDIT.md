# Final Security, Secrets & Dependency Audit

**Audit Date:** `2026-12-22`  
**Audit Scope:** `C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\` + `C:\Users\guruc\Downloads\CropSense_XAI_Final_Submission\`

---

## 1. Secrets & Sensitive File Controls (`PASS`)
- **`backend\.env` (`1,139` B):** Inspected key presence only (`AUTH_SECRET=SET`, `ADMIN_TOKEN=EMPTY`, `DATABASE_URL=EMPTY`, `WHATSAPP_*=EMPTY`) — **never printed secret values** and **strictly excluded `backend/.env`** from both `backup_project_snapshot\` and `CropSense_XAI_Clean_Source_Submission.zip`. Only clean templates (`backend/.env.example`, `frontend/.env.example`) are packaged.
- **Runtime Databases & Logs:** Excluded `backend/logs/{accounts.db, feedback.db, requests.jsonl}` (`0` `.db` files inside submission package). No PII fields exist in `FarmInput` schemas or request logs (verified by `test_farm_schema_has_no_personal_fields` & `test_records_log_has_no_image_data` PASS).

## 2. API Security & Input Hardening (`PASS`)
- **Admin Endpoints (`/api/records`, `/api/admin/reload`, `/api/admin/feedback*`):** Protected via constant-time `hmac.compare_digest` check on `X-Admin-Token` (`403 Forbidden` verified when unset/missing).
- **Rate Limiting & Proxy Trust:** Per-IP sliding-window `RateLimiter` (`test_rate_limiting` PASS) with `TRUST_PROXY=0` locally and bounded `TRUST_PROXY_HOPS=1` on Render.
- **Upload & Image Decode Guard:** Enforces `MAX_IMAGE_MB` (`413` on oversize), PIL `verify()` + full RGB decode, and EXIF/GPS stripping + `<= 512 px` resize on consented feedback photos (`test_feedback_store_consent` PASS).

## 3. Dependency & Submission Hygiene (`PASS`)
- Separated lean serving stack (`backend/requirements-serve.txt`, torch-free) from full training/test stack (`backend/requirements.txt`).
- Host WDAC block on unsigned `onnx_cpp2py_export.pyd` preserved intact without disabling security controls; serving uses Microsoft-signed `onnxruntime`.
- Excluded multi-GB raw datasets (`backend/data/`), virtualenvs (`.venv`), `node_modules`, and root temp archives (`files.zip`, `cropsense-rice-experiments*.zip`) from submission ZIP (`FORBIDDEN=[]`).
