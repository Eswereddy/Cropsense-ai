# CropSense-XAI

Explainable multimodal crop-disease diagnosis **and** yield estimation, built from the paper
*"CropSense-XAI: A Multimodal Deep Learning Framework for Explainable Disease Diagnosis and Yield Estimation in Precision Agriculture"*.

A farmer uploads a leaf photo and (optionally) farm details. The system returns a **decision-support record**:
disease class with a *calibrated* confidence, a yield estimate, and the evidence behind both
(Grad-CAM on the photo, SHAP on the farm data). Low-confidence diagnoses are withheld and flagged for agronomist review.
UI in **English and Telugu**.

> **Status and results (honest version).**
> The vision model (EfficientNet-B0, 47 classes) is trained on PlantVillage (leaf-grouped split) **plus real field photos
> (PlantDoc)** and is deployed. Held-out results, from `backend/reports/metrics.json`:
>
> | Test set | Images | Accuracy | ECE |
> |---|---|---|---|
> | PlantVillage (lab) | 1,042 | **94.8 %** | 0.015 |
> | **PlantDoc official test (real field photos, never trained on)** | 236 | **57.6 %** (top-3 83.9 %) | 0.099 |
> | Same field set with the previous lab-only model | 236 | 22.0 % | 0.418 |
> | Cotton / rice (experimental, tiny) | 33 / 53 | 90.9 % / 88.7 % | – |
>
> **Field accuracy is still far below lab accuracy.** The confidence threshold (0.70, chosen on validation) withholds uncertain
> diagnoses: on field photos it answers 46 % of them and is right 77 % of the time when it answers. Do not read the lab number as
> field performance. Cotton and rice come from very small public sets (no healthy rice class), may contain near-duplicates and are
> shown as **experimental, without treatment advice**. Groundnut, chilli and sugarcane are **not** included (no public data was
> reachable). The yield model is trained on **synthetic** data (flagged in the UI).
>
> Tier-1 safeguards: a **photo-quality check** (blur, dark, glare, too small; ~99 % of degraded copies caught, 3.5 % false alarms on
> clean photos), a **not-a-leaf gate** (keeps 98.5 % of leaves, rejects 94 % of non-leaf ImageNet photos; blank walls/screenshots
> not covered) and a **"Was this correct?" feedback loop** that collects verdicts and, only with explicit consent, field photos
> (no name/phone/location/free text) for retraining and external validation.

## Architecture

```
Leaf image ──► resize/normalise ──► EfficientNet/MobileNet/ResNet ──► class + Grad-CAM ─┐
                                                                                         ├─► temperature scaling p_M
Soil/weather/crop/history ──► clean/encode/scale ──► Linear|RF|GB|XGB|NN ──► yield + SHAP ┘        │
                                         ▲                                                          ▼
                                         └──────────── p_M attached as input (decision-level fusion) ──► record D = (ĉ, p_M, ŷ, G, S)
```

The branches stay independent until fusion, so a missing/corrupt image gives a structured-only yield, a missing farm record
gives a disease-only result, and a low-confidence image is withheld (threshold chosen on the validation split).

## Paper → code map

| Paper | Where |
|---|---|
| Table I inputs, Eq. 1 (`I`, `X`) | `backend/app/features.py`, `schemas.py` |
| Preprocessing, train-only fit, augmentation on train only | `app/services/vision.py` (`train_transform`/`eval_transform`), `yield_model.py` (`make_pipeline`) |
| Transfer learning, frozen → fine-tune, class weights, AdamW, early stopping, fixed seeds | `ml/train_vision.py` |
| Yield baselines Linear / RF / GB / XGB + NN, validation-only model selection | `ml/train_yield.py`, `app/services/yield_model.py` |
| Temperature scaling, Eq. 2; `ĉ`, `ŷ`, Eq. 3 | `vision.fit_temperature`, `pipeline.py` |
| Decision-level fusion (and fault tolerance, Sec. IV) | `app/services/pipeline.py` |
| Joint loss, Eq. 4 (feature-level fusion option) | not implemented: the paper recommends decision-level fusion first; see *Next steps* |
| Record `D`, Eq. 5; 10 inference steps (Sec. V-A) | `pipeline.CropSensePipeline.run` |
| Grad-CAM / SHAP | `app/services/explain.py` / `yield_model.explain_rows` |
| Confidence threshold + review flag (Sec. V-B) | `ml/train_vision.pick_threshold`, `pipeline.py` |
| Three-panel UI (Sec. IV-A) | `frontend/src` |
| Privacy: no PII fields, images never written to disk, metadata-only log (Sec. V-C, III-A) | `schemas.FarmInput`, `pipeline._log`, tests |
| 70/15/15 split, farm-disjoint, temporal option (Sec. VI-A) | `yield_model.split_yield`, `train_vision.py` |
| Metrics (Acc, P, R, F1, MAE, RMSE, R², ECE) | `ml/metrics.py` |
| Ablation (Table V), McNemar, Wilcoxon, multi-seed mean ± std | `ml/eval_yield.py`, `ml/eval_vision.py` |
| External field validation | `ml/eval_vision.py --external` |
| Grad-CAM deletion/insertion, SHAP stability, agronomic consistency, agronomist sheet | `ml/eval_explain.py` |

## Run it

**Backend**
```bash
cd backend
pip install -r requirements.txt
python -m ml.train_yield                  # synthetic demo model (or --csv your_real_data.csv)
uvicorn app.main:app --reload             # http://localhost:8000/docs
pytest -q                                 # 36 tests
```

**Frontend**
```bash
cd frontend
npm install && npm run dev                # http://localhost:5173 (proxies /api to :8000)
```

**Everything with Docker:** `docker compose up --build` → UI on `:8080`, API on `:8000`.

## Retrain / reproduce the vision model

The shipped model was trained exactly like this (CPU, ~1 h):
```bash
cd backend
python -m ml.prepare_plantvillage --out data/pv --per-class 200       # leaf-grouped subset, parallel download
python -m ml.train_vision --data data/pv/color --groups data/pv/groups.json --backbone efficientnet_b0_timm \
   --init-weights <timm efficientnet_b0_ra-3dd342df.pth> --batch 16 --head-epochs 3 --ft-epochs 5
python -m ml.export_onnx && bash ml/run_all.sh ...                      # or run the eval scripts individually
```
For a stronger model use a GPU (Colab), `--per-class 100000` (all images) and `--backbone efficientnet_b0_timm` without `--init-weights`
(timm downloads ImageNet weights itself).

### Original instructions

1. Download PlantVillage (the *color* folder; one sub-folder per class, e.g. `Tomato___Late_blight`).
2. `cd backend && python -m ml.train_vision --data /path/to/PlantVillage/color --backbone efficientnet_b0`
   - lighter for phones: `--backbone mobilenet_v3_large`
   - writes `weights/vision.pt` (weights + class names + τ + threshold) and `weights/vision_split.json` (exact test files)
3. Restart the API (or `POST /api/admin/reload` with `X-Admin-Token`).

Full protocol, in one go: `bash ml/run_all.sh /path/to/PlantVillage/color [/path/to/field_images]`.
Results land in `backend/reports/metrics.json` and appear in the app's **Research** tab.

## Using real yield data

CSV with: `farm_id, year, crop, soil_ph, nitrogen, phosphorus, potassium, rainfall_mm, temperature_c, humidity_pct, irrigation,
area_ha (or area_acres), sowing_month, prev_yield_1, prev_yield_2, disease_prob, disease_conf, yield_t_ha`.
Predictors must be available **before** harvest (no leakage), and no farm may be in both train and test (enforced).
For the fusion model you need plots that have both a leaf image and farm data from the same plot and period; run the vision
model on those images to fill `disease_prob` / `disease_conf`.

## Deploy on Render free tier (512 MB)

The training stack (PyTorch ~500 MB RAM alone, SHAP/numba) does not fit, so serving uses a separate, torch-free path:
vision runs on **ONNX Runtime** with an exact numpy Grad-CAM, yield SHAP uses XGBoost's built-in TreeSHAP.
Measured in a clean virtualenv with only `requirements-serve.txt` (MobileNetV3-Small, 1600×1200 photos, Grad-CAM + SHAP on every
request): **307 MB at startup, 348 MB peak after 8 requests**. EfficientNet-B0 is larger, expect roughly 400 MB (not measured).
The ONNX path matches PyTorch to ~1e-8 on logits and >0.999 Grad-CAM correlation (`tests/test_onnx.py`, all three backbones).

1. Train on your machine / Colab (needs `requirements.txt`): `python -m ml.train_vision --data ...`, `python -m ml.train_yield`.
2. Export for serving: `python -m ml.export_onnx` (needs `pip install onnx onnxruntime`) → `weights/vision.onnx`, `vision_head.npz`, `vision_meta.json`.
3. **Commit** `backend/weights/{yield.joblib,vision.onnx,vision_head.npz,vision_meta.json}` (a few MB to ~25 MB; `.pt` files stay out of git).
4. Push to GitHub → Render → *New → Blueprint* → pick the repo (`render.yaml` creates the API as a free Docker service using
   `backend/Dockerfile.serve`, and the UI as a free static site).
5. Open the static-site URL. The first request after 15 min idle takes 30–60 s (the UI shows a "server waking up" banner).
   Optional: ping `/api/health` every 10 min (e.g. UptimeRobot) to keep it awake.

Free-tier limits to remember: 0.1 CPU (a request takes ~1 s instead of ~0.1 s), ephemeral disk (History tab and logs reset on
restart), 750 instance-hours/month. `Dockerfile.serve` and `render.yaml` were written but could **not** be test-built here
(no Docker daemon in my sandbox); the same app + `requirements-serve.txt` were run in a clean venv instead.
If Render's build complains, send me the log.

## Caveats you should know

- `app/knowledge.py` crop parameters feed the *synthetic* generator only; they are illustrative, not calibrated agronomy.
- PlantVillage crops with a yield model: tomato, potato, maize, pepper, grape, soybean. Other classes still get a diagnosis; the yield
  model simply doesn't use their disease evidence. Rice and cotton have experimental classes (tiny data); groundnut, chilli and sugarcane have **no** leaf-disease classes until you add data.
- "Fusion without calibration" in `eval_yield.py` simulates raw probabilities on synthetic data (a monotone transform that tree models
  ignore, so that row shows no difference). It becomes meaningful with real raw softmax outputs.
- Advice text is general IPM guidance with no chemical doses, always pointing to the local KVK / agriculture officer.
- Lab images (PlantVillage) overstate field accuracy; collect Kurnool/Andhra field photos and report `--external` numbers.
- PlantVillage has no "not a leaf" class: a random non-leaf photo still gets a (low-confidence, usually withheld) label.
- The `--per-class` subset, single seed and CPU epochs are a budget choice; the full dataset and several seeds will give tighter numbers.

## Next steps (matches the paper's future work)

Field-image collection, temporal weather models (replace season aggregates with sequences), feature-level fusion with the joint
loss of Eq. 4, quantised MobileNet for on-device inference, Hindi and other languages, retrieval-based agronomy advice as a separate module.

## Feedback loop and field data (Tier 1)

- `POST /api/feedback` (verdict, optional correct label, `consent` flag + photo). Photos are stored only with consent, re-encoded
  (EXIF/GPS removed) and capped at 512 px. Storage is SQLite by default; set `DATABASE_URL` (PostgreSQL, needs `psycopg[binary]`)
  for durable storage. **Render free disk is ephemeral: without `DATABASE_URL` feedback is lost on restart.** The Postgres path
  uses the same SQL but was not exercised here (SQLite is covered by tests).
- Admin export: `GET /api/admin/feedback` and `/api/admin/feedback/{id}/photo` with `X-Admin-Token` (`ADMIN_TOKEN`).
- `python -m ml.ingest_feedback --api <url> --out data/field_feedback` builds a labelled folder. Farmer labels are not ground
  truth: have an agronomist review before training.
- Rebuild the field training set: `ml.prepare_plantvillage` → `ml.prepare_extra` → `ml.build_union` → `ml.train_vision --splits ... --strong-aug`
  → `ml.export_onnx` → `ml.train_ood` → `ml.eval_field`.

## Farmer features (Tier 2)

- **Weather auto-fill**: search a village/town or use GPS; the browser calls Open-Meteo directly (free, no key) and fills season-to-date
  rainfall, mean temperature and mean humidity from the sowing month (max 150 days, archive lags ~5 days). The place never reaches
  the CropSense server. Open-Meteo was not reachable from my build sandbox, so this was tested with mocked responses in a real browser,
  not against the live service.
- **Telugu / English voice**: "Listen" reads the diagnosis, advice and yield aloud (browser speech synthesis; needs a Telugu voice
  installed on the phone), and a 🎤 next to each number field fills it by voice (browser speech recognition: Chrome/Edge/Safari; Chrome
  sends the audio to Google's speech service). Spoken Telugu numbers are only understood for 0–10, digits and decimals work for all.
- **Expected income**: yield × area × price per quintal, with the yield model's 90 % band. Default price is the Kharif 2026-27
  **MSP** (rice 2,441; cotton 8,267; groundnut 7,517; soybean 5,708; maize 2,410 = 2025-26 MSP + reported ₹10 rise, derived). MSP is a
  floor price, not the mandi price; other crops need a price typed in. Live Agmarknet prices are **not** integrated (needs a data.gov.in
  API key and network access I did not have).
- **PWA / offline**: installable from the browser menu; the app shell, last crop list and last result open without internet.
  Diagnosis and yield estimates still need the server (no on-device model yet).

## Community and decision-support features (Tier 3)

- **Severity estimate**: share of the leaf area that is not healthy green (GrabCut leaf mask + HSV rule), shown with the counted pixels
  in red. **Weak**: no pixel-level ground truth exists, and as a proxy it ranks diseased above healthy leaves only ~65 % of the time
  (AUC 0.65 on PlantVillage, 0.66 on PlantDoc; `reports/severity_eval.json`). Shown as a rough hint, not a measurement.
- **Accounts + history**: username/password only (scrypt, signed 30-day tokens). History stores the diagnosis summary, never the photo;
  users can delete scans and their whole account. Set `AUTH_SECRET` or logins reset at every restart.
- **District outbreak map**: a signed-in farmer can share a scan *anonymously* (district + disease, no user id). A district/disease
  appears only with >= 3 reports in 30 days (k-anonymity, `OUTBREAK_K`), and only confident non-experimental diagnoses count. Reports
  are unverified and one person can open many accounts, so treat it as an early hint, not surveillance. The map is bubbles on approximate
  district centroids (no boundary shapes).
- **Cited guidance** (`app/data/guidance.json`, `/api/guidance/ask`): passages condensed from extension/ICAR-TNAU pages, each with its
  links, retrieved by disease class or by TF-IDF search. No generated advice, no pesticide names or doses. Most sources are
  non-Indian university extension pages (Minnesota, NC State, UF/IFAS, Cornell, Penn State, UConn) plus one TNAU page; the Telugu
  text is my draft translation. Have a KVK officer review before field use. Covered: tomato (late/early blight, septoria, bacterial spot,
  leaf curl virus), potato blights, maize leaf diseases, grape black rot.
- **WhatsApp bot** (`app/services/whatsapp.py`, Meta Cloud API): webhook at `/api/whatsapp/webhook`; photo in, diagnosis out in Telugu
  or English; signature-checked, rate-limited, phone numbers never stored. Setup: create a Meta developer app with WhatsApp, set
  `WHATSAPP_VERIFY_TOKEN`, `WHATSAPP_APP_SECRET`, `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_ID` on Render, and register
  `https://<api>/api/whatsapp/webhook` as the callback. **Not tested against live WhatsApp** (needs a Meta business account); unit tests
  mock the HTTP calls. On the free tier the first message after idle can time out while the server wakes.
