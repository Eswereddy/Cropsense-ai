# Tomato specialist (15 classes + early warning)

Added alongside the 47-class app. Existing endpoints and model weights are unchanged.

## What it does
- `POST /api/tomato/predict` (image, lang=en|te): disease / pest / deficiency, confidence, Grad-CAM, causes, effects, spread, prevention.
- `POST /api/tomato/early-warning` (daily temp_c, humidity_pct, rain_mm): which problems the forecast favours, before symptoms show.
- `GET /api/tomato/classes`: the knowledge for all 15 classes.
- UI: the "🍅 Tomato" tab (Open-Meteo 7-day forecast for an AP district).

## Test results (exported ONNX model; `backend/reports/tomato/eval.json`)
| Test photos | n | New 15-class | Old 47-class, same photos and shared classes |
|---|---:|---:|---:|
| PlantVillage (lab) | 854 | 97.7% | 91.3% |
| Tomato-Village (India field) | 461 (164 shared) | 92.2% all, 87.8% shared | 45.1% |
| PlantDoc (web field) | 69 | 53.6% | 42.0% |

Read these with care:
- On web photos from anywhere (PlantDoc) it is right only about half the time. Do not treat it as reliable there.
- Tomato-Village photos come from one region and may include consecutive shots of the same plant; only identical-looking
  near-duplicates were removed, so 92% is probably optimistic for a new farm.
- The starting weights came from the old model, which may have seen some PlantVillage test leaves.
- Potassium deficiency has only 8 test photos.
- Not-a-leaf gate: accepts 96.2% of leaf test photos, rejected all 150 ImageNet non-leaf photos.
- Early-warning rules are screening heuristics from extension pages, not validated against field outbreaks.
  Rules marked `proxy` rest on qualitative statements and never report "high".
- Powdery mildew, bacterial wilt, Fusarium wilt and fruit diseases are NOT covered.

## Data and checkpoints
`backend/data/tomato/` holds the photos (see `DATASET_NOTICE.md`). `backend/checkpoints/tomato/` holds the training checkpoints.

## Retrain (from backend/)
The shipped weights came from runs that were interrupted and resumed, so these commands reproduce the recipe approximately, not bit for bit.

```bash
git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset ../pv
git clone --depth 1 https://github.com/mamta-joshi-gehlot/Tomato-Village ../tv
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset ../pd
python -m ml.prepare_tomato --pv ../pv --tv ../tv --pd ../pd --out data/tomato
python -m ml.onnx_to_init --data data/tomato --out data/leaf_init.pth
mkdir -p weights/tomato
REPORTS_DIR=reports/tomato python -m ml.train_vision --data data/tomato/color --splits data/tomato/splits.json \
  --backbone efficientnet_b0_timm --init-weights data/leaf_init.pth --strong-aug --head-epochs 1 --ft-epochs 2 --out data/stage1.pt
python -m ml.finetune_tomato --ckpt data/stage1.pt --out data/tomato.pt
python -m ml.export_onnx --ckpt data/tomato.pt --outdir weights/tomato
# not-a-leaf gate: put ImageNet sample photos (github.com/EliSchwartz/imagenet-sample-images) as .jpg in data/extra/nonleaf
python -m ml.train_ood --union data/tomato --extra data/extra --weights weights/tomato --out weights/tomato/ood.npz
python -m ml.eval_tomato
```
Dataset licences differ; check each repository before redistributing images or using the model commercially.
