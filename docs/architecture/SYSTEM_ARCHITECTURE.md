# CropSense-XAI — System Architecture

## 1. End-to-End Pipeline (`Decision Record D = (ĉ, p_M, ŷ, G, S)`)

```
[Leaf Image] ─► Tier-1 Quality Gate ─► Not-a-Leaf Gate (0.44)
                      │
                      ▼
        EfficientNet-B0 (ONNX Runtime, 47 cls) ─► Logits / T=0.96 ─► Grad-CAM (G)
                                                      │ (p_M if crop matches yield_crop & valid)
[Farm JSON] ──► Open-Meteo Client Autofill ───────────┼─► XGBoost Yield Regressor ─► ŷ + 90% Band + TreeSHAP (S)
```

- **Frontend (`frontend/src/`):** React `18.3.1` + Vite `5.4.21` PWA (`ImageInput`, `FarmForm`, `WeatherFill`, `Mic`, `Results`, `Guidance`, `Feedback`, `History`, `Account`, `Outbreak`, `Research`). All Open-Meteo weather queries run directly in the user's browser (`weather.js`).
- **Backend Serving Path (`backend/app/`):** FastAPI with torch-free `OnnxVisionService` (`vision_onnx.py` + Microsoft-signed `onnxruntime 1.29.0`), `YieldService` (`yield_model.py` + `yield.joblib`), SQLite/PostgreSQL stores (`accounts.py`, `feedback.py`), TF-IDF cited guidance (`guidance.py`), and sliding-window per-IP rate limiting (`RateLimiter` in `main.py`).
- **Research Rice Track (`MobileNetV3-Small`, Not Integrated):** Preserved separately (`Stages 2.7–4.8`); blocked from replacing/augmenting production `vision.onnx` until Stage 5.0/5.1 licensing and compatible 4-class dataset gates pass.
