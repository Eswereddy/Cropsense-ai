# CropSense-XAI — Project Overview

**Project:** *CropSense-XAI: A Multimodal Deep Learning Framework for Explainable Disease Diagnosis and Yield Estimation in Precision Agriculture*

CropSense-XAI is a resource-efficient precision agriculture decision-support system pairing computer-vision leaf disease diagnosis (`ONNX Runtime` + analytical `Grad-CAM`) with agronomic crop-yield estimation (`XGBoost` + `TreeSHAP`) in a bilingual (**English and Telugu**) React 18 PWA + FastAPI web application.

## Core Design Principles
1. **Explainability & Caution First:** Withholds predictions below calibrated confidence `0.70`, runs Tier-1 photo quality checks (`blur`, `luma`, `contrast`, `min_side`) and a not-a-leaf gate (`0.44`), and directs farmers to local Krishi Vigyan Kendras (KVK) without inventing chemical dosages.
2. **Privacy & Fault Tolerance:** Missing/corrupt images gracefully fall back to structured-only yield estimation; missing farm inputs return disease-only diagnosis; no leaf images or PII are stored in prediction logs.
3. **Scientific Separation & Honest Disclosure:** Strictly distinguishes the active `47`-class `EfficientNet-B0` shipping prototype (`57.63%` real field accuracy on PlantDoc vs `94.82%` lab), the synthetic `XGBoost` yield regressor (`12,600` simulated rows), and the RAM-only 4-class Paddy Doctor `MobileNetV3-Small` research track (`Stages 2.0–5.3`).
