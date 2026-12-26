# CropSense-XAI — User Guide

## 1. Diagnosing a Leaf Disease & Estimating Crop Yield
1. **Select Language:** Toggle between **English** and **తెలుగు (Telugu)** at the top of the app (`localStorage` persists choice).
2. **Upload Leaf Photo (`ImageInput`):** Upload a clear, close-up RGB photo of a single crop leaf.
   - *Quality Safeguard:* Blurry, dark, overexposed, or very small (`< 120 px`) images trigger automatic warning prompts. Non-leaf objects trigger the not-a-leaf gate (`threshold = 0.44`).
   - *Withheld Predictions:* If calibrated confidence is below `0.70`, CropSense-XAI withholds a confident diagnosis and recommends Krishi Vigyan Kendra (KVK) / agriculture officer verification.
3. **Enter Farm & Agronomic Inputs (`FarmForm`):** Choose crop, soil pH, NPK nutrients, sowing month, irrigation type, farm area (acres), and previous two yields.
   - **Weather Auto-Fill (`WeatherFill`):** Search your town/district (e.g., `Kurnool`) or use GPS to automatically query **Open-Meteo** ERA5 season averages (`rainfall_mm`, `temperature_c`, `humidity_pct`) directly from your browser without sending location data to the CropSense backend.
   - **Voice Input (`Mic`):** Supported browsers can dictate numeric inputs or listen to bilingual readouts.
4. **Review Results (`Results`):**
   - **Disease Prediction + Grad-CAM:** Displays predicted disease, raw & temperature-calibrated confidence, `experimental` badge (for tiny-sample crops like Rice/Cotton), and a Grad-CAM heatmap overlay.
   - **Yield Prediction + SHAP (`t/ha` & `quintal/acre`) + Revenue Estimate:** Displays expected harvest with an empirical 90% error interval and top-10 `TreeSHAP` factor contributions (*explicitly flagged as synthetic-trained model output*).
   - **Guidance (`Guidance`) & Outbreak Map (`Outbreak`):** View cited agronomic guidance, optionally submit consented feedback (`Feedback`), save history to an account (`Account`/`History`), or view `k`-anonymized district outbreak trends (`>= 3` reports).
