# Stage 4.7 — License and Permissions Review (`10.17632/fwcj7stb8r.2`)

**Dataset:** `Rice Leaf Disease Image Samples` (`DOI: 10.17632/fwcj7stb8r.2`, Version 2)  
**Verified Official License:** **`CC BY 4.0`** (Creative Commons Attribution 4.0 International)  
**Mendeley Data Licence Record:** `url: http://creativecommons.org/licenses/by/4.0`, `short_name: "CC BY 4.0"`

---

## 1. Permissions Under `CC BY 4.0`

| Activity / Usage Scope | Permitted Under `CC BY 4.0`? | Conditions / Interaction with CropSense-XAI |
|---|---|---|
| **Academic Research & Data Auditing** | **Permitted** | Must provide attribution, link to `CC BY 4.0`, and indicate modifications/filtering if shared. |
| **Local External Model Evaluation (Inference)** | **Permitted** | Permitted cleanly with attribution to Prabira Kumar Sethy et al. (2020) and DOI `10.17632/fwcj7stb8r.2`. |
| **Model Training / Fine-Tuning (If Ever Used)** | **Permitted** (`CC BY 4.0`) | `CC BY 4.0` allows commercial and non-commercial use/adaptation, **however** CropSense-XAI Stage 4.7 restricts this dataset strictly to external validation design so test independence is preserved. |
| **Derived Weight Retention & Redistribution (From THIS Dataset Alone)** | **Permitted** (`CC BY 4.0`) | Weights derived solely from `CC BY 4.0` data may be retained and shared with attribution, without implying creator endorsement. |
| **Cloud / Colab Processing (For THIS Dataset Alone)** | **Permitted** (`CC BY 4.0`) | No Sec 7(B) non-transmission clause exists on Mendeley `10.17632/fwcj7stb8r.2`. |

---

## 2. Interaction with Existing CropSense-XAI Paddy Doctor Model Constraints

**Critical Separation Requirement:**  
Even though `10.17632/fwcj7stb8r.2` (`CC BY 4.0`) allows derived-weight retention and cloud processing, the **model being evaluated in Stage 4.9 / 5.0 is trained on `paddy-disease-classification.zip` (Kaggle Paddy Doctor)**, which remains governed by **Kaggle Competition Rules Section 7(B)** (restricting transmission/duplication/distribution of Competition Data and derived artifacts pending sponsor clarification or Stage 5.0 clearance):
- **External Dataset (`10.17632/fwcj7stb8r.2`):** License **RESOLVED (`CC BY 4.0`)** — no open licensing ambiguity remains for Sethy et al. itself.
- **Model Checkpoint Creation & Deployment (Stage 5.0 Gate):** Remains **GATED** by Paddy Doctor Section 7(B) + Stage 5.0 authorization rules. Zero checkpoints are created or saved during Stage 4.7.

---

## 3. Required Attribution Statement

> *Rice Leaf Disease Image Samples* (Version 2), Prabira Kumar Sethy, Sambalpur University, Mendeley Data, DOI: `10.17632/fwcj7stb8r.2`, licensed under `CC BY 4.0` (`https://creativecommons.org/licenses/by/4.0/`). Primary reference: Sethy, P. K., Barpanda, N. K., Rath, A. K., & Behera, S. K. (2020), *Computers and Electronics in Agriculture*, 175, 105527.
