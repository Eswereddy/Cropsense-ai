# Stage 2.2 — Licensing & Usage Decision Matrix

**Source Rules Analyzed:** Official Kaggle Paddy Doctor Competition Rules — Sections 7(A), 7(B), 8, and A.1 (as supplied in Stage 2.2)  
**Clarification Note:** Sponsor clarification has **not** been received yet. All entries strictly use the three mandatory Stage 2.2 status labels:
- `Explicitly permitted by supplied rules`
- `Restricted by supplied rules`
- `Unclear; clarification required`

---

## Complete Stage 2.2 Activity Matrix

| # | Activity / Artifact | Status Label | Controlling Rule(s) | Conditions / Technical Explanation |
|---|---|---|---|---|
| 1 | **Local academic research & education analysis (on participant's secured PC)** | **`Explicitly permitted by supplied rules`** | Section 7(A), Section 7(B) | Section 7(A) explicitly permits academic research, education, and non-commercial/commercial purpose. Must maintain reasonable local security and zero sharing with non-agreeing parties under Section 7(B), plus CC BY 4.0 attribution. |
| 2 | **Local academic model training (on participant's secured PC using local archive)** | **`Explicitly permitted by supplied rules`** | Section 7(A), Section 7(B) | Explicitly permitted under Section 7(A) for the rule-accepting participant, subject to compliance with all other restrictions (reasonable local security, no transmission/availability to non-agreeing persons under Section 7(B), CC BY 4.0 attribution). |
| 3 | **General commercial / non-commercial use purpose (authorization in principle)** | **`Explicitly permitted by supplied rules`** | Section 7(A) | Section 7(A) explicitly authorizes Competition Data use for commercial and non-commercial purposes; however, any actual cloud hosting, artifact distribution, or image sharing remains constrained by Sections 7(B), 8, and pending clarifications below. |
| 4 | **Public redistribution / sharing of original Competition Data images (`train_images/`, `test_images/`, raw ZIP, or curated image splits)** | **`Restricted by supplied rules`** | Section 7(B), Section 7(A) precedence clause | Section 7(B) explicitly bars transmitting, duplicating, publishing, redistributing, or making Competition Data available to anyone who has not agreed to the competition rules. Under Section 7(A), Competition Rules take precedence over CC BY 4.0 in case of conflict. |
| 5 | **Private competition code sharing during the Competition Period** | **`Restricted by supplied rules`** | Section 8 | Section 8 imposes private code sharing restrictions during the Competition Period (outside stated competition exceptions). |
| 6 | **Public sharing of CropSense-XAI training/audit source code (no Competition Data images included)** | **`Explicitly permitted by supplied rules`** | Section 8, Section 7(B) | Section 8 permits public code sharing under its stated conditions (and open-source terms apply to relevant competition code/submissions). Must strictly exclude original Competition Data images and unapproved Competition Data artifacts. |
| 7 | **Non-winning academic models exempt from Section A.1 winner-only open-source submission license** | **`Explicitly permitted by supplied rules`** | Section A.1, Section 7(A) | Section A.1's Open Source winner-license obligation applies specifically to a **Competition winner's winning Submission**, **not** to every academic model trained under Section 7(A). *(Retention/public release of derived weights still remains `Unclear; clarification required` independently under Question 9–10.)* |
| 8 | **Private Google Colab upload & Google Drive storage (personal single-user training compute)** | **`Unclear; clarification required`** | Section 7(B), Section 7(A) precedence clause | Section 7(B) forbids transmitting, duplicating, or making Competition Data available to non-agreeing parties and takes precedence over CC BY 4.0 on conflict. Uploading to Google Drive/Colab involves third-party cloud infrastructure; pending explicit sponsor clarification (`sponsor_clarification_email.md`). |
| 9 | **Retention of derived model weights (`.pth` / `.onnx` checkpoints trained on Competition Data)** | **`Unclear; clarification required`** | Section 7(A), Section 7(B) | Derived model weights are mathematically distinct from original image files, but long-term post-audit retention terms relative to Section 7(B) / Competition IP rules are not explicitly spelled out in the supplied rules summary; pending sponsor clarification. |
| 10 | **Public distribution / release of derived model weights (open checkpoints for reproducibility or commercial deployment)** | **`Unclear; clarification required`** | Section 7(A), Section 7(B), Section 8, Section A.1 | Even though weights are not raw images and Section A.1 applies only to winning Submissions, public distribution of model weights trained on Kaggle Competition Data requires sponsor confirmation that Section 7(B) / Section 8 impose no restriction; pending sponsor clarification. |

---

## Immediate Action Boundary

1. **Wait on Cloud Upload & Weight Release:** Do **not** upload curated images to Google Drive or Google Colab, and do **not** publish or distribute trained weights until the sponsor reply is received (or direct IEEE DataPort `10.21227/hz4v-af08` licensing is independently verified).
2. **Proceed Locally Only If Needed Later (With Attribution & Security):** Only local execution on the rule-accepting participant's secured computer is currently `Explicitly permitted by supplied rules`. No training or cloud upload has been started in Stage 2.2.
