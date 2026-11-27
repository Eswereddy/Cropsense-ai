"""Explanation-layer evaluation (paper Sec. VI-C): explanations never change predictions, so they are NOT scored with
accuracy. Instead:

  * Grad-CAM faithfulness: deletion / insertion curves (AUC) on test images
  * SHAP stability: rank correlation of attributions under small input perturbations / different backgrounds
  * SHAP agronomic consistency: share of cases where the sign of the attribution matches expert expectation
    (more disease evidence should not raise yield, ...)
  * agronomist review: sheet template written to reports/agronomist_review.csv (manual step)

    python -m ml.eval_explain --n-images 100 --n-farms 60
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import spearmanr

from app.config import METRICS_JSON, REPORTS_DIR, VISION_CKPT, YIELD_BUNDLE
from app.knowledge import EXPECTED_DIRECTION
from app.services import yield_model as ym
from app.services.explain import GradCAM
from app.services.vision import VisionService, gradcam_layer


def _auc(ys):  # normalised trapezoid over [0,1]
    ys = np.asarray(ys)
    return float(np.trapezoid(ys, np.linspace(0, 1, len(ys))))


@torch.no_grad()
def _prob(svc, x, c):
    return torch.softmax(svc.model(x), -1)[0, c].item()


def deletion_insertion(svc, x, cam, c, steps=20):
    """Remove (deletion) / reveal (insertion) pixels in order of Grad-CAM importance, track p(class)."""
    flat = np.argsort(-cam.reshape(-1))
    H, W = cam.shape
    base = torch.zeros_like(x)                        # zero in normalised space = mean-colour image
    dele, ins = [], []
    for s in range(steps + 1):
        k = int(len(flat) * s / steps)
        mask = np.zeros(H * W, dtype=np.float32); mask[flat[:k]] = 1
        m = torch.from_numpy(mask.reshape(1, 1, H, W)).to(x.device)
        dele.append(_prob(svc, x * (1 - m) + base * m, c))
        ins.append(_prob(svc, base * (1 - m) + x * m, c))
    return _auc(dele), _auc(ins)


def eval_gradcam(svc, n_images):
    split = json.loads(Path(VISION_CKPT.with_name("vision_split.json")).read_text())
    paths = split["test"][:n_images]
    d_auc, i_auc = [], []
    gc = GradCAM(svc.model, gradcam_layer(svc.model, svc.backbone))
    try:
        for p in paths:
            x = svc.preprocess(Image.open(p).convert("RGB"))
            cam, c = gc(x)
            d, i = deletion_insertion(svc, x, cam, c)
            d_auc.append(d); i_auc.append(i)
    finally:
        gc.close()
    return {"n": len(paths), "deletion_auc_mean": float(np.mean(d_auc)), "insertion_auc_mean": float(np.mean(i_auc)),
            "reading": "lower deletion AUC and higher insertion AUC = more faithful"}


def eval_shap(df_rows: pd.DataFrame, bundle, seeds=3):
    entry = bundle["fused"]
    pipe, bg = entry["pipeline"], bundle["background"]
    rng = np.random.default_rng(0)
    base = ym.explain_rows(pipe, df_rows, bg, True)
    rho = []
    for s in range(seeds):
        noisy = df_rows.copy()
        for c in ("soil_ph", "nitrogen", "phosphorus", "potassium", "rainfall_mm", "temperature_c", "humidity_pct"):
            noisy[c] = noisy[c] * (1 + rng.normal(0, 0.02, len(noisy)))   # ~2% measurement noise
        bg2 = bg.sample(frac=0.7, random_state=s)                        # different background
        alt = ym.explain_rows(pipe, noisy, bg2, True)
        for a, b in zip(base, alt):
            fa = {d["feature"]: d["shap_t_ha"] for d in a}
            fb = {d["feature"]: d["shap_t_ha"] for d in b}
            keys = sorted(fa)
            r = spearmanr([fa[k] for k in keys], [fb[k] for k in keys]).statistic
            if not np.isnan(r): rho.append(r)
    agree, total = 0, 0
    for items, (_, row) in zip(base, df_rows.iterrows()):
        for it in items:
            exp = EXPECTED_DIRECTION.get(it["feature"])
            if exp is None: continue
            if it["feature"] == "disease_prob" and row["disease_prob"] < 0.3:   # only meaningful when diseased
                continue
            total += 1
            agree += int(np.sign(it["shap_t_ha"]) == exp or abs(it["shap_t_ha"]) < 1e-3)
    return {"n_farms": len(df_rows), "rank_stability_spearman_mean": float(np.mean(rho)) if rho else None,
            "agronomic_sign_agreement": (agree / total) if total else None, "agronomic_checks": total}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-images", type=int, default=100)
    ap.add_argument("--n-farms", type=int, default=60)
    ap.add_argument("--csv")
    a = ap.parse_args()
    cur = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}
    out = {}

    svc = VisionService(VISION_CKPT)
    if svc.loaded and VISION_CKPT.with_name("vision_split.json").exists():
        out["gradcam"] = eval_gradcam(svc, a.n_images)
        print("gradcam:", out["gradcam"])
    else:
        out["gradcam"] = {"skipped": "no trained vision checkpoint"}

    import joblib
    from .train_yield import load_df
    bundle = joblib.load(YIELD_BUNDLE)
    df, _ = load_df(a.csv, 0)
    _, _, te = ym.split_yield(df, "group", seed=0)
    te = te.dropna(subset=["disease_prob"]).sample(min(a.n_farms, len(te)), random_state=0)
    out["shap"] = eval_shap(te, bundle)
    print("shap:", out["shap"])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sheet = REPORTS_DIR / "agronomist_review.csv"
    with open(sheet, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "image_path", "gradcam_highlights_lesion(1-5)", "top_shap_features_make_sense(1-5)", "comments"])
        for i, p in enumerate(json.loads(Path(VISION_CKPT.with_name("vision_split.json")).read_text())["test"][:30]
                              if VISION_CKPT.with_name("vision_split.json").exists() else []):
            w.writerow([i, p, "", "", ""])
    out["agronomist_review_sheet"] = str(sheet)
    cur["explanation_eval"] = out
    METRICS_JSON.write_text(json.dumps(cur, indent=2))


if __name__ == "__main__":
    main()
