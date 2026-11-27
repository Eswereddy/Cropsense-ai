"""Vision evaluation (paper Sec. VI-A/B/C): test metrics, calibration (ECE, reliability), selective prediction,
and external field-image validation.

    python -m ml.eval_vision                                   # internal (lab) test split from training
    python -m ml.eval_vision --external /path/to/field_images  # independent field set (same class folders)

The test split is the exact one saved by ml/train_vision.py (weights/vision_split.json).
Outputs: reports/metrics.json (section vision_eval / vision_external) and reports/fig_reliability.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from app.config import METRICS_JSON, REPORTS_DIR, VISION_CKPT
from app.services.vision import VisionService

from .metrics import classification_metrics, mcnemar_exact, reliability


def predict_paths(svc: VisionService, paths: list[str]):
    raw, cal = [], []
    for p in paths:
        x = svc.preprocess(Image.open(p).convert("RGB"))
        lg = svc.logits(x)
        raw.append(torch.softmax(lg, -1).numpy())
        cal.append(torch.softmax(lg / svc.tau, -1).numpy())
    return np.array(raw), np.array(cal)


def eval_set(svc: VisionService, paths: list[str], labels: np.ndarray) -> dict:
    raw, cal = predict_paths(svc, paths)
    pred = cal.argmax(1)
    out = {"n": len(paths), **classification_metrics(labels, pred),
           "ece_uncalibrated": reliability(raw, labels)["ece"], "ece_calibrated": reliability(cal, labels)["ece"],
           "reliability_calibrated": reliability(cal, labels)["bins"], "reliability_uncalibrated": reliability(raw, labels)["bins"]}
    conf = cal.max(1)
    out["selective"] = []
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        m = conf >= t
        out["selective"].append({"threshold": t, "coverage": float(m.mean()),
                                 "accuracy_on_accepted": float((pred[m] == labels[m]).mean()) if m.any() else None})
    out["_correct"] = (pred == labels)
    out["_raw_correct"] = (raw.argmax(1) == labels)
    return out


def plot_reliability(res: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="#888", label="perfect")
    for key, lab in (("reliability_uncalibrated", "raw softmax"), ("reliability_calibrated", "temperature-scaled")):
        b = res[key]
        ax.plot([x["conf"] for x in b], [x["acc"] for x in b], "o-", label=lab)
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend(); ax.set_title("Reliability diagram")
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", help="folder of field images, sub-folders named like the training classes")
    ap.add_argument("--split", default=str(VISION_CKPT.with_name("vision_split.json")))
    a = ap.parse_args()
    svc = VisionService(VISION_CKPT)
    assert svc.loaded, "train the vision model first (ml/train_vision.py)"
    cls = {c: i for i, c in enumerate(svc.class_names)}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cur = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}

    split = json.loads(Path(a.split).read_text())
    paths = split["test"]
    labels = np.array([cls[Path(p).parent.name] for p in paths])
    res = eval_set(svc, paths, labels)
    plot_reliability(res, REPORTS_DIR / "fig_reliability.png")
    mc = mcnemar_exact(res["_raw_correct"], res["_correct"])
    res["mcnemar_raw_vs_calibrated"] = mc
    res.pop("_correct"); res.pop("_raw_correct")
    cur["vision_eval"] = {"checkpoint_smoke": svc.smoke, **res}
    print("lab test:", {k: round(v, 4) for k, v in res.items() if isinstance(v, float)})

    if a.external:
        ext = Path(a.external)
        ps, ys = [], []
        for d in sorted(p for p in ext.iterdir() if p.is_dir()):
            if d.name not in cls:
                print("skip unknown class folder:", d.name)
                continue
            for f in d.iterdir():
                if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    ps.append(str(f)); ys.append(cls[d.name])
        r2 = eval_set(svc, ps, np.array(ys))
        r2.pop("_correct"); r2.pop("_raw_correct")
        cur["vision_external"] = r2
        drop = res["accuracy"] - r2["accuracy"]
        cur["vision_external"]["accuracy_drop_vs_lab"] = float(drop)
        print(f"external field set: acc={r2['accuracy']:.4f} (drop vs lab {drop:+.4f})")

    METRICS_JSON.write_text(json.dumps(cur, indent=2))
    print("written ->", METRICS_JSON)


if __name__ == "__main__":
    main()
