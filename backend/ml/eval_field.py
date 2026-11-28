"""Per-source test metrics of the SERVED (ONNX) model on the union dataset's held-out test images.

    python -m ml.eval_field --union data/union --weights weights --split weights/vision_split.json --out reports/field_eval.json
Sources: pv (PlantVillage lab, leaf-grouped test), pd (PlantDoc OFFICIAL test: real field photos never used for training,
temperature or threshold), cotton/rice (tiny 15 % test slices, experimental).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
from ml.metrics import classification_metrics, ece


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from app.services import vision_onnx as vo
    w = Path(a.weights)
    vo.ONNX_PATH, vo.HEAD_PATH, vo.META_PATH = w / "vision.onnx", w / "vision_head.npz", w / "vision_meta.json"
    svc = vo.OnnxVisionService()
    names = svc.class_names
    test = json.loads(Path(a.split).read_text())["test"]
    rows = {}
    for p in test:
        p = Path(p)
        src = p.name.split("__")[0]
        im = Image.open(p).convert("RGB")
        pr = svc.calibrated_probs(svc.logits(svc.preprocess(im)))
        rows.setdefault(src, []).append((names.index(p.parent.name), pr))
    out = {"threshold": svc.threshold}
    for src, items in rows.items():
        y = np.array([i[0] for i in items]); P = np.stack([i[1] for i in items])
        pred = P.argmax(1); conf = P.max(1); acc = float((pred == y).mean()); acc_m = conf >= svc.threshold
        top3 = float(np.mean([yy in np.argsort(-pp)[:3] for yy, pp in zip(y, P)]))
        f1s = []
        for c in np.unique(y):
            tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        out[src] = {"n": len(y), "accuracy": round(acc, 4), "macro_f1_present_classes": round(float(np.mean(f1s)), 4),
                    "top3": round(top3, 4), "ece": round(float(ece(P, y)), 4) if callable(ece) else None,
                    "coverage_at_threshold": round(float(acc_m.mean()), 4),
                    "accuracy_on_accepted": round(float((pred[acc_m] == y[acc_m]).mean()), 4) if acc_m.any() else None}
        print(src, out[src], flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
