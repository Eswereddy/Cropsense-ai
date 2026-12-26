"""Honest test-set report for the tomato model, per photo source, next to the previously shipped 47-class model.

    python -m ml.eval_tomato --data data/tomato
Evaluates the exported ONNX files (what the server runs). Writes reports/tomato/eval.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score

from app.config import REPORTS_DIR, WEIGHTS_DIR
from app.services.ood import LeafGate
from app.services.tomato import TomatoVision
from app.services.vision_onnx import OnnxVisionService

SOURCES = {"pv": "PlantVillage (lab)", "tv": "Tomato-Village (India field)", "pd": "PlantDoc (web field)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tomato")
    a = ap.parse_args()
    data = Path(a.data)
    splits = json.loads((data / "splits.json").read_text())
    test = sorted(k for k, v in splits.items() if v == "test")
    new, old, gate = TomatoVision(), OnnxVisionService(), LeafGate()
    assert new.loaded and old.loaded
    old_names = set(old.class_names)
    rows = []
    for rel in test:
        img = Image.open(data / "color" / rel).convert("RGB")
        p = new.calibrated_probs(new.logits(new.preprocess(img)))
        q = old.calibrated_probs(old.logits(old.preprocess(img)))
        leaf = gate.p_leaf(old.last_pooled)
        rows.append((rel.split("/")[1][:2], rel.split("/")[0], new.class_names[int(p.argmax())], float(p.max()),
                     old.class_names[int(q.argmax())], leaf is None or leaf >= gate.threshold))
    out = {"threshold": new.threshold, "classes": len(new.class_names), "by_source": {}, "per_class_recall": {}}
    for tag, label in [*SOURCES.items(), ("all", "All test photos")]:
        r = [x for x in rows if tag in ("all", x[0])]
        y, pred, conf = [x[1] for x in r], [x[2] for x in r], np.array([x[3] for x in r])
        acc_mask = conf >= new.threshold
        shared = [x for x in r if x[1] in old_names]
        out["by_source"][label] = {
            "n": len(r), "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=sorted(set(y)), average="macro", zero_division=0),
            "answered": float(acc_mask.mean()),
            "accuracy_when_answered": float(np.mean([a_ == b for a_, b, m in zip(y, pred, acc_mask) if m])),
            "leaf_gate_accepts": float(np.mean([x[5] for x in r])),
            "shared_classes_n": len(shared),
            "shared_classes_new_accuracy": float(np.mean([x[1] == x[2] for x in shared])) if shared else None,
            "shared_classes_old47_accuracy": float(np.mean([x[1] == x[4] for x in shared])) if shared else None,
        }
    labels = sorted({x[1] for x in rows})
    rec = recall_score([x[1] for x in rows], [x[2] for x in rows], labels=labels, average=None, zero_division=0)
    out["per_class_recall"] = {c: {"recall": float(v), "n": sum(x[1] == c for x in rows)} for c, v in zip(labels, rec)}
    (REPORTS_DIR / "tomato").mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "tomato" / "eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
