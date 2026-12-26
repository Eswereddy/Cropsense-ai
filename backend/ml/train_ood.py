"""Train the not-a-leaf gate on frozen pooled features of the SERVED vision model.

    python -m ml.train_ood --union data/union --extra data/extra --weights weights --out weights/ood.npz
Positives: leaf photos (PlantVillage subset, PlantDoc, cotton, rice). Negatives: 1,000 ImageNet photos (one per class).
Held out: PlantDoc official test photos (positives) and 30 % of the ImageNet photos (negatives). The threshold is chosen on a
validation slice (PlantDoc val + 15 % ImageNet) as the lowest value with <=2 % false rejection of real leaves, then reported on
the held-out test slice. Limits: ImageNet is a proxy for "things a farmer might photograph by mistake" (people, hands, soil,
animals, vehicles, food); blank walls / screenshots / documents are NOT covered.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--union", required=True); ap.add_argument("--extra", required=True)
    ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pv-n", type=int, default=1500); ap.add_argument("--max-fa", type=float, default=0.02)
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    from app.services import vision_onnx as vo
    w = Path(a.weights)
    vo.ONNX_PATH, vo.HEAD_PATH, vo.META_PATH = w / "vision.onnx", w / "vision_head.npz", w / "vision_meta.json"
    svc = vo.OnnxVisionService()
    assert svc.loaded
    rng = random.Random(0)
    union, extra = Path(a.union), Path(a.extra)
    splits = json.loads((union / "splits.json").read_text())
    imgs = sorted((union / "color").rglob("*.jpg")) + sorted((union / "color").rglob("*.JPG"))
    items = []   # (path, label 1=leaf/0=not, slice)
    pv = [p for p in imgs if "/pv__" in p.as_posix()]
    for p in rng.sample(pv, min(a.pv_n, len(pv))):
        items.append((p, 1, rng.choice(["train"] * 8 + ["val"] + ["test"])))
    for p in imgs:
        if "/pv__" in p.as_posix():
            continue
        rel = p.relative_to(union / "color").as_posix()
        sp = splits.get(rel, "train")
        items.append((p, 1, sp))
    neg = sorted((extra / "nonleaf").glob("*.jpg"))
    rng.shuffle(neg)
    for i, p in enumerate(neg):
        items.append((p, 0, "train" if i < 0.7 * len(neg) else "val" if i < 0.85 * len(neg) else "test"))
    feats = []
    for i, (p, y, sp) in enumerate(items):
        svc.logits(svc.preprocess(Image.open(p).convert("RGB")))
        feats.append(svc.last_pooled.copy())
        if i % 500 == 0:
            print(f"  features {i}/{len(items)}", flush=True)
    X = np.stack(feats).astype(np.float64); y = np.array([t[1] for t in items]); sl = np.array([t[2] for t in items])
    tr = sl == "train"
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=2000).fit((X[tr] - mu) / sd, y[tr])
    z = lambda m: 1 / (1 + np.exp(-(((X[m] - mu) / sd) @ clf.coef_[0] + clf.intercept_[0])))
    pv_ = z(sl == "val"); yv = y[sl == "val"]
    cands = np.linspace(0.05, 0.95, 91)
    ok = [t for t in cands if (pv_[yv == 1] < t).mean() <= a.max_fa]
    thr = float(max(ok)) if ok else 0.5       # highest threshold that still keeps leaf false-rejection <= max_fa
    pt = z(sl == "test"); yt = y[sl == "test"]
    res = {"threshold": thr, "n_train": int(tr.sum()), "n_val": int((sl == "val").sum()), "n_test": int((sl == "test").sum()),
           "test_leaf_accepted": round(float((pt[yt == 1] >= thr).mean()), 4),
           "test_nonleaf_rejected": round(float((pt[yt == 0] < thr).mean()), 4),
           "test_leaf_n": int((yt == 1).sum()), "test_nonleaf_n": int((yt == 0).sum()),
           "note": "negatives are ImageNet photos; blank walls, screenshots and documents are not covered"}
    pdt = [i for i in np.where(sl == "test")[0] if "/pd__test" in items[i][0].as_posix()]
    if pdt:
        res["plantdoc_test_leaf_accepted"] = round(float((np.array([z(np.arange(len(sl)) == i)[0] for i in pdt]) >= thr).mean()), 4)
    print(json.dumps(res, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, mu=mu, sd=sd, w=clf.coef_[0], b=clf.intercept_[0], threshold=thr)
    if a.report:
        Path(a.report).write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
