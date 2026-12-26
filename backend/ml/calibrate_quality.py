"""Choose / report photo-quality thresholds: clean photos (PlantVillage + PlantDoc) vs synthetically degraded copies.

    python -m ml.calibrate_quality --data data/union/color [--n 400]
Reports, per issue, the false-alarm rate on clean photos and the detection rate on degraded copies at the shipped thresholds.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import cv2, numpy as np
from app.services import quality


def degrade(rgb, kind, rng):
    if kind == "blur":
        return cv2.GaussianBlur(rgb, (0, 0), rng.uniform(4, 9))
    if kind == "dark":
        return np.clip(rgb.astype(np.float32) * rng.uniform(0.1, 0.22), 0, 255).astype(np.uint8)
    if kind == "bright":
        return np.clip(rgb.astype(np.float32) * 0.4 + rng.uniform(170, 200), 0, 255).astype(np.uint8)
    if kind == "low_contrast":
        return np.clip(128 + (rgb.astype(np.float32) - 128) * rng.uniform(0.05, 0.12), 0, 255).astype(np.uint8)
    if kind == "too_small":
        return cv2.resize(rgb, (rng.randint(60, 100),) * 2)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rng = random.Random(0)
    files = sorted(Path(a.data).rglob("*.jpg")) + sorted(Path(a.data).rglob("*.JPG"))
    pd_ = [f for f in files if "/pd__" in f.as_posix()]; pv = [f for f in files if "/pv__" in f.as_posix()]
    pick = rng.sample(pv, min(a.n // 2, len(pv))) + rng.sample(pd_, min(a.n // 2, len(pd_)))
    res = {"n_clean": len(pick), "false_alarm": {}, "detect": {}}
    imgs = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in pick]
    fa = {}
    for im in imgs:
        for i in quality.check(im)["issues"]:
            fa[i] = fa.get(i, 0) + 1
    res["false_alarm"] = {k: round(fa.get(k, 0) / len(imgs), 3) for k in quality.MESSAGES}
    res["clean_any_issue"] = round(sum(1 for im in imgs if not quality.check(im)["ok"]) / len(imgs), 3)
    for kind in quality.MESSAGES:
        hit = sum(kind in quality.check(degrade(im, kind, rng))["issues"] for im in imgs)
        res["detect"][kind] = round(hit / len(imgs), 3)
    res["thresholds"] = quality.T
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
