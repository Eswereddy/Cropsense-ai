"""Proxy validation of the severity estimator: do diseased leaves score higher than healthy ones?

    python -m ml.eval_severity --union data/union --out reports/severity_eval.json
Reports AUC (diseased vs healthy of the same crop pooled), median % for each group and band shares, separately for PlantVillage (lab)
and PlantDoc test (field). No pixel-level masks exist, so this is NOT a measurement of segmentation accuracy.
"""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import cv2, numpy as np
from app.services import severity


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--union", required=True); ap.add_argument("--out", default="")
    ap.add_argument("--n", type=int, default=250)
    a = ap.parse_args()
    rng = random.Random(0)
    files = sorted((Path(a.union) / "color").rglob("*.jp*g")) + sorted((Path(a.union) / "color").rglob("*.JPG"))
    out = {}
    for src, tag in (("pv", "/pv__"), ("pd", "/pd__test")):
        grp = {"healthy": [], "diseased": []}
        pool = [f for f in files if tag in f.as_posix()]
        for k in ("healthy", "diseased"):
            cand = [f for f in pool if (f.parent.name.lower().endswith("healthy")) == (k == "healthy")]
            for f in rng.sample(cand, min(a.n, len(cand))):
                im = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
                r = severity.estimate(im)
                if r["percent"] is not None:
                    grp[k].append(r["percent"])
        out[src] = {"n_healthy": len(grp["healthy"]), "n_diseased": len(grp["diseased"]),
                    "median_pct_healthy": round(float(np.median(grp["healthy"])), 1),
                    "median_pct_diseased": round(float(np.median(grp["diseased"])), 1),
                    "auc_diseased_vs_healthy": round(auc(grp["diseased"], grp["healthy"]), 3),
                    "healthy_called_mild": round(float(np.mean(np.array(grp["healthy"]) < severity.MILD)), 3),
                    "diseased_called_mild": round(float(np.mean(np.array(grp["diseased"]) < severity.MILD)), 3)}
        print(src, out[src], flush=True)
    out["note"] = "Proxy check only (no pixel-level ground truth). AUC = P(diseased leaf scores higher than healthy leaf)."
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
