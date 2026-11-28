"""Turn consented farmer feedback into a labelled ImageFolder for retraining / external validation.

    ADMIN_TOKEN=... python -m ml.ingest_feedback --api https://<your-api>.onrender.com --out data/field_feedback
Label = the farmer's chosen true_label when the verdict is 'wrong', or the model's prediction when the verdict is 'correct'.
'unsure' and 'other'/'not_leaf' entries are skipped (not_leaf photos go to nonleaf/ for the leaf gate). Farmer labels are NOT
ground truth: have an agronomist review the folder before training on it, and keep these photos out of the test split of any
model that trained on them.
"""
from __future__ import annotations
import argparse, json, os, urllib.request
from pathlib import Path


def get(url, token):
    req = urllib.request.Request(url, headers={"X-Admin-Token": token})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--api", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = os.environ["ADMIN_TOKEN"]
    rows = json.loads(get(a.api.rstrip("/") + "/api/admin/feedback", tok))
    out, n = Path(a.out), 0
    for r in rows:
        if not r["consent"]:
            continue
        lab = r["true_label"] if r["verdict"] == "wrong" else r["predicted"] if r["verdict"] == "correct" else None
        if r["true_label"] == "not_leaf":
            lab = "nonleaf"
        if not lab or lab == "other":
            continue
        try:
            img = get(f"{a.api.rstrip('/')}/api/admin/feedback/{r['id']}/photo", tok)
        except Exception:
            continue                                   # entry without a stored photo
        d = out / lab; d.mkdir(parents=True, exist_ok=True)
        (d / f"fb{r['id']}.jpg").write_bytes(img); n += 1
    print(f"{n} photos written to {out}")

if __name__ == "__main__":
    main()
