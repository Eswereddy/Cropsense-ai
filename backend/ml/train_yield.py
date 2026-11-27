"""Train the yield branch: baselines (Linear / RF / GB / XGB) + NN, pick best on validation.

    python -m ml.train_yield                       # synthetic data (flagged as synthetic in the bundle)
    python -m ml.train_yield --csv data/real.csv   # real field data

CSV columns: farm_id, year, crop, soil_ph, nitrogen, phosphorus, potassium, rainfall_mm, temperature_c,
humidity_pct, irrigation, area_ha (or area_acres), sowing_month, prev_yield_1, prev_yield_2,
disease_prob, disease_conf (optional / NaN allowed), yield_t_ha.
Model selection uses ONLY the validation split; the test split is touched once, for the report.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.config import METRICS_JSON, REPORTS_DIR, WEIGHTS_DIR, YIELD_BUNDLE
from app.knowledge import HA_PER_ACRE
from app.services import yield_model as ym

from .data_synth import generate


def load_df(csv: str | None, seed: int) -> tuple[pd.DataFrame, bool]:
    if csv:
        df = pd.read_csv(csv)
        if "area_ha" not in df.columns and "area_acres" in df.columns:
            df["area_ha"] = df["area_acres"] * HA_PER_ACRE
        return df, False
    return generate(seed=seed), True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--split", choices=["group", "temporal"], default="group")
    ap.add_argument("--seeds", type=int, default=3, help="repeat seed-dependent models, report mean/std")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(YIELD_BUNDLE))
    a = ap.parse_args()

    df, synthetic = load_df(a.csv, a.seed)
    tr, va, te = ym.split_yield(df, a.split, seed=a.seed)
    print(f"rows train/val/test = {len(tr)}/{len(va)}/{len(te)}  farms disjoint  synthetic={synthetic}")
    assert not (set(tr.farm_id) & set(te.farm_id)) and not (set(tr.farm_id) & set(va.farm_id)), "farm leakage!"

    report: dict = {"synthetic_data": synthetic, "split": a.split, "n": [len(tr), len(va), len(te)], "models": {}}
    bundle: dict = {}
    for fused in (False, True):
        tag = "fused" if fused else "structured"
        results = {}
        for name in ym.available_models():
            t0 = time.time()
            seed_scores = []
            first_pipe = None
            for s in range(a.seeds if name != "linear" else 1):
                pipe = ym.fit(tr, name, fused, seed=a.seed + s)
                first_pipe = first_pipe or pipe
                pv = ym.predict_t_ha(pipe, va, fused)
                pt = ym.predict_t_ha(pipe, te, fused)
                seed_scores.append({
                    "val": ym.metrics(va.yield_t_ha, pv, va.crop),
                    "test": ym.metrics(te.yield_t_ha, pt, te.crop),
                })
            agg = {}
            for split in ("val", "test"):
                for k in seed_scores[0][split]:
                    vals = [s[split][k] for s in seed_scores]
                    agg[f"{split}_{k}_mean"] = float(np.mean(vals))
                    agg[f"{split}_{k}_std"] = float(np.std(vals))
            results[name] = {"pipe": first_pipe, "agg": agg}
            print(f"[{tag}] {name:6s} val RMSE(idx)={agg['val_rmse_index_mean']:.4f}  "
                  f"test R2(idx)={agg['test_r2_index_mean']:.3f}  ({time.time()-t0:.0f}s)")
        best = min(results, key=lambda n: results[n]["agg"]["val_rmse_index_mean"])  # validation only
        pipe = results[best]["pipe"]
        # empirical 90% absolute-error band (index units) from the VALIDATION split
        ref_v = ym.crop_ref(va.crop)
        err = np.abs(ym.predict_t_ha(pipe, va, fused) - va.yield_t_ha.values) / ref_v
        bundle[tag] = {"pipeline": pipe, "name": best, "abs_err_q90_index": float(np.quantile(err, 0.9))}
        report["models"][tag] = {n: r["agg"] for n, r in results.items()}
        report["models"][tag]["_selected"] = best
        print(f"[{tag}] selected on validation: {best}")

    bundle["background"] = tr.sample(min(100, len(tr)), random_state=a.seed).reset_index(drop=True)
    bundle["meta"] = {"synthetic": synthetic, "n_train": len(tr), "split": a.split,
                      "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, a.out)
    print(f"saved -> {a.out}")

    # merge into reports/metrics.json (evaluation scripts add the other sections)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cur = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}
    cur["yield_training"] = report
    METRICS_JSON.write_text(json.dumps(cur, indent=2))
    print(f"metrics -> {METRICS_JSON}")


if __name__ == "__main__":
    main()
