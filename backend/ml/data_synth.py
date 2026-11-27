"""Synthetic yield-dataset generator.

Purpose: let the full pipeline (training, ablation, SHAP, API) run before real field data exists.
The data is clearly synthetic; it encodes plausible agronomic relationships (optimum pH, rainfall
+ irrigation, nutrient saturation, disease penalty, persistent farm effect). Any numbers produced
on it must NOT be reported as real-world performance.

    python -m ml.data_synth --farms 1500 --years 2012 2023 --out data/yield_synth.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from app.knowledge import CROP_PARAMS, CROPS, HA_PER_ACRE, IRRIGATION_MM, IRRIGATION_TYPES


def _gauss(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2)


def _sat(x, opt):
    return 1.0 - np.exp(-3.0 * np.clip(x, 0, None) / opt)


def true_yield(crop, ph, n, p, k, rain, temp, hum, irrigation, area_ha, farm_eff, disease_sev):
    """Deterministic part of the data-generating process (t/ha)."""
    cp = CROP_PARAMS[crop]
    eff_rain = rain + IRRIGATION_MM[irrigation]
    env = (_gauss(ph, *cp["ph"]) ** 0.5) * (_gauss(eff_rain, *cp["rain"]) ** 0.6) \
        * (_gauss(temp, *cp["temp"]) ** 0.8) * (_gauss(hum, 65, 28) ** 0.2)
    nut = (_sat(n, cp["n"]) ** 0.4) * (_sat(p, cp["p"]) ** 0.2) * (_sat(k, cp["k"]) ** 0.2)
    nut = nut / (_sat(cp["n"], cp["n"]) ** 0.4 * _sat(cp["p"], cp["p"]) ** 0.2 * _sat(cp["k"], cp["k"]) ** 0.2)
    size = 1.0 + 0.04 * np.exp(-area_ha / 3.0)          # tiny intensive-management bonus
    disease = 1.0 - 0.65 * cp["susc"] * disease_sev
    base = cp["ref"] + 0.55 * (cp["potential"] - cp["ref"]) * (env * nut)  # smooth between ref and potential
    return np.clip(base * (0.55 + 0.45 * env * nut) / 0.85 * size * disease * farm_eff, 0.02, None)


def generate(n_farms=1500, y0=2012, y1=2023, seed=0, missing_disease=0.15) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for fid in range(n_farms):
        crop = rng.choice(CROPS, p=np.array([.14, .14, .10, .10, .08, .12, .08, .08, .06, .10]))
        cp = CROP_PARAMS[crop]
        irrigation = rng.choice(IRRIGATION_TYPES, p=[.35, .25, .30, .10])
        area_ha = float(np.clip(rng.lognormal(0.2, 0.7), 0.2, 40))
        farm_eff = float(np.clip(rng.normal(1.0, 0.09), 0.7, 1.3))
        soil_ph0 = rng.normal(cp["ph"][0], 0.6)
        n0, p0, k0 = (rng.normal(cp["n"] * 0.8, cp["n"] * 0.25),
                      rng.normal(cp["p"] * 0.8, cp["p"] * 0.3),
                      rng.normal(cp["k"] * 0.85, cp["k"] * 0.25))
        hist = []
        for year in range(y0, y1 + 1):
            ph = float(np.clip(soil_ph0 + rng.normal(0, 0.12), 4.0, 9.5))
            n, p, k = (float(np.clip(n0 + rng.normal(0, 25), 20, 700)),
                       float(np.clip(p0 + rng.normal(0, 3), 2, 120)),
                       float(np.clip(k0 + rng.normal(0, 25), 30, 900)))
            rain = float(np.clip(rng.normal(cp["rain"][0], cp["rain"][1] * 0.7), 150, 2600))
            temp = float(np.clip(rng.normal(cp["temp"][0], 2.2), 10, 40))
            hum = float(np.clip(rng.normal(66, 11) + (rain - cp["rain"][0]) / 80.0, 25, 98))
            month = int(rng.choice([6, 7, 8, 10, 11, 12, 1], p=[.2, .25, .1, .15, .1, .1, .1]))
            # disease pressure rises with humidity / rain and crop susceptibility
            pressure = 1 / (1 + np.exp(-((hum - 72) / 8.0 + (rain - cp["rain"][0]) / 600.0 - 0.6 + 1.6 * (cp["susc"] - 0.5))))
            sev = float(np.clip(rng.beta(1.2 + 4 * pressure, 5.0 - 3 * pressure), 0, 1))
            det = true_yield(crop, ph, n, p, k, rain, temp, hum, irrigation, area_ha, farm_eff, sev)
            y = float(max(0.02, det * rng.lognormal(0, 0.06)))
            # what the vision branch would report: noisy evidence of the severity
            d_prob = float(np.clip(sev + rng.normal(0, 0.10), 0, 1))
            d_conf = float(np.clip(0.55 + 0.4 * abs(d_prob - 0.5) * 2 + rng.normal(0, 0.05), 0.2, 1.0))
            if rng.random() < missing_disease:
                d_prob = d_conf = np.nan
            rows.append(dict(
                farm_id=fid, year=year, crop=crop, soil_ph=ph, nitrogen=n, phosphorus=p, potassium=k,
                rainfall_mm=rain, temperature_c=temp, humidity_pct=hum, irrigation=irrigation,
                area_ha=area_ha, area_acres=area_ha / HA_PER_ACRE, sowing_month=month,
                prev_yield_1=hist[-1] if len(hist) >= 1 else np.nan,
                prev_yield_2=hist[-2] if len(hist) >= 2 else np.nan,
                disease_prob=d_prob, disease_conf=d_conf, yield_t_ha=y,
            ))
            hist.append(y)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farms", type=int, default=1500)
    ap.add_argument("--years", type=int, nargs=2, default=[2012, 2023])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/yield_synth.csv")
    a = ap.parse_args()
    df = generate(a.farms, a.years[0], a.years[1], a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows ({df.farm_id.nunique()} farms) -> {out}  [SYNTHETIC DATA]")


if __name__ == "__main__":
    main()
