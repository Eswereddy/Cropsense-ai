"""Feature construction for the structured branch (paper Sec. III-B / Eq. 1).

X in R^{F x T}: the temporal dimension T is realised through season-level aggregates
(rainfall / temperature / humidity for the season, sowing month as a cycle) plus two
lagged yields from the same plot.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from .knowledge import HA_PER_ACRE

CATEGORICAL = ["crop", "irrigation"]
NUMERIC_BASE = [
    "soil_ph", "nitrogen", "phosphorus", "potassium",
    "rainfall_mm", "temperature_c", "humidity_pct",
    "area_ha", "month_sin", "month_cos", "prev_yield_1", "prev_yield_2",
]
DISEASE_FEATURES = ["disease_prob", "disease_conf"]

STRUCTURED_COLS = CATEGORICAL + NUMERIC_BASE                    # structured-only model
FUSED_COLS = CATEGORICAL + NUMERIC_BASE + DISEASE_FEATURES      # decision-level fusion model


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Adds cyclic month encoding. Safe to call twice."""
    df = df.copy()
    if "month_sin" not in df.columns:
        m = df["sowing_month"].astype(float)
        df["month_sin"] = np.sin(2 * np.pi * m / 12.0)
        df["month_cos"] = np.cos(2 * np.pi * m / 12.0)
    for c in DISEASE_FEATURES + ["prev_yield_1", "prev_yield_2"]:
        if c not in df.columns:
            df[c] = np.nan
    return df


def farm_to_frame(farm: dict, disease: Optional[dict] = None) -> pd.DataFrame:
    """One farm record (+ optional calibrated disease evidence) -> 1-row frame."""
    row = dict(farm)
    row["area_ha"] = float(farm["area_acres"]) * HA_PER_ACRE
    row["disease_prob"] = np.nan if not disease else float(disease["disease_prob"])
    row["disease_conf"] = np.nan if not disease else float(disease["disease_conf"])
    for k in ("prev_yield_1", "prev_yield_2"):
        row[k] = np.nan if row.get(k) is None else float(row[k])
    df = pd.DataFrame([row])
    return add_derived(df)


def display_value(feature: str, row: pd.Series) -> Optional[str]:
    """Human-readable raw value for a (possibly aggregated) feature."""
    try:
        if feature == "crop":
            return str(row["crop"])
        if feature == "irrigation":
            return str(row["irrigation"])
        if feature in ("month_sin", "month_cos"):
            return f"month {int(row['sowing_month'])}" if "sowing_month" in row else None
        v = row.get(feature)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "n/a"
        units = {"rainfall_mm": " mm", "temperature_c": " °C", "humidity_pct": " %",
                 "area_ha": " ha", "prev_yield_1": " t/ha", "prev_yield_2": " t/ha",
                 "nitrogen": " kg/ha", "phosphorus": " kg/ha", "potassium": " kg/ha"}
        if feature in ("disease_prob", "disease_conf"):
            return f"{float(v) * 100:.0f} %"
        return f"{float(v):.2f}".rstrip("0").rstrip(".") + units.get(feature, "")
    except Exception:
        return None
