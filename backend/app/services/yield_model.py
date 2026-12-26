"""Structured / yield branch (paper Sec. III-C): Linear, RF, Gradient Boosting, XGBoost, NN.

Two model families are trained from the same table:
  * "structured": no disease evidence  (yield baseline + fallback when the leaf image is missing)
  * "fused":      structured + calibrated disease evidence from the vision branch (decision-level fusion)

Target is the *yield index* y / crop_reference so crops with very different scales share one model;
predictions are multiplied back to t/ha.
"""
from __future__ import annotations

from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..features import CATEGORICAL, FUSED_COLS, STRUCTURED_COLS, add_derived, display_value
from ..knowledge import CROP_PARAMS, FEATURE_LABELS

try:  # optional
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None

MODEL_NAMES = ["linear", "rf", "gb", "xgb", "nn"]


def crop_ref(crops) -> np.ndarray:
    return np.array([CROP_PARAMS[c]["ref"] for c in crops], dtype=float)


def make_pipeline(model_name: str, cols: list[str], seed: int = 0) -> Pipeline:
    num = [c for c in cols if c not in CATEGORICAL]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
                          ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in cols if c in CATEGORICAL]),
    ])
    if model_name == "linear":
        est = LinearRegression()
    elif model_name == "rf":
        est = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=seed)
    elif model_name == "gb":
        est = GradientBoostingRegressor(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=seed)
    elif model_name == "xgb":
        if XGBRegressor is None:
            raise RuntimeError("xgboost not installed")
        est = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5, subsample=0.8,
                           colsample_bytree=0.8, random_state=seed, n_jobs=-1)
    elif model_name == "nn":
        est = MLPRegressor(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=400, random_state=seed)
    else:
        raise ValueError(model_name)
    return Pipeline([("pre", pre), ("model", est)])


def available_models() -> list[str]:
    return [m for m in MODEL_NAMES if m != "xgb" or XGBRegressor is not None]


def split_yield(df: pd.DataFrame, mode: str = "group", seed: int = 0, ratios=(0.70, 0.15, 0.15)):
    """Paper Sec. VI-A: no farm may appear in both train and test.

    mode="group":    random farm-disjoint 70/15/15 split.
    mode="temporal": farm-disjoint test set, and (for the remaining farms) train on earlier years,
                     validate on a later year window. Test farms are also restricted to the latest years.
    """
    farms = df["farm_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(farms)
    n = len(farms)
    n_tr, n_va = int(n * ratios[0]), int(n * ratios[1])
    f_tr, f_va, f_te = set(farms[:n_tr]), set(farms[n_tr:n_tr + n_va]), set(farms[n_tr + n_va:])
    if mode == "group":
        tr = df[df.farm_id.isin(f_tr)]
        va = df[df.farm_id.isin(f_va)]
        te = df[df.farm_id.isin(f_te)]
    elif mode == "temporal":
        years = sorted(df["year"].unique())
        if len(years) < 3:
            raise ValueError("temporal split requires at least 3 distinct years")
        y_va0 = years[max(1, int(len(years) * 0.65))]
        y_te0 = years[max(2, int(len(years) * 0.8))]
        tr = df[df.farm_id.isin(f_tr) & (df.year < y_va0)]
        va = df[df.farm_id.isin(f_va) & (df.year >= y_va0)]
        te = df[df.farm_id.isin(f_te) & (df.year >= y_te0)]
    else:
        raise ValueError(mode)
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def _xy(df: pd.DataFrame, cols: list[str]):
    df = add_derived(df)
    return df[cols], (df["yield_t_ha"].values / crop_ref(df["crop"])) if "yield_t_ha" in df else None


def fit(df_train: pd.DataFrame, model_name: str, fused: bool, seed: int = 0) -> Pipeline:
    cols = FUSED_COLS if fused else STRUCTURED_COLS
    X, y = _xy(df_train, cols)
    pipe = make_pipeline(model_name, cols, seed)
    pipe.fit(X, y)
    return pipe


def predict_t_ha(pipe: Pipeline, df: pd.DataFrame, fused: bool) -> np.ndarray:
    cols = FUSED_COLS if fused else STRUCTURED_COLS
    df = add_derived(df)
    return pipe.predict(df[cols]) * crop_ref(df["crop"])


def metrics(y_true, y_pred, crops=None) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    out = {
        "mae_t_ha": float(np.mean(np.abs(err))),
        "rmse_t_ha": float(np.sqrt(np.mean(err ** 2))),
        "r2_t_ha": float(1 - np.sum(err ** 2) / max(np.sum((y_true - y_true.mean()) ** 2), 1e-12)),
    }
    if crops is not None:  # scale-free view: errors relative to each crop's reference yield
        ref = crop_ref(crops)
        ti, pi = y_true / ref, y_pred / ref
        e = pi - ti
        out["mae_index"] = float(np.mean(np.abs(e)))
        out["rmse_index"] = float(np.sqrt(np.mean(e ** 2)))
        out["r2_index"] = float(1 - np.sum(e ** 2) / max(np.sum((ti - ti.mean()) ** 2), 1e-12))
    return out


# ---------------------------------------------------------------- SHAP (paper Sec. III-C / VI-C)

def _feature_groups(pre: ColumnTransformer, cols: list[str]) -> list[str]:
    """Map every transformed column back to its original feature name."""
    names = pre.get_feature_names_out()
    out = []
    for nm in names:
        raw = nm.split("__", 1)[1]
        owner = raw
        for c in CATEGORICAL:
            if raw.startswith(c + "_"):
                owner = c
        out.append(owner)
    return out


def _explainer(pipe: Pipeline, background: np.ndarray):
    import shap
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):  # trees
        return shap.TreeExplainer(model)
    if isinstance(model, LinearRegression):
        return shap.LinearExplainer(model, background)
    bg = shap.kmeans(background, 15) if len(background) > 15 else background
    return shap.KernelExplainer(model.predict, bg)


def explain_rows(pipe: Pipeline, df_rows: pd.DataFrame, background_df: pd.DataFrame, fused: bool,
                 lang: str = "en", nsamples: int = 150):
    """SHAP attributions aggregated per original feature, in t/ha. Returns list of lists of dicts."""
    cols = FUSED_COLS if fused else STRUCTURED_COLS
    df_rows = add_derived(df_rows)
    pre = pipe.named_steps["pre"]
    Xr = pre.transform(df_rows[cols])
    Xr = Xr.toarray() if hasattr(Xr, "toarray") else Xr
    model = pipe.named_steps["model"]
    if XGBRegressor is not None and isinstance(model, XGBRegressor):
        # Exact TreeSHAP built into XGBoost: no `shap`/numba import, so it fits small (512 MB) servers.
        import xgboost as xgb
        contribs = model.get_booster().predict(xgb.DMatrix(Xr), pred_contribs=True)
        sv = np.asarray(contribs)[:, :-1]  # last column is the bias term
    else:
        Xb = pre.transform(add_derived(background_df)[cols])
        Xb = Xb.toarray() if hasattr(Xb, "toarray") else Xb
        ex = _explainer(pipe, Xb)
        try:
            sv = ex.shap_values(Xr, nsamples=nsamples) if ex.__class__.__name__ == "KernelExplainer" else ex.shap_values(Xr)
        except TypeError:
            sv = ex.shap_values(Xr)
    sv = np.asarray(sv).reshape(len(df_rows), -1)
    groups = _feature_groups(pre, cols)
    labels = FEATURE_LABELS.get(lang, FEATURE_LABELS["en"])
    results = []
    for i in range(len(df_rows)):
        ref = CROP_PARAMS[df_rows.iloc[i]["crop"]]["ref"]
        agg: dict[str, float] = {}
        for g, v in zip(groups, sv[i]):
            key = "season" if g in ("month_sin", "month_cos") else g
            agg[key] = agg.get(key, 0.0) + float(v) * ref
        row = df_rows.iloc[i]
        items = []
        for g, v in agg.items():
            disp = "month_sin" if g == "season" else g
            items.append({
                "feature": g,
                "label": labels.get("month_sin" if g == "season" else g, g),
                "value": display_value(disp, row),
                "shap_t_ha": v,
            })
        items.sort(key=lambda d: -abs(d["shap_t_ha"]))
        results.append(items)
    return results


# ---------------------------------------------------------------- service wrapper for the API

class YieldService:
    def __init__(self, path):
        self.path = path
        self.bundle: Optional[dict] = None
        self.load()

    def load(self):
        try:
            self.bundle = joblib.load(self.path)
        except Exception:
            self.bundle = None

    @property
    def loaded(self) -> bool:
        return self.bundle is not None

    @property
    def info(self) -> dict:
        if not self.bundle:
            return {"loaded": False}
        m = self.bundle["meta"]
        return {"loaded": True, "synthetic_training_data": m.get("synthetic", True),
                "structured_model": self.bundle["structured"]["name"],
                "fused_model": self.bundle["fused"]["name"], "trained_on_rows": m.get("n_train")}

    def predict(self, farm_df: pd.DataFrame, use_disease: bool) -> dict:
        key = "fused" if use_disease else "structured"
        entry = self.bundle[key]
        pred = float(predict_t_ha(entry["pipeline"], farm_df, fused=use_disease)[0])
        ref = CROP_PARAMS[farm_df.iloc[0]["crop"]]["ref"]
        q = float(entry.get("abs_err_q90_index", 0.25))
        return {"t_ha": max(pred, 0.0), "low": max(pred - q * ref, 0.0), "high": pred + q * ref,
                "model": entry["name"], "used_disease_evidence": use_disease}

    def explain(self, farm_df: pd.DataFrame, use_disease: bool, lang: str = "en") -> list[dict]:
        key = "fused" if use_disease else "structured"
        entry = self.bundle[key]
        return explain_rows(entry["pipeline"], farm_df, self.bundle["background"], fused=use_disease, lang=lang)[0]
