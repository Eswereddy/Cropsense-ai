import numpy as np
import pandas as pd
import torch

from app.features import farm_to_frame
from app.knowledge import CROP_PARAMS, t_ha_to_quintal_per_acre
from app.services import advice
from app.services import yield_model as ym
from app.services.vision import fit_temperature
from ml.data_synth import generate
from ml.metrics import ece, mcnemar_exact, reliability


def test_split_is_farm_disjoint_both_modes():
    df = generate(n_farms=100, y0=2014, y1=2023, seed=3)
    for mode in ("group", "temporal"):
        tr, va, te = ym.split_yield(df, mode, seed=0)
        assert len(tr) and len(va) and len(te)
        assert not set(tr.farm_id) & set(te.farm_id)
        assert not set(tr.farm_id) & set(va.farm_id)
        assert not set(va.farm_id) & set(te.farm_id)


def test_temporal_split_orders_years():
    df = generate(n_farms=100, y0=2014, y1=2023, seed=3)
    tr, va, te = ym.split_yield(df, "temporal", seed=0)
    assert tr.year.max() < va.year.min() <= te.year.min() or tr.year.max() < te.year.min()


def test_synthetic_disease_lowers_yield():
    from ml.data_synth import true_yield
    kw = dict(crop="tomato", ph=6.5, n=320, p=28, k=320, rain=650, temp=25, hum=65, irrigation="canal", area_ha=2, farm_eff=1.0)
    assert true_yield(disease_sev=0.8, **kw) < true_yield(disease_sev=0.0, **kw)


def test_unit_conversion():
    assert abs(t_ha_to_quintal_per_acre(10) - 40.4686) < 1e-3


def test_farm_frame_has_all_columns_and_nan_disease():
    farm = dict(crop="rice", soil_ph=6.5, nitrogen=250, phosphorus=20, potassium=240, rainfall_mm=1000, temperature_c=27,
                humidity_pct=70, irrigation="canal", area_acres=3, sowing_month=7, prev_yield_1=None, prev_yield_2=None)
    df = farm_to_frame(farm)
    assert {"month_sin", "month_cos", "area_ha", "disease_prob"} <= set(df.columns)
    assert np.isnan(df.loc[0, "disease_prob"])


def test_advice_covers_every_default_class_in_both_languages():
    for k in advice.DEFAULT_CLASSES:
        d = advice.describe(k)
        assert d["name"] and d["name_te"] and d["advice"] and d["advice_te"]
        assert d["healthy"] == k.lower().endswith("healthy")
    assert advice.describe("Tomato___Late_blight")["yield_crop"] == "tomato"
    assert advice.describe("Apple___Black_rot")["yield_crop"] is None


def test_temperature_scaling_fixes_overconfidence():
    g = torch.Generator().manual_seed(0)
    n, k = 2000, 5
    y = torch.randint(0, k, (n,), generator=g)
    logits = torch.randn(n, k, generator=g)
    flip = torch.rand(n, generator=g) < 0.6            # only 60% of samples actually point at the label
    logits[torch.arange(n)[flip], y[flip]] += 4.0
    logits *= 3.0                                      # artificially over-confident
    tau = fit_temperature(logits, y)
    assert tau > 1.5
    before = ece(torch.softmax(logits, -1).numpy(), y.numpy())
    after = ece(torch.softmax(logits / tau, -1).numpy(), y.numpy())
    assert after < before


def test_reliability_and_mcnemar():
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.6, 0.4]])
    labels = np.array([0, 0, 1, 1])
    r = reliability(probs, labels, bins=5)
    assert 0 <= r["ece"] <= 1
    out = mcnemar_exact(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 1], bool))
    assert out["a_wrong_b_right"] == 2 and out["a_right_b_wrong"] == 1


def test_crop_reference_table_complete():
    for c, p in CROP_PARAMS.items():
        assert p["potential"] > p["ref"] > 0 and p["te"]


def test_shap_aggregates_to_original_features():
    df = generate(n_farms=60, y0=2018, y1=2023, seed=5)
    tr, _, te = ym.split_yield(df, "group", seed=0)
    pipe = ym.fit(tr, "gb", True, seed=0)
    out = ym.explain_rows(pipe, te.head(2), tr.sample(30, random_state=0), fused=True)
    feats = {d["feature"] for d in out[0]}
    assert "crop" in feats and "irrigation" in feats and "disease_prob" in feats
    assert not any(f.startswith("crop_") for f in feats)
    assert "season" in feats  # month_sin + month_cos merged
