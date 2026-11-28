"""Agronomic knowledge shared by the synthetic-data generator, the API and the SHAP sanity check.

IMPORTANT: the numeric parameters below are coarse, illustrative values used to build a
*synthetic* yield dataset so the whole pipeline runs end to end. They are NOT calibrated
agronomy. For real results, train on real field records (see ml/train_yield.py --csv).
"""
from __future__ import annotations

# crop -> parameters. Yield unit: tonnes of harvested product per hectare.
# ph/rain/temp = (optimum, tolerance sd). n/p/k = soil-test optimum (kg/ha available).
CROP_PARAMS: dict[str, dict] = {
    "rice":      dict(te="వరి",          ref=3.2,  potential=6.5,  ph=(6.3, 0.9), rain=(1100, 350), temp=(27, 4), n=280, p=22, k=250, susc=0.55),
    "maize":     dict(te="మొక్కజొన్న",   ref=3.5,  potential=8.0,  ph=(6.4, 0.9), rain=(650, 220),  temp=(25, 4), n=300, p=24, k=240, susc=0.50),
    "cotton":    dict(te="పత్తి",         ref=2.0,  potential=3.5,  ph=(7.0, 1.0), rain=(750, 250),  temp=(28, 4), n=260, p=20, k=280, susc=0.50),
    "groundnut": dict(te="వేరుశనగ",      ref=1.6,  potential=3.2,  ph=(6.3, 0.8), rain=(600, 200),  temp=(27, 4), n=200, p=22, k=220, susc=0.45),
    "pepper":    dict(te="మిరప / క్యాప్సికమ్", ref=12.0, potential=24.0, ph=(6.5, 0.8), rain=(700, 250),  temp=(26, 4), n=300, p=26, k=300, susc=0.65),
    "tomato":    dict(te="టమాటా",         ref=25.0, potential=60.0, ph=(6.5, 0.8), rain=(650, 250),  temp=(25, 4), n=320, p=28, k=320, susc=0.80),
    "potato":    dict(te="బంగాళదుంప",    ref=22.0, potential=40.0, ph=(5.9, 0.7), rain=(600, 200),  temp=(19, 4), n=300, p=26, k=320, susc=0.80),
    "soybean":   dict(te="సోయాబీన్",      ref=1.2,  potential=3.0,  ph=(6.4, 0.8), rain=(700, 220),  temp=(25, 4), n=180, p=20, k=220, susc=0.45),
    "grape":     dict(te="ద్రాక్ష",        ref=20.0, potential=35.0, ph=(6.5, 0.9), rain=(650, 250),  temp=(24, 4), n=260, p=24, k=300, susc=0.70),
    "sugarcane": dict(te="చెరకు",         ref=80.0, potential=130.0, ph=(7.0, 1.0), rain=(1300, 400), temp=(28, 4), n=300, p=24, k=280, susc=0.35),
}
CROPS = list(CROP_PARAMS.keys())

IRRIGATION_TYPES = ["rainfed", "canal", "borewell", "drip"]
# Extra effective water (mm) per season delivered by each irrigation type (illustrative).
IRRIGATION_MM = {"rainfed": 0.0, "canal": 180.0, "borewell": 250.0, "drip": 220.0}

# Plant-disease class prefix (PlantVillage folder naming) -> yield crop key.
DISEASE_CROP_MAP = {
    "Corn_(maize)": "maize",
    "Tomato": "tomato",
    "Potato": "potato",
    "Pepper,_bell": "pepper",
    "Grape": "grape",
    "Soybean": "soybean",
    "Rice": "rice",
    "Cotton": "cotton",
}

# Unit helpers. 1 t/ha = 10 quintal/ha; 1 ha = 2.471 acres.
HA_PER_ACRE = 0.404686


def t_ha_to_quintal_per_acre(t_ha: float) -> float:
    return t_ha * 10.0 * HA_PER_ACRE


# Expected direction of effect used by the SHAP "agronomic consistency" check
# (paper Sec. VI-C). +1 = more of it should not reduce yield on average, -1 = the opposite.
EXPECTED_DIRECTION = {
    "disease_prob": -1,
    "nitrogen": +1,
    "phosphorus": +1,
}

FEATURE_LABELS = {
    "en": {
        "crop": "Crop", "irrigation": "Irrigation", "soil_ph": "Soil pH",
        "nitrogen": "Soil nitrogen", "phosphorus": "Soil phosphorus", "potassium": "Soil potassium",
        "rainfall_mm": "Rainfall", "temperature_c": "Temperature", "humidity_pct": "Humidity",
        "area_ha": "Farm area", "month_sin": "Sowing season", "month_cos": "Sowing season",
        "prev_yield_1": "Last season yield", "prev_yield_2": "Yield 2 seasons ago",
        "disease_prob": "Disease evidence (leaf)", "disease_conf": "Disease model confidence",
    },
    "te": {
        "crop": "పంట", "irrigation": "నీటిపారుదల", "soil_ph": "నేల pH",
        "nitrogen": "నేల నత్రజని", "phosphorus": "నేల భాస్వరం", "potassium": "నేల పొటాషియం",
        "rainfall_mm": "వర్షపాతం", "temperature_c": "ఉష్ణోగ్రత", "humidity_pct": "తేమ",
        "area_ha": "పొలం విస్తీర్ణం", "month_sin": "విత్తే కాలం", "month_cos": "విత్తే కాలం",
        "prev_yield_1": "గత సీజన్ దిగుబడి", "prev_yield_2": "2 సీజన్ల క్రితం దిగుబడి",
        "disease_prob": "వ్యాధి సూచన (ఆకు)", "disease_conf": "వ్యాధి మోడల్ నమ్మకం",
    },
}


# Government Minimum Support Prices, Kharif marketing season 2026-27, Rs per quintal (Cabinet decision, May 2026).
# Paddy/cotton/groundnut/soybean as reported by news coverage of the decision; maize = 2025-26 MSP (2,400) + the reported Rs 10
# increase (derived, not read from the notification). A floor price, NOT the market price: mandi prices differ by day and place.
# Crops without an MSP (tomato, potato, pepper, grape) and sugarcane (FRP, set per sugar season) have no default: the farmer enters one.
MSP_2026_27 = {
    "rice": 2441,       # paddy (common)
    "cotton": 8267,     # medium staple
    "groundnut": 7517,  # in shell
    "soybean": 5708,    # yellow
    "maize": 2410,      # derived: see note above
}
MSP_NOTE = "Kharif 2026-27 MSP (floor price, not today's mandi price). Enter your local mandi price for a better estimate."


# Andhra Pradesh districts (26, 2022 reorganisation) with APPROXIMATE centroids (lat, lon) for the outbreak bubble map.
DISTRICTS = {
    "Srikakulam": (18.30, 83.90), "Parvathipuram Manyam": (18.78, 83.43), "Vizianagaram": (18.11, 83.40),
    "Visakhapatnam": (17.69, 83.22), "Alluri Sitharama Raju": (18.00, 82.50), "Anakapalli": (17.69, 82.99),
    "Kakinada": (16.99, 82.25), "East Godavari": (17.00, 81.80), "Konaseema": (16.58, 82.00), "Eluru": (16.71, 81.10),
    "West Godavari": (16.54, 81.52), "NTR": (16.51, 80.65), "Krishna": (16.17, 81.13), "Guntur": (16.31, 80.44),
    "Palnadu": (16.24, 80.05), "Bapatla": (15.90, 80.47), "Prakasam": (15.50, 80.05), "SPSR Nellore": (14.44, 79.99),
    "Kurnool": (15.83, 78.04), "Nandyal": (15.48, 78.49), "Anantapur": (14.68, 77.60), "Sri Sathya Sai": (14.17, 77.81),
    "YSR Kadapa": (14.47, 78.82), "Annamayya": (14.05, 78.75), "Chittoor": (13.22, 79.10), "Tirupati": (13.63, 79.42),
}
