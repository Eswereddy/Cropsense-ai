"""Disease metadata + conservative decision-support advice in English and Telugu.

Advice is deliberately general (integrated pest management). It never gives chemical doses;
it points to the local KVK / agriculture officer, as the paper requires (decision support,
not a replacement for experts).
"""
from __future__ import annotations

import re

from ..knowledge import CROP_PARAMS, DISEASE_CROP_MAP

# PlantVillage default class list (38). Used until a checkpoint provides its own labels.
DEFAULT_CLASSES = sorted([
    "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
    "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy",
    "Grape___Black_rot", "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
    "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Raspberry___healthy", "Soybean___healthy", "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch", "Strawberry___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight", "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot", "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy",
])

CROP_TE = {
    "Apple": "ఆపిల్", "Blueberry": "బ్లూబెర్రీ", "Cherry": "చెర్రీ", "Corn": "మొక్కజొన్న",
    "Grape": "ద్రాక్ష", "Orange": "నారింజ / బత్తాయి", "Peach": "పీచ్", "Pepper": "మిరప / క్యాప్సికమ్",
    "Potato": "బంగాళదుంప", "Raspberry": "రాస్ప్‌బెర్రీ", "Soybean": "సోయాబీన్", "Squash": "గుమ్మడి జాతి",
    "Strawberry": "స్ట్రాబెర్రీ", "Tomato": "టమాటా", "Rice": "వరి", "Cotton": "పత్తి",
}

# Crops trained on very few photos (no field validation): shown with a warning and WITHOUT treatment advice.
EXPERIMENTAL_CROPS = {"Rice", "Cotton"}

# keyword (lower-case) -> (English display, Telugu display). First match wins.
DISEASE_NAMES = [
    ("healthy", ("Healthy", "ఆరోగ్యంగా ఉంది")),
    ("bacterial_leaf_blight", ("Bacterial leaf blight", "బ్యాక్టీరియా ఆకు మాడు తెగులు (BLB)")),
    ("bacterial_blight", ("Bacterial blight", "బ్యాక్టీరియా ఆకు మాడు తెగులు")),
    ("blast", ("Blast", "అగ్గి తెగులు (బ్లాస్ట్)")),
    ("brown_spot", ("Brown spot", "గోధుమ రంగు మచ్చ తెగులు")),
    ("aphids", ("Aphids", "పేనుబంక (ఆఫిడ్స్)")),
    ("army_worm", ("Armyworm", "కత్తెర / సైనిక పురుగు")),
    ("early_blight", ("Early blight", "ముందస్తు మాడు తెగులు (ఎర్లీ బ్లైట్)")),
    ("late_blight", ("Late blight", "ఆలస్య మాడు తెగులు (లేట్ బ్లైట్)")),
    ("bacterial_spot", ("Bacterial spot", "బ్యాక్టీరియా ఆకు మచ్చ తెగులు")),
    ("leaf_mold", ("Leaf mold", "ఆకు బూజు తెగులు (లీఫ్ మోల్డ్)")),
    ("septoria", ("Septoria leaf spot", "సెప్టోరియా ఆకు మచ్చ తెగులు")),
    ("spider_mites", ("Spider mites", "ఎర్రనల్లి (నల్లి)")),
    ("target_spot", ("Target spot", "టార్గెట్ స్పాట్ (లక్ష్య మచ్చ) తెగులు")),
    ("yellow_leaf_curl", ("Yellow leaf curl virus", "ఆకు ముడత వైరస్ (YLCV)")),
    ("mosaic", ("Mosaic virus", "మొజాయిక్ వైరస్")),
    ("powdery_mildew", ("Powdery mildew", "బూడిద తెగులు")),
    ("common_rust", ("Common rust", "తుప్పు తెగులు")),
    ("northern_leaf_blight", ("Northern leaf blight", "ఉత్తర ఆకు మాడు తెగులు")),
    ("gray_leaf_spot", ("Gray leaf spot", "బూడిద రంగు ఆకు మచ్చ తెగులు")),
    ("cercospora", ("Gray leaf spot", "బూడిద రంగు ఆకు మచ్చ తెగులు")),
    ("black_rot", ("Black rot", "నల్ల కుళ్లు తెగులు")),
    ("esca", ("Esca (black measles)", "ఎస్కా (బ్లాక్ మీజిల్స్) తెగులు")),
    ("isariopsis", ("Leaf blight", "ఆకు మాడు తెగులు")),
    ("haunglongbing", ("Citrus greening (HLB)", "సిట్రస్ గ్రీనింగ్ (HLB)")),
    ("apple_scab", ("Apple scab", "ఆపిల్ స్కాబ్ తెగులు")),
    ("cedar_apple_rust", ("Cedar apple rust", "సెడార్ ఆపిల్ తుప్పు తెగులు")),
    ("leaf_scorch", ("Leaf scorch", "ఆకు మాడు (లీఫ్ స్కార్చ్)")),
]

ADVICE = {
    "healthy": (
        "No disease detected in this image. Keep scouting weekly, especially after rain or high humidity.",
        "ఈ చిత్రంలో వ్యాధి కనిపించలేదు. ముఖ్యంగా వర్షం లేదా అధిక తేమ తర్వాత వారానికోసారి పరిశీలించండి.",
    ),
    "fungal": (
        "Remove and destroy badly infected leaves. Avoid overhead irrigation, keep spacing open for airflow and rotate crops. "
        "If spread continues, use a fungicide recommended for this crop by your local KVK or agriculture officer and follow the label.",
        "ఎక్కువగా సోకిన ఆకులను తొలగించి నాశనం చేయండి. పై నుంచి నీరు పోయడం మానండి, గాలి ప్రసరణకు మొక్కల మధ్య స్థలం ఉంచండి, పంట మార్పిడి పాటించండి. "
        "వ్యాప్తి కొనసాగితే మీ స్థానిక KVK లేదా వ్యవసాయ అధికారి సిఫార్సు చేసిన శిలీంధ్రనాశకాన్ని లేబుల్ ప్రకారం వాడండి.",
    ),
    "bacterial": (
        "Use disease-free seed or seedlings, remove infected plants, avoid working in the field when leaves are wet and clean tools. "
        "Copper-based sprays are commonly suggested; confirm the product with your KVK or agriculture officer.",
        "వ్యాధిరహిత విత్తనాలు/నారు వాడండి, సోకిన మొక్కలను తొలగించండి, ఆకులు తడిగా ఉన్నప్పుడు పొలంలో పని చేయకండి, పనిముట్లను శుభ్రం చేయండి. "
        "రాగి ఆధారిత పిచికారీలు సాధారణంగా సూచిస్తారు; ఉత్పత్తిని KVK / వ్యవసాయ అధికారితో నిర్ధారించుకోండి.",
    ),
    "viral": (
        "Viruses cannot be cured. Remove and destroy infected plants, control insect vectors (whitefly, aphids, thrips), "
        "use resistant varieties and keep weeds down. Confirm with your agriculture officer.",
        "వైరస్‌లకు చికిత్స లేదు. సోకిన మొక్కలను తొలగించి నాశనం చేయండి, తెల్లదోమ, పేనుబంక, తామర పురుగుల వంటి వాహకాలను నియంత్రించండి, "
        "నిరోధక రకాలు వాడండి, కలుపు తీయండి. వ్యవసాయ అధికారిని సంప్రదించండి.",
    ),
    "pest": (
        "Check the underside of leaves for mites, wash them off with a water spray, protect natural predators and avoid excess nitrogen. "
        "Use a miticide recommended locally only if the infestation keeps growing.",
        "ఆకుల అడుగుభాగంలో నల్లులను పరిశీలించండి, నీటి పిచికారీతో కడగండి, సహజ శత్రు కీటకాలను కాపాడండి, అధిక నత్రజని వాడకండి. "
        "ఉధృతి పెరుగుతూ ఉంటేనే స్థానికంగా సిఫార్సు చేసిన నల్లి మందు వాడండి.",
    ),
}
HLB_EXTRA = (
    " Citrus greening has no cure; report suspected trees to the horticulture department.",
    " సిట్రస్ గ్రీనింగ్‌కు చికిత్స లేదు; అనుమానిత చెట్లను ఉద్యాన శాఖకు తెలియజేయండి.",
)


def split_key(key: str) -> tuple[str, str]:
    crop, _, disease = key.partition("___")
    return crop, disease


def is_healthy(key: str) -> bool:
    return key.lower().endswith("healthy")


def crop_of(key: str) -> str | None:
    """Yield-crop key (e.g. 'tomato') for a disease class, or None if the crop has no yield model."""
    return DISEASE_CROP_MAP.get(split_key(key)[0])


def _kind(key: str) -> str:
    k = key.lower()
    if is_healthy(key):
        return "healthy"
    if "virus" in k or "mosaic" in k or "curl" in k:
        return "viral"
    if "bacterial" in k or "haunglongbing" in k:
        return "bacterial"
    if "mite" in k or "aphid" in k or "army_worm" in k:
        return "pest"
    return "fungal"


def _display(key: str) -> tuple[str, str]:
    crop, disease = split_key(key)
    norm = re.sub(r"[^a-z]+", "_", disease.lower()).strip("_")
    for kw, names in DISEASE_NAMES:
        if kw in norm:
            return names
    pretty = re.sub(r"[_ ]+", " ", disease).strip()
    return pretty, pretty


def describe(key: str) -> dict:
    crop_raw, _ = split_key(key)
    crop_name = crop_raw.split("(")[0].split(",")[0].strip("_ ").title()
    en, te = _display(key)
    kind = _kind(key)
    adv_en, adv_te = ADVICE[kind]
    if "haunglongbing" in key.lower():
        adv_en += HLB_EXTRA[0]
        adv_te += HLB_EXTRA[1]
    yield_crop = crop_of(key)
    return {
        "key": key,
        "crop_label": crop_name,
        "crop_label_te": CROP_TE.get(crop_name, crop_name),
        "yield_crop": yield_crop,
        "name": en,
        "name_te": te,
        "kind": kind,
        "healthy": kind == "healthy",
        "experimental": crop_name in EXPERIMENTAL_CROPS,
        "advice": adv_en,
        "advice_te": adv_te,
    }
