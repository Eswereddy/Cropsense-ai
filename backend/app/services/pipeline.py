"""Decision-level fusion pipeline: the 10 inference steps of paper Sec. V-A and the record D (Eq. 5).

D = (c_hat, p_M, y_hat, G, S)

Fault tolerance (paper Sec. IV): the two branches stay independent until the fusion layer.
  * no / unreadable image  -> structured-only yield with a note
  * no farm record         -> disease label only
  * low confidence         -> diagnosis withheld, agronomist review recommended
"""
from __future__ import annotations

import io
import json
import threading
import time
import uuid
from collections import deque
from typing import Optional

import numpy as np
from PIL import Image, UnidentifiedImageError

from .. import config
from ..features import farm_to_frame
from ..knowledge import HA_PER_ACRE, t_ha_to_quintal_per_acre
from . import advice, quality, severity
from .guidance import Guidance
from .ood import LeafGate
from .overlay import overlay_png_b64
from .yield_model import YieldService

NOTES = {
    "no_image": ("No leaf image supplied: showing the structured-data yield estimate only.",
                 "ఆకు చిత్రం ఇవ్వలేదు: కేవలం నేల/వాతావరణ వివరాల ఆధారంగా దిగుబడి అంచనా చూపిస్తున్నాం."),
    "bad_image": ("The leaf image could not be read: showing the structured-data yield estimate only.",
                  "ఆకు చిత్రం చదవలేకపోయాం: కేవలం నేల/వాతావరణ వివరాల ఆధారంగా దిగుబడి అంచనా చూపిస్తున్నాం."),
    "no_farm": ("No farm record supplied: showing the disease result only, without a yield estimate.",
                "పొలం వివరాలు ఇవ్వలేదు: దిగుబడి అంచనా లేకుండా వ్యాధి ఫలితం మాత్రమే చూపిస్తున్నాం."),
    "vision_untrained": ("The vision model has not been trained yet, so no diagnosis can be given. Train it with ml/train_vision.py.",
                         "విజన్ మోడల్ ఇంకా శిక్షణ పొందలేదు, కాబట్టి వ్యాధి నిర్ధారణ ఇవ్వలేం."),
    "vision_smoke": ("This vision checkpoint comes from a synthetic smoke test: its output is meaningless.",
                     "ఈ విజన్ చెక్‌పాయింట్ కేవలం పరీక్ష కోసం తయారైంది: దీని ఫలితం అర్థవంతం కాదు."),
    "yield_untrained": ("The yield model has not been trained yet. Run ml/train_yield.py.",
                        "దిగుబడి మోడల్ ఇంకా శిక్షణ పొందలేదు."),
    "yield_synthetic": ("The yield model was trained on synthetic data, so the number is illustrative only.",
                        "దిగుబడి మోడల్ కృత్రిమ డేటాతో శిక్షణ పొందింది, కాబట్టి ఈ సంఖ్య ఉదాహరణ మాత్రమే."),
    "crop_mismatch": ("The crop in the photo differs from the crop in the farm record; disease evidence was not used for the yield.",
                      "ఫోటోలోని పంట, పొలం వివరాల్లోని పంట వేరుగా ఉన్నాయి; దిగుబడి అంచనాకు వ్యాధి సూచనను వాడలేదు."),
    "no_yield_model_for_crop": ("The photographed crop has no disease-to-yield model; showing the structured-data yield estimate without disease evidence.",
                                "ఫోటోలోని పంటకు వ్యాధి-దిగుబడి మోడల్ లేదు; వ్యాధి సూచన లేకుండా పొలం వివరాల ఆధారంగా దిగుబడి అంచనా చూపిస్తున్నాం."),
    "not_leaf": ("This does not look like a plant leaf, so no diagnosis was made. Photograph one affected leaf, close up, filling most of the frame.",
                 "ఇది మొక్క ఆకులా కనిపించడం లేదు, కాబట్టి నిర్ధారణ ఇవ్వలేదు. ప్రభావిత ఆకును దగ్గరగా, ఫ్రేమ్ నిండా వచ్చేలా ఫోటో తీయండి."),
    "poor_photo": ("The photo quality is too low for a reliable diagnosis (see the quality tips). Retake and try again.",
                   "ఫోటో నాణ్యత నిర్ధారణకు సరిపోలేదు (నాణ్యత సూచనలు చూడండి). మళ్లీ తీసి ప్రయత్నించండి."),
    "photo_warning": ("Photo quality is borderline; the result may be less reliable (see the quality tips).",
                      "ఫోటో నాణ్యత సరిహద్దులో ఉంది; ఫలితం తక్కువ నమ్మదగినదిగా ఉండవచ్చు."),
    "experimental_crop": ("Rice and cotton classes are EXPERIMENTAL: trained on very few photos, not validated on field data. Treat as a hint only and confirm with an expert.",
                          "వరి, పత్తి తరగతులు ప్రయోగాత్మకం: చాలా తక్కువ ఫోటోలతో శిక్షణ పొందాయి. కేవలం సూచనగా తీసుకుని నిపుణుడితో నిర్ధారించుకోండి."),
    "low_confidence": ("Model confidence is below the validated threshold: diagnosis withheld. Retake a sharper, well-lit photo of a single leaf or check the symptoms on site.",
                       "మోడల్ నమ్మకం నిర్ణీత పరిమితి కంటే తక్కువ: నిర్ధారణ ఆపేశాం. ఒక ఆకును స్పష్టంగా, వెలుతురులో మళ్లీ ఫోటో తీయండి లేదా పొలంలో లక్షణాలను పరిశీలించండి."),
}


def _note(code: str) -> dict:
    en, te = NOTES[code]
    return {"code": code, "en": en, "te": te}


def make_vision():
    """ONNX Runtime when exported weights exist (no torch import: fits 512 MB servers), otherwise PyTorch."""
    from .vision_onnx import ONNX_PATH, OnnxVisionService
    mode = config.VISION_BACKEND
    if mode == "onnx" or (mode == "auto" and ONNX_PATH.exists()):
        return OnnxVisionService()
    try:
        from .vision import VisionService
        return VisionService(config.VISION_CKPT, config.DEVICE)
    except ImportError:  # torch not installed and no ONNX export: report "untrained" instead of crashing
        return OnnxVisionService()


class CropSensePipeline:
    def __init__(self):
        self.vision = make_vision()
        self.yields = YieldService(config.YIELD_BUNDLE)
        self.gate = LeafGate()
        self.guidance = Guidance()
        self._lock = threading.Lock()
        self.history: deque = deque(maxlen=100)
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)

    def reload(self):
        self.vision.load()
        self.yields.load()
        self.gate.load()

    def status(self) -> dict:
        return {"vision": self.vision.info, "yield": self.yields.info, "model_version": config.MODEL_VERSION,
                "confidence_threshold": self.vision.threshold}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _decode(image_bytes: bytes) -> Optional[Image.Image]:
        try:
            img = Image.open(io.BytesIO(image_bytes))
            img.verify()
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            if min(img.size) < 32:
                return None
            return img
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            return None

    def _disease_evidence(self, probs: np.ndarray, top_idx: int) -> dict:
        """Calibrated 'is it diseased' evidence restricted to the crop of the top-1 class (feeds the regressor)."""
        names = self.vision.class_names
        crop_prefix = advice.split_key(names[top_idx])[0]
        idx = [i for i, n in enumerate(names) if advice.split_key(n)[0] == crop_prefix]
        mass = float(probs[idx].sum()) + 1e-12
        diseased = float(sum(probs[i] for i in idx if not advice.is_healthy(names[i]))) / mass
        return {"disease_prob": diseased, "disease_conf": float(probs[top_idx])}

    # ------------------------------------------------------------------ main entry
    def run(self, image_bytes: Optional[bytes], farm: Optional[dict], lang: str = "en", explain: bool = True) -> dict:
        t0 = time.time()
        notes: list[dict] = []
        rec: dict = {
            "id": uuid.uuid4().hex[:12], "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model_version": config.MODEL_VERSION, "lang": lang,
            "disease": None, "yield": None, "explanation": {"gradcam_png_b64": None, "shap": []},
        }

        # 1) validate inputs
        img = None
        if image_bytes:
            img = self._decode(image_bytes)
            if img is None:
                notes.append(_note("bad_image"))
        elif farm is not None:
            notes.append(_note("no_image"))
        if farm is None:
            notes.append(_note("no_farm"))

        qual = None
        if img is not None:
            qual = quality.check(np.asarray(img))
            rec["quality"] = {"ok": qual["ok"], "blocking": qual["blocking"], "issues": [
                {"code": c, "message": quality.message(c, lang)} for c in qual["issues"]], "metrics": qual["metrics"]}
            if qual["blocking"]:
                notes.append(_note("poor_photo"))
                img = None
            elif not qual["ok"]:
                notes.append(_note("photo_warning"))

        # 2-5) image branch: preprocess -> logits/class -> Grad-CAM -> temperature scaling
        evidence = None
        disease_crop = None
        if img is not None:
            if not self.vision.loaded:
                notes.append(_note("vision_untrained"))
            else:
                if self.vision.smoke:
                    notes.append(_note("vision_smoke"))
                with self._lock:
                    x = self.vision.preprocess(img)
                    logits = self.vision.logits(x)
                    probs = self.vision.calibrated_probs(logits)                 # p_M (Eq. 2)
                    top = int(np.argmax(probs))                                  # c_hat (Eq. 3)
                    leaf_p = self.gate.p_leaf(self.vision.last_pooled) if hasattr(self.vision, "last_pooled") else None
                    not_leaf = leaf_p is not None and leaf_p < self.gate.threshold
                    cam = self.vision.gradcam(x, top) if explain and not not_leaf else None
                rec["leaf_check"] = {"p_leaf": leaf_p, "is_leaf": None if leaf_p is None else not not_leaf}
                if not_leaf:
                    notes.append(_note("not_leaf"))
                if not not_leaf:
                    conf = float(probs[top])
                    lg = np.asarray(logits, dtype=np.float64)
                    raw_conf = float(np.max(np.exp(lg - lg.max()) / np.exp(lg - lg.max()).sum()))
                    info = advice.describe(self.vision.class_names[top])
                    experimental = info["experimental"]
                    if experimental:
                        notes.append(_note("experimental_crop"))
                    withheld = conf < self.vision.threshold
                    if withheld:
                        notes.append(_note("low_confidence"))
                    order = np.argsort(-probs)[:3]
                    topk = []
                    for i in order:
                        d = advice.describe(self.vision.class_names[int(i)])
                        topk.append({"key": d["key"], "name": f"{d['crop_label']} - {d['name']}",
                                     "name_te": f"{d['crop_label_te']} - {d['name_te']}", "probability": float(probs[int(i)])})
                    rec["disease"] = {
                        **{k: info[k] for k in ("key", "crop_label", "crop_label_te", "name", "name_te", "kind", "healthy")},
                        "confidence": conf, "raw_confidence": raw_conf, "top_k": topk,
                        "experimental": experimental, "withheld": withheld, "threshold": self.vision.threshold, "review_recommended": withheld,
                        "advice": None if (withheld or experimental) else info["advice"],
                        "advice_te": None if (withheld or experimental) else info["advice_te"],
                    }
                    if not withheld and not experimental:
                        rec["guidance"] = self.guidance.for_class(self.vision.class_names[top], lang)
                        if not info["healthy"]:
                            try:
                                rec["severity"] = severity.estimate(np.asarray(img), with_overlay=explain)
                            except Exception:     # never let the optional estimate break a diagnosis
                                rec["severity"] = None
                        evidence = self._disease_evidence(probs, top)
                        rec["disease"]["disease_prob"] = evidence["disease_prob"]
                        disease_crop = info["yield_crop"]
                    if cam is not None:
                        rec["explanation"]["gradcam_png_b64"] = overlay_png_b64(img, cam)

        # 6-8) structured branch: preprocess -> yield (+ disease evidence) -> SHAP
        if farm is not None:
            if not self.yields.loaded:
                notes.append(_note("yield_untrained"))
            else:
                use_disease = False
                if evidence is not None and not self.vision.smoke:
                    if disease_crop is None:
                        notes.append(_note("no_yield_model_for_crop"))
                    elif disease_crop != farm["crop"]:
                        notes.append(_note("crop_mismatch"))
                    else:
                        use_disease = True
                df = farm_to_frame(farm, evidence if use_disease else None)
                pred = self.yields.predict(df, use_disease)
                area_ha = float(farm["area_acres"]) * HA_PER_ACRE
                rec["yield"] = {
                    "t_ha": pred["t_ha"], "low_t_ha": pred["low"], "high_t_ha": pred["high"],
                    "quintal_per_acre": t_ha_to_quintal_per_acre(pred["t_ha"]),
                    "low_quintal_per_acre": t_ha_to_quintal_per_acre(pred["low"]),
                    "high_quintal_per_acre": t_ha_to_quintal_per_acre(pred["high"]),
                    "total_tonnes": pred["t_ha"] * area_ha, "area_acres": float(farm["area_acres"]),
                    "model": pred["model"], "used_disease_evidence": use_disease, "crop": farm["crop"],
                    "interval_note": "Empirical 90% band from validation errors; not a guarantee.",
                }
                if self.yields.info.get("synthetic_training_data", True):
                    notes.append(_note("yield_synthetic"))
                if explain:
                    rec["explanation"]["shap"] = self.yields.explain(df, use_disease, lang)[:10]

        # 9-10) combine + output
        if rec["disease"] and rec["yield"]:
            rec["mode"] = "fused" if rec["yield"]["used_disease_evidence"] else "parallel"
        elif rec["yield"]:
            rec["mode"] = "structured_only"
        elif rec["disease"]:
            rec["mode"] = "disease_only"
        else:
            rec["mode"] = "none"
        rec["notes"] = notes
        rec["status"] = self.status()
        rec["disclaimer"] = config.DISCLAIMER_TE if lang == "te" else config.DISCLAIMER_EN
        rec["disclaimer_en"], rec["disclaimer_te"] = config.DISCLAIMER_EN, config.DISCLAIMER_TE
        rec["latency_ms"] = int((time.time() - t0) * 1000)
        self._log(rec)
        return rec

    # ------------------------------------------------------------------ logging / history
    def _log(self, rec: dict):
        slim = {k: v for k, v in rec.items() if k != "explanation"}
        slim["explanation"] = {"shap_top": [(s["feature"], round(s["shap_t_ha"], 3)) for s in rec["explanation"]["shap"][:5]]}
        self.history.appendleft(slim)
        if config.LOG_REQUESTS:
            line = {"id": rec["id"], "t": rec["created_at"], "version": rec["model_version"], "mode": rec["mode"],
                    "disease": (rec["disease"] or {}).get("key"), "conf": (rec["disease"] or {}).get("confidence"),
                    "withheld": (rec["disease"] or {}).get("withheld"),
                    "yield_t_ha": (rec["yield"] or {}).get("t_ha"), "latency_ms": rec["latency_ms"]}
            try:
                with open(config.LOG_DIR / "requests.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(line) + "\n")
            except OSError:
                pass
