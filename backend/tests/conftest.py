"""Test fixtures: builds a tiny yield bundle and a random-weight (smoke) vision checkpoint in a temp dir
BEFORE the app is imported, so the API tests run in seconds without any real training data."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_tmp = Path(tempfile.mkdtemp(prefix="cropsense_test_"))
os.environ["WEIGHTS_DIR"] = str(_tmp / "w")
os.environ["REPORTS_DIR"] = str(_tmp / "r")
os.environ["LOG_DIR"] = str(_tmp / "l")
(_tmp / "w").mkdir(parents=True)

import joblib  # noqa: E402
import torch  # noqa: E402

from app.services import yield_model as ym  # noqa: E402
from app.services.vision import build_model  # noqa: E402
from ml.data_synth import generate  # noqa: E402


def _build_yield_bundle():
    df = generate(n_farms=120, y0=2016, y1=2023, seed=1)
    tr, va, te = ym.split_yield(df, "group", seed=0)
    bundle = {"background": tr.sample(60, random_state=0).reset_index(drop=True),
              "meta": {"synthetic": True, "n_train": len(tr)}}
    for tag, fused in (("structured", False), ("fused", True)):
        pipe = ym.fit(tr, "gb", fused, seed=0)
        bundle[tag] = {"pipeline": pipe, "name": "gb", "abs_err_q90_index": 0.25}
    joblib.dump(bundle, _tmp / "w" / "yield.joblib")


def _build_vision_ckpt():
    names = ["Tomato___healthy", "Tomato___Early_blight", "Tomato___Late_blight", "Potato___healthy"]
    torch.manual_seed(0)
    m = build_model("mobilenet_v3_small", len(names), pretrained=False)
    torch.save({"backbone": "mobilenet_v3_small", "class_names": names, "state_dict": m.state_dict(),
                "temperature": 1.0, "threshold": 0.5, "smoke": True}, _tmp / "w" / "vision.pt")


_build_yield_bundle()
_build_vision_ckpt()
