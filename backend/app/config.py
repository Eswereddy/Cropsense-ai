"""Central configuration for CropSense-XAI (paper Sections III-V)."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", BASE_DIR / "weights"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", BASE_DIR / "reports"))
LOG_DIR = Path(os.getenv("LOG_DIR", BASE_DIR / "logs"))

VISION_CKPT = WEIGHTS_DIR / "vision.pt"
YIELD_BUNDLE = WEIGHTS_DIR / "yield.joblib"
METRICS_JSON = REPORTS_DIR / "metrics.json"

MODEL_VERSION = os.getenv("MODEL_VERSION", "cropsense-xai-0.1.0")

# Paper Sec. V-B: the withholding threshold is chosen on the validation set.
# The vision checkpoint stores that value; this is only the fallback.
DEFAULT_CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.70"))

MAX_IMAGE_MB = float(os.getenv("MAX_IMAGE_MB", "8"))
IMAGE_SIZE = 224
DEVICE = os.getenv("DEVICE", "cpu")  # "cuda" if available on your server
# "auto": use ONNX Runtime when weights/vision.onnx exists (small servers, no torch), else PyTorch.
VISION_BACKEND = os.getenv("VISION_BACKEND", "auto")  # auto | onnx | torch

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]

# Privacy (paper Sec. V-C): images are processed in memory and never written to disk.
# Request log keeps only metadata (no image, no name, no address).
LOG_REQUESTS = os.getenv("LOG_REQUESTS", "1") == "1"

DISCLAIMER_EN = (
    "These are model estimates, not guaranteed outcomes. Use them as decision support "
    "and confirm with your local agriculture officer / Krishi Vigyan Kendra (KVK) before acting."
)
DISCLAIMER_TE = (
    "ఇవి మోడల్ అంచనాలు మాత్రమే, హామీ ఫలితాలు కావు. చర్య తీసుకునే ముందు మీ స్థానిక వ్యవసాయ అధికారి / "
    "కృషి విజ్ఞాన కేంద్రం (KVK)తో నిర్ధారించుకోండి."
)
