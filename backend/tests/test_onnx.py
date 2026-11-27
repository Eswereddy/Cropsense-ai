"""The torch-free serving path (ONNX Runtime + numpy Grad-CAM) must reproduce the PyTorch model exactly."""
import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from app.services import vision_onnx  # noqa: E402
from app.services.vision import VisionService, build_model  # noqa: E402

NAMES = ["Tomato___healthy", "Tomato___Early_blight", "Tomato___Late_blight", "Potato___healthy", "Grape___healthy"]


@pytest.mark.parametrize("backbone", ["mobilenet_v3_small", "efficientnet_b0", "efficientnet_b0_timm", "resnet50"])
def test_onnx_matches_torch(backbone, tmp_path, monkeypatch):
    torch.manual_seed(2)
    m = build_model(backbone, len(NAMES), pretrained=False)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(0, 0.1)
            mod.running_var.uniform_(0.5, 1.5)
    ck = tmp_path / "vision.pt"
    torch.save({"backbone": backbone, "class_names": NAMES, "state_dict": m.state_dict(), "temperature": 1.7,
                "threshold": 0.6, "smoke": True}, ck)

    from ml import export_onnx
    monkeypatch.setattr(sys, "argv", ["export_onnx", "--ckpt", str(ck), "--outdir", str(tmp_path)])
    export_onnx.main()

    monkeypatch.setattr(vision_onnx, "ONNX_PATH", tmp_path / "vision.onnx")
    monkeypatch.setattr(vision_onnx, "HEAD_PATH", tmp_path / "vision_head.npz")
    monkeypatch.setattr(vision_onnx, "META_PATH", tmp_path / "vision_meta.json")
    onx, tch = vision_onnx.OnnxVisionService(), VisionService(ck)
    assert onx.loaded and onx.info["runtime"] == "onnx" and abs(onx.tau - 1.7) < 1e-9

    rng = np.random.default_rng(0)
    img = Image.fromarray((rng.random((300, 410, 3)) * 255).astype("uint8"))
    xt, xn = tch.preprocess(img), onx.preprocess(img)
    assert np.abs(xt.numpy() - xn).max() < 1e-5
    lt, ln = tch.logits(xt).numpy(), onx.logits(xn)
    assert np.abs(lt - ln).max() < 1e-3
    assert np.allclose(tch.calibrated_probs(tch.logits(xt)), onx.calibrated_probs(ln), atol=1e-5)

    c = int(lt.argmax())
    ct, cn = tch.gradcam(xt, c), onx.gradcam(xn, c)
    assert cn.shape == (224, 224) and 0 <= cn.min() and cn.max() <= 1.0 + 1e-6
    assert np.corrcoef(ct.ravel(), cn.ravel())[0, 1] > 0.999


def test_serving_modules_do_not_import_torch():
    """app.main + pipeline + onnx service must load with torch/shap/matplotlib blocked (Render free tier)."""
    import subprocess
    code = (
        "import sys\n"
        "class B:\n"
        "    def find_spec(self, n, p=None, t=None):\n"
        "        if n.split('.')[0] in ('torch','torchvision','shap','matplotlib','numba'): raise ImportError(n)\n"
        "sys.meta_path.insert(0, B())\n"
        "import app.main, app.services.pipeline, app.services.vision_onnx\n"
        "from app.services.pipeline import CropSensePipeline\n"
        "p = CropSensePipeline(); assert p.yields.loaded\n"
        "print('ok')\n"
    )
    import os
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(os.environ))
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-800:]
