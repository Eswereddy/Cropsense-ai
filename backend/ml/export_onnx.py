"""Export weights/vision.pt for torch-free serving (ONNX Runtime + numpy Grad-CAM).

    python -m ml.export_onnx                      # weights/vision.pt -> vision.onnx + vision_head.npz + vision_meta.json
Run once after training (needs torch, which the small server does NOT need). Commit the three files with yield.joblib.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn as nn

from app.config import VISION_CKPT, WEIGHTS_DIR
from app.services.vision import build_model


def split_model(model: nn.Module, backbone: str):
    """-> (feature extractor module, list of head layer descriptors). Head = pooled vector -> logits."""
    if backbone == "resnet50":
        feats = nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                              model.layer1, model.layer2, model.layer3, model.layer4)
        head = [("linear", model.fc)]
    elif backbone == "efficientnet_b0_timm":
        class _Feats(nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m.forward_features(x)
        feats = _Feats(model)
        head = [("linear", model.classifier)]                # global pool -> (dropout) -> Linear
    elif backbone == "efficientnet_b0":
        feats = model.features
        head = [("linear", model.classifier[-1])]            # Dropout is identity at inference
    elif backbone.startswith("mobilenet_v3"):
        feats = model.features
        head = [("linear", model.classifier[0]), ("hardswish", None), ("linear", model.classifier[-1])]
    else:
        raise ValueError(backbone)
    return feats, head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(VISION_CKPT))
    ap.add_argument("--outdir", default=str(WEIGHTS_DIR))
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = build_model(ck["backbone"], len(ck["class_names"]), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    feats, head = split_model(model, ck["backbone"])
    feats.eval()

    out = WEIGHTS_DIR if a.outdir is None else __import__("pathlib").Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(feats, dummy, str(out / "vision.onnx"), input_names=["input"], output_names=["features"],
                      dynamic_axes={"input": {0: "n"}, "features": {0: "n"}}, opset_version=17, dynamo=False)

    arrays, k = {}, 0
    for kind, layer in head:
        if kind == "linear":
            arrays[f"W{k}"] = layer.weight.detach().numpy().astype(np.float32)
            arrays[f"b{k}"] = layer.bias.detach().numpy().astype(np.float32)
            k += 1
    np.savez(out / "vision_head.npz", **arrays)
    meta = {key: ck.get(key) for key in ("backbone", "class_names", "temperature", "threshold", "smoke", "val_acc",
                                           "ece_before", "ece_after", "epochs", "trained_at", "seed")}
    (out / "vision_meta.json").write_text(json.dumps(meta, indent=2))

    # self-check: ONNX features + numpy head must reproduce the torch logits
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out / "vision.onnx"), providers=["CPUExecutionProvider"])
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref = model(x).numpy()
    f = sess.run(None, {"input": x.numpy()})[0]
    pooled = f.mean(axis=(2, 3))
    h = pooled
    for kind, layer in head:
        if kind == "linear":
            h = h @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()
        else:
            h = h * np.clip(h + 3, 0, 6) / 6
    err = float(np.abs(h - ref).max())
    print(f"exported to {out}  | max |logit diff| vs torch = {err:.2e}")
    assert err < 1e-3, "export mismatch"


if __name__ == "__main__":
    main()
