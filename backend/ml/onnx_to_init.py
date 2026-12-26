"""Recover a PyTorch starting point from the shipped weights/vision.onnx (EfficientNet-B0, timm layout).

    python -m ml.onnx_to_init --data data/tomato --out data/leaf_init.pth

Use it when the ImageNet download hosts are unreachable: the shipped backbone already knows leaves.
The ONNX export folded BatchNorm into the convolutions. BatchNorm layers are restored from activation statistics
measured on training photos, so that in eval mode the network computes exactly what the ONNX file computes.
The script checks that equality before saving.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnx import numpy_helper
from PIL import Image

from app.config import WEIGHTS_DIR
from app.services.vision import build_model
from app.services.vision_onnx import preprocess_np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=str(WEIGHTS_DIR / "vision.onnx"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=384)
    a = ap.parse_args()

    graph = onnx.load(a.onnx).graph
    init = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in graph.initializer}
    model = build_model("efficientnet_b0_timm", 1000, pretrained=False).eval()
    mods = dict(model.named_modules())

    order, fused = [], {}
    for node in graph.node:
        if node.op_type != "Conv":
            continue
        parts = node.name.strip("/").split("/")[:-1]          # e.g. blocks / blocks.0 / blocks.0.0 / se / conv_reduce
        deep = [i for i, part in enumerate(parts) if part.startswith("blocks.")]
        name = ".".join(parts[deep[-1]:] if deep else parts)
        conv = mods[name]
        conv.weight.data = init[node.input[1]].clone()
        bias = init[node.input[2]].clone()
        if conv.bias is not None:                    # squeeze-excite convs keep their own bias
            conv.bias.data = bias
        else:
            order.append(name)
            fused[name] = bias

    # every bias-free conv is followed by a BatchNorm in the timm module tree
    bn_of, names = {}, [n for n, _ in model.named_modules()]
    for c in order:
        nxt = next(n for n in names[names.index(c) + 1:] if isinstance(mods[n], nn.BatchNorm2d))
        bn_of[c] = mods[nxt]

    rng = random.Random(0)
    splits = json.loads((Path(a.data) / "splits.json").read_text())
    train = sorted(k for k, v in splits.items() if v == "train")
    xs = [preprocess_np(Image.open(Path(a.data) / "color" / r).convert("RGB"))[0] for r in rng.sample(train, a.n)]
    x = torch.from_numpy(np.stack(xs))

    for bn in bn_of.values():                        # identity while we measure
        bn.weight.data.fill_(1), bn.bias.data.zero_(), bn.running_mean.zero_(), bn.running_var.fill_(1 - bn.eps)
    # one layer at a time: set its BatchNorm so the layer outputs (conv + folded bias), as the ONNX graph does
    for c in order:
        stats = []
        hook = mods[c].register_forward_hook(lambda _m, _i, out, s=stats: s.append((out.mean((0, 2, 3)), out.var((0, 2, 3)))))
        with torch.no_grad():
            for i in range(0, len(x), 64):
                model.forward_features(x[i:i + 64])
        hook.remove()
        mean = torch.stack([m for m, _ in stats]).mean(0)
        var = torch.stack([v for _, v in stats]).mean(0).clamp(min=1e-4)
        bn = bn_of[c]
        bn.running_mean.copy_(mean)
        bn.running_var.copy_(var)
        bn.weight.data = (var + bn.eps).sqrt()
        bn.bias.data = mean + fused[c]

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    ref = sess.run(None, {"input": x[:8].numpy()})[0]
    with torch.no_grad():
        got = model.forward_features(x[:8]).numpy()
    rel = float(np.abs(got - ref).max() / np.abs(ref).max())
    print(f"recovered {len(order)} conv+bn pairs | max relative feature difference vs ONNX: {rel:.2e}")
    assert rel < 1e-2, "recovered network does not match the ONNX file"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out)


if __name__ == "__main__":
    main()
