"""Second fine-tuning stage for the tomato model (run after ml.train_vision).

    python -m ml.finetune_tomato --data data/tomato --ckpt weights/tomato/vision.pt.best --out weights/tomato/vision.pt

Differences from ml.train_vision, chosen from the first stage's VALIDATION errors (late blight was pulled into the rare
deficiency classes): class weights are the square root of inverse frequency, crops keep at least 55 % of the photo, and
the epoch is selected by validation macro-F1. Temperature and threshold come from validation only.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from app.services.vision import build_model, eval_transform, fit_temperature

from .metrics import reliability
from .train_vision import pick_threshold


class Photos(Dataset):
    def __init__(self, root, rels, classes, tf):
        self.root, self.rels, self.classes, self.tf = root, rels, classes, tf

    def __len__(self):
        return len(self.rels)

    def __getitem__(self, i):
        rel = self.rels[i]
        return self.tf(Image.open(self.root / "color" / rel).convert("RGB")), self.classes.index(rel.split("/")[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tomato")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--max-minutes", type=float, default=80)
    ap.add_argument("--bf16", action="store_true", help="CPU bfloat16 autocast (much faster on AMX / AVX-512-BF16)")
    a = ap.parse_args()
    torch.manual_seed(0)
    root = Path(a.data)
    splits = json.loads((root / "splits.json").read_text())
    classes = sorted({k.split("/")[0] for k in splits})
    part = {s: sorted(k for k, v in splits.items() if v == s) for s in ("train", "val")}

    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.55, 1.0)), transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(0.2), transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    tl = DataLoader(Photos(root, part["train"], classes, train_tf), batch_size=32, shuffle=True, drop_last=True)
    vl = DataLoader(Photos(root, part["val"], classes, eval_transform()), batch_size=32)

    counts = np.bincount([classes.index(r.split("/")[0]) for r in part["train"]], minlength=len(classes)).astype(float)
    w = np.sqrt(counts.sum() / (len(classes) * counts))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32), label_smoothing=0.05)

    model = build_model("efficientnet_b0_timm", len(classes))
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck.get("best_state") or ck["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tl), pct_start=0.15)
    amp = (lambda: torch.autocast("cpu", dtype=torch.bfloat16)) if a.bf16 else contextlib.nullcontext

    def validate():
        model.eval()
        logits, ys = [], []
        with torch.no_grad():
            for x, y in vl:
                logits.append(model(x))
                ys.append(y)
        return torch.cat(logits), torch.cat(ys)

    def save(state, history):
        logits, ys = validate()
        tau = fit_temperature(logits, ys)
        p = torch.softmax(logits / tau, -1).numpy()
        torch.save({"backbone": "efficientnet_b0_timm", "class_names": classes, "state_dict": state, "temperature": tau,
                    "threshold": pick_threshold(p, ys.numpy(), 0.95, 0.6), "smoke": False,
                    "val_acc": float((p.argmax(1) == ys.numpy()).mean()), "ece_before": reliability(torch.softmax(logits, -1).numpy(), ys.numpy())["ece"],
                    "ece_after": reliability(p, ys.numpy())["ece"], "epochs": len(history), "seed": 0,
                    "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, a.out)

    best, history, start = 0.0, [], time.time()
    for ep in range(a.epochs):
        model.train()
        t0, hit, n = time.time(), 0, 0
        for x, y in tl:
            opt.zero_grad()
            with amp():
                out = model(x)
            loss_fn(out.float(), y).backward()
            opt.step()
            sched.step()
            hit += (out.argmax(1) == y).sum().item()
            n += len(y)
        logits, ys = validate()
        acc = float((logits.argmax(1) == ys).float().mean())
        f1 = float(f1_score(ys.numpy(), logits.argmax(1).numpy(), average="macro"))
        history.append({"epoch": ep, "train_acc": hit / n, "val_acc": acc, "val_macro_f1": f1})
        print(f"ep{ep} train {hit / n:.3f} val {acc:.3f} f1 {f1:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best:
            best = f1
            save({k: v.detach().clone() for k, v in model.state_dict().items()}, history)
        if (time.time() - start) / 60 * (ep + 2) / (ep + 1) > a.max_minutes:
            print("time budget reached")
            break
    Path(a.out).with_name("history.json").write_text(json.dumps(history, indent=1))
    print("done")


if __name__ == "__main__":
    main()
