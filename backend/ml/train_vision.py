"""Train the vision branch (transfer learning) on a PlantVillage-style ImageFolder.

    python -m ml.train_vision --data /path/to/PlantVillage/color --backbone efficientnet_b0
    python -m ml.train_vision --data ... --backbone mobilenet_v3_large          # lighter, for phones
    python -m ml.train_vision --synthetic-smoke                                 # pipeline test only

Paper protocol implemented:
  * 70/15/15 stratified split (saved to weights/vision_split.json so evaluation reuses the exact test set)
  * ImageNet-pretrained backbone, frozen first, then fine-tuned
  * class weighting for imbalance; AdamW; cosine schedule; early stopping on validation loss; fixed seed
  * augmentation ONLY on the training split
  * temperature scaling fitted on validation logits (Eq. 2); ECE before / after
  * confidence threshold chosen on the validation split (target selective accuracy)
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

from app.config import METRICS_JSON, REPORTS_DIR, VISION_CKPT, WEIGHTS_DIR
from app.services.vision import (BACKBONES, build_model, eval_transform, fit_temperature, load_init_weights,
                                 set_backbone_frozen, train_transform)

from .metrics import classification_metrics, reliability


class SplitDS(Dataset):
    def __init__(self, base: ImageFolder, idx: list[int], tf):
        self.base, self.idx, self.tf = base, idx, tf

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        path, y = self.base.samples[self.idx[i]]
        return self.tf(Image.open(path).convert("RGB")), y


def make_smoke_dataset(root: Path, n_classes=4, per_class=24, seed=0):
    """Tiny synthetic images (coloured blobs) so the code path can be tested without real data."""
    rng = random.Random(seed)
    names = ["Tomato___healthy", "Tomato___Early_blight", "Tomato___Late_blight", "Potato___healthy"][:n_classes]
    for c, name in enumerate(names):
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img = Image.new("RGB", (256, 256), (30 + 20 * c, 120, 40))
            dr = ImageDraw.Draw(img)
            for _ in range(3 + 3 * c):
                x, y = rng.randint(20, 230), rng.randint(20, 230)
                dr.ellipse([x, y, x + 25, y + 25], fill=(110, 70 + 30 * c, 20))
            img.save(d / f"{i}.jpg")


@torch.no_grad()
def collect_logits(model, loader, device):
    model.eval()
    L, Y = [], []
    for x, y in loader:
        L.append(model(x.to(device)).cpu())
        Y.append(y)
    return torch.cat(L), torch.cat(Y)


def run_epoch(model, loader, loss_fn, device, opt=None, sched=None):
    train = opt is not None
    model.train(train)
    tot, n, correct = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
                if sched is not None:
                    sched.step()
            tot += loss.item() * len(y)
            n += len(y)
            correct += (out.argmax(1) == y).sum().item()
    return tot / n, correct / n


def grouped_stratified_split(targets, groups, seed, ratios=(0.70, 0.15, 0.15)):
    """Per-class split by GROUP (leaf), never by image: photos of the same leaf stay on one side (no leakage)."""
    from collections import defaultdict
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        by = defaultdict(list)
        for i in idx:
            by[groups[i]].append(int(i))
        keys = sorted(by)
        rng.shuffle(keys)
        n = len(idx)
        cut_tr, cut_va = ratios[0] * n, (ratios[0] + ratios[1]) * n
        acc = 0
        for k in keys:
            parts[0 if acc < cut_tr else 1 if acc < cut_va else 2].extend(by[k])
            acc += len(by[k])
    return [np.array(sorted(p)) for p in parts]


def pick_threshold(probs: np.ndarray, labels: np.ndarray, target_acc=0.98, min_cov=0.8, default=0.70) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    for t in np.linspace(0.30, 0.99, 70):
        m = conf >= t
        if m.mean() >= min_cov and (pred[m] == labels[m]).mean() >= target_acc:
            return float(t)
    return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--backbone", default="efficientnet_b0", choices=BACKBONES)
    ap.add_argument("--head-epochs", type=int, default=3)
    ap.add_argument("--ft-epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--target-acc", type=float, default=0.98, help="selective accuracy used to choose the threshold")
    ap.add_argument("--no-pretrained", action="store_true", help="skip ImageNet weights (offline testing only)")
    ap.add_argument("--init-weights", help="local ImageNet .pth for the backbone (when the download host is unreachable)")
    ap.add_argument("--splits", help="JSON {relative_path: train|val|test}: fixed assignments (e.g. PlantDoc official test set)")
    ap.add_argument("--strong-aug", action="store_true", help="heavier augmentation for field robustness")
    ap.add_argument("--groups", help="JSON {relative_path: group_id}; images of one group (same leaf) never cross splits")
    ap.add_argument("--resume-head", help="path written after the head phase (<out>.head): skip straight to fine-tuning")
    ap.add_argument("--max-train-minutes", type=float, default=0, help="stop fine-tuning after this many minutes (0 = no limit)")
    ap.add_argument("--synthetic-smoke", action="store_true")
    ap.add_argument("--out", default=str(VISION_CKPT))
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp = None
    if a.synthetic_smoke:
        tmp = tempfile.TemporaryDirectory()
        data_root = Path(tmp.name)
        make_smoke_dataset(data_root)
        a.backbone, a.head_epochs, a.ft_epochs, a.workers = "mobilenet_v3_small", 2, 2, 0
        pretrained = False
    else:
        if not a.data:
            ap.error("--data is required (ImageFolder with one sub-folder per class)")
        data_root, pretrained = Path(a.data), not a.no_pretrained

    base = ImageFolder(str(data_root))
    classes = base.classes
    targets = np.array(base.targets)
    idx = np.arange(len(base))
    if a.groups or a.splits:
        rels = [Path(p).relative_to(data_root).as_posix() for p, _ in base.samples]
        fixed = json.loads(Path(a.splits).read_text()) if a.splits else {}
        free = np.array([i for i, r in enumerate(rels) if r not in fixed], dtype=int)
        f_tr, f_va, f_te = ([i for i, r in enumerate(rels) if fixed.get(r) == k] for k in ("train", "val", "test"))
        if a.groups:
            gmap = json.loads(Path(a.groups).read_text())
            grp = [gmap.get(r, p) for r, (p, _) in zip(rels, base.samples)]
            g_tr, g_va, g_te = grouped_stratified_split(targets[free], [grp[i] for i in free], a.seed)
            print(f"leaf-grouped split: {len(set(grp))} groups | fixed-assigned images: {len(fixed)}")
        elif len(free):
            g_tr, rest = train_test_split(np.arange(len(free)), test_size=0.30, stratify=targets[free], random_state=a.seed)
            g_va, g_te = train_test_split(rest, test_size=0.50, stratify=targets[free][rest], random_state=a.seed)
        else:
            g_tr = g_va = g_te = np.array([], dtype=int)
        tr_i = np.array(sorted(list(free[g_tr]) + f_tr))
        va_i = np.array(sorted(list(free[g_va]) + f_va))
        te_i = np.array(sorted(list(free[g_te]) + f_te))
    else:
        tr_i, rest = train_test_split(idx, test_size=0.30, stratify=targets, random_state=a.seed)
        va_i, te_i = train_test_split(rest, test_size=0.50, stratify=targets[rest], random_state=a.seed)
    print(f"{len(classes)} classes | train/val/test = {len(tr_i)}/{len(va_i)}/{len(te_i)} | device={device}")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    split_path = Path(a.out).with_name("vision_split.json")
    split_path.write_text(json.dumps({
        "root": str(data_root) if not a.synthetic_smoke else "SMOKE", "seed": a.seed,
        "test": [base.samples[i][0] for i in te_i], "val": [base.samples[i][0] for i in va_i],
        "classes": classes}))

    dl = lambda ds, sh: DataLoader(ds, batch_size=a.batch, shuffle=sh, num_workers=a.workers, pin_memory=device.type == "cuda")
    train_loader = dl(SplitDS(base, list(tr_i), train_transform(a.strong_aug)), True)
    val_loader = dl(SplitDS(base, list(va_i), eval_transform()), False)
    test_loader = dl(SplitDS(base, list(te_i), eval_transform()), False)

    counts = np.bincount(targets[tr_i], minlength=len(classes)).astype(float)
    w = torch.tensor(counts.sum() / (len(classes) * np.maximum(counts, 1)), dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=w)  # class-imbalance handling

    model = build_model(a.backbone, len(classes), pretrained=pretrained and not a.init_weights)
    if a.init_weights:
        load_init_weights(model, a.init_weights)
        print("loaded ImageNet init weights from", a.init_weights)
    model = model.to(device)
    t_start = time.time()
    best = {"loss": 1e9, "state": None, "epoch": -1}
    history = []

    def phase(frozen: bool, epochs: int, lr: float, tag: str):
        set_backbone_frozen(model, a.backbone, frozen)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * len(train_loader)))
        bad = 0
        for ep in range(epochs):
            t0 = time.time()
            tl, ta = run_epoch(model, train_loader, loss_fn, device, opt, sched)
            vl, va = run_epoch(model, val_loader, loss_fn, device)
            history.append({"phase": tag, "epoch": ep, "train_loss": tl, "train_acc": ta, "val_loss": vl, "val_acc": va})
            print(f"[{tag}] ep{ep} train {tl:.3f}/{ta:.3f} val {vl:.3f}/{va:.3f} ({time.time()-t0:.0f}s)")
            if a.max_train_minutes and (time.time() - t_start) / 60 > a.max_train_minutes:
                print("time budget reached, stopping"); 
                if vl < best["loss"] - 1e-4:
                    best.update(loss=vl, epoch=len(history), state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                break
            if vl < best["loss"] - 1e-4:
                best.update(loss=vl, epoch=len(history), state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                bad = 0
                torch.save({"best_state": best["state"], "loss": vl, "history": history}, str(a.out) + ".best")  # survive a crash
            else:
                bad += 1
                if bad >= a.patience:
                    print("early stop"); break

    if a.resume_head and Path(a.resume_head).exists():
        ck = torch.load(a.resume_head, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        best.update(loss=ck["best_loss"], state=ck["best_state"], epoch=ck["best_epoch"])
        history.extend(ck["history"])
        print("resumed after head phase:", a.resume_head)
    else:
        phase(True, a.head_epochs, a.lr_head, "head")
        torch.save({"model": model.state_dict(), "best_loss": best["loss"], "best_state": best["state"],
                    "best_epoch": best["epoch"], "history": history}, str(a.out) + ".head")
    phase(False, a.ft_epochs, a.lr_ft, "finetune")
    if best["state"] is None:
        best["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best["state"])

    # temperature scaling on VALIDATION logits only; threshold on validation only
    vl, vy = collect_logits(model, val_loader, device)
    tau = fit_temperature(vl, vy)
    p_raw, p_cal = torch.softmax(vl, -1).numpy(), torch.softmax(vl / tau, -1).numpy()
    ece_before, ece_after = reliability(p_raw, vy.numpy())["ece"], reliability(p_cal, vy.numpy())["ece"]
    thr = pick_threshold(p_cal, vy.numpy(), a.target_acc)
    val_acc = float((p_cal.argmax(1) == vy.numpy()).mean())
    print(f"tau={tau:.3f}  ECE {ece_before:.4f} -> {ece_after:.4f}  threshold={thr:.2f}  val_acc={val_acc:.4f}")

    torch.save({
        "backbone": a.backbone, "class_names": classes, "state_dict": best["state"], "temperature": tau,
        "threshold": thr, "smoke": bool(a.synthetic_smoke), "val_acc": val_acc, "ece_before": ece_before,
        "ece_after": ece_after, "epochs": len(history), "seed": a.seed, "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, a.out)
    print(f"saved -> {a.out}")

    # the test split is evaluated ONCE here for the log; ml/eval_vision.py re-runs it for the report
    tl_, ty = collect_logits(model, test_loader, device)
    tm = classification_metrics(ty.numpy(), tl_.argmax(1).numpy())
    print("TEST (single pass):", {k: round(v, 4) for k, v in tm.items()})

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cur = json.loads(METRICS_JSON.read_text()) if METRICS_JSON.exists() else {}
    cur["vision_training"] = {"backbone": a.backbone, "history": history, "temperature": tau, "ece_before": ece_before,
                              "ece_after": ece_after, "threshold": thr, "smoke": bool(a.synthetic_smoke),
                              "seed": a.seed, "n": [len(tr_i), len(va_i), len(te_i)]}
    if a.synthetic_smoke:  # never let smoke-test numbers look like results
        cur["vision_training"]["note"] = "synthetic smoke test; numbers are meaningless"
    METRICS_JSON.write_text(json.dumps(cur, indent=2))
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()
