"""Build the 15-class tomato dataset (lab + real field photos) with leakage-safe fixed splits.

    python -m ml.prepare_tomato --pv <PlantVillage-Dataset> --tv <Tomato-Village> --pd <PlantDoc-Dataset> --out data/tomato

Sources (all public GitHub repos; images are never committed, check each licence before redistributing):
  PlantVillage   github.com/spMohanty/PlantVillage-Dataset        10 lab classes, split 70/15/15 BY LEAF, capped per class
  Tomato-Village github.com/mamta-joshi-gehlot/Tomato-Village     Indian field photos, official train/val/test (Variant-a)
  PlantDoc       github.com/pratikkayal/PlantDoc-Dataset          web field photos; official test stays test
Near-duplicates (same perceptual hash) of a test photo are removed from train/val, and of a val photo from train.
Writes <out>/color/<Class>/<source>__<file>.jpg, <out>/splits.json and <out>/counts.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .prepare_extra import PLANTDOC

PV_PREFIX = "Tomato___"
TV_MAP = {
    "Early_blight": "Tomato___Early_blight", "Late_blight": "Tomato___Late_blight", "Healthy": "Tomato___healthy",
    "Leaf Miner": "Tomato___Leaf_miner", "Magnesium Deficiency": "Tomato___Magnesium_deficiency",
    "Nitrogen Deficiency": "Tomato___Nitrogen_deficiency", "Pottassium Deficiency": "Tomato___Potassium_deficiency",
    "Spotted Wilt Virus": "Tomato___Spotted_wilt_virus",
}
IMG = {".jpg", ".jpeg", ".png"}


def dhash(img: Image.Image) -> int:
    a = np.asarray(img.convert("L").resize((9, 8)), dtype=np.int16)
    return int("".join("1" if b else "0" for b in (a[:, 1:] > a[:, :-1]).ravel()), 2)


def pv_items(root: Path, cap: int, rng: random.Random):
    for cdir in sorted((root / "raw" / "color").glob(PV_PREFIX + "*")):
        leaf = {}
        f = root / "leaf_grouping" / "filtered_leafmaps" / f"{cdir.name}.csv"
        if f.exists():
            for row in csv.reader(f.read_text(errors="ignore").splitlines()):
                if len(row) >= 2 and row[0] != "File Name":
                    leaf[row[0].strip()] = row[1].strip()
        groups = defaultdict(list)
        for p in sorted(cdir.iterdir()):
            if p.suffix.lower() in IMG:
                suffix = p.name.split("___", 1)[-1]
                groups[leaf.get(suffix, f"img:{p.name}")].append(p)
        keys = sorted(groups)
        rng.shuffle(keys)
        picked = []                                  # whole leaves only, up to the cap
        for k in keys:
            if sum(len(g) for g in picked) >= cap:
                break
            picked.append(groups[k])
        n, done = sum(len(g) for g in picked), 0
        for g in picked:
            split = "train" if done < 0.70 * n else "val" if done < 0.85 * n else "test"
            done += len(g)
            for p in g:
                yield "pv", cdir.name, split, p


def tv_items(root: Path):
    base = root / "Variant-a(Multiclass Classification)"
    for split in ("train", "val", "test"):
        for folder, cls in TV_MAP.items():
            for p in sorted((base / split / folder).glob("*")):
                if p.suffix.lower() in IMG:
                    yield "tv", cls, split, p


def pd_items(root: Path, rng: random.Random):
    cmap = {k: v for k, v in PLANTDOC[1].items() if v.startswith(PV_PREFIX)}
    for split in ("train", "test"):
        for folder, cls in cmap.items():
            for p in sorted((root / split / folder).glob("*")):
                if p.suffix.lower() in IMG:
                    yield "pd", cls, "test" if split == "test" else ("val" if rng.random() < 0.15 else "train"), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", required=True)
    ap.add_argument("--tv", required=True)
    ap.add_argument("--pd", required=True)
    ap.add_argument("--out", default="data/tomato")
    ap.add_argument("--pv-cap", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    items = [*pv_items(Path(a.pv), a.pv_cap, rng), *tv_items(Path(a.tv)), *pd_items(Path(a.pd), rng)]

    rank = {"test": 0, "val": 1, "train": 2}         # test claims a hash first, then val, then train
    seen: dict[int, str] = {}
    splits, counts, dropped, broken = {}, defaultdict(Counter), 0, 0
    for i, (src, cls, split, p) in enumerate(sorted(items, key=lambda t: (rank[t[2]], str(t[3])))):
        try:
            img = Image.open(p).convert("RGB")
        except OSError:
            broken += 1
            continue
        h = dhash(img)
        if src != "pv":                              # PlantVillage is already split by physical leaf
            if h in seen and seen[h] != split:
                dropped += 1
                continue
            seen.setdefault(h, split)
        img.thumbnail((384, 384))
        rel = f"{cls}/{src}__{i:05d}_{re.sub(r'[^A-Za-z0-9_.-]+', '_', p.stem)[:40]}.jpg"
        dst = out / "color" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, "JPEG", quality=92)
        splits[rel] = split
        counts[cls][f"{src}_{split}"] += 1
    (out / "splits.json").write_text(json.dumps(splits))
    (out / "counts.json").write_text(json.dumps(counts, indent=2, sort_keys=True))
    print(f"{len(counts)} classes | {Counter(splits.values())} | near-duplicates dropped {dropped} | unreadable {broken}")
    for c in sorted(counts):
        print(f"  {c:48s} {dict(sorted(counts[c].items()))}")


if __name__ == "__main__":
    main()
