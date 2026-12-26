"""Merge PlantVillage subset + PlantDoc (field) + cotton + rice into ONE ImageFolder with fixed, leakage-safe splits.

    python -m ml.build_union --pv data/pv --extra data/extra --out data/union

Writes (symlinks, no copies):
  <out>/color/<Class>/<source>__<file>.jpg      source in {pv, pd, cotton, rice}
  <out>/groups.json   path -> leaf/group id (PlantVillage leaf maps; everything else one group per image)
  <out>/splits.json   path -> train|val|test for everything EXCEPT PlantVillage (the trainer splits those by leaf group)
Rules: PlantDoc official test split -> test (never trained on, never used for threshold/temperature);
       PlantDoc train -> 85 % train / 15 % val; cotton & rice -> 70/15/15 per class (tiny: experimental classes).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src.resolve(), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pv", required=True)
    ap.add_argument("--extra", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pv, extra, out = Path(a.pv), Path(a.extra), Path(a.out)
    rng = random.Random(a.seed)
    groups = json.loads((pv / "groups.json").read_text())
    new_groups, splits = {}, {}
    color = out / "color"

    for p in sorted((pv / "color").rglob("*")):
        if p.suffix.lower() == ".jpg":
            rel_old = p.relative_to(pv / "color").as_posix()
            cls = p.parent.name
            rel = f"{cls}/pv__{p.name}"
            link(p, color / rel)
            new_groups[rel] = groups.get(rel_old, rel_old)

    for split in ("train", "test"):
        for p in sorted((extra / "plantdoc" / split).rglob("*.jpg")):
            cls = p.parent.name
            rel = f"{cls}/pd__{split}_{p.name}"
            link(p, color / rel)
            new_groups[rel] = rel
            splits[rel] = "test" if split == "test" else ("val" if rng.random() < 0.15 else "train")

    for src in ("cotton", "rice"):
        for cdir in sorted(p for p in (extra / src).iterdir() if p.is_dir()):
            files = sorted(cdir.glob("*.jpg"))
            rng.shuffle(files)
            n = len(files)
            for i, p in enumerate(files):
                rel = f"{cdir.name}/{src}__{p.name}"
                link(p, color / rel)
                new_groups[rel] = rel
                splits[rel] = "train" if i < 0.7 * n else "val" if i < 0.85 * n else "test"

    (out / "groups.json").write_text(json.dumps(new_groups))
    (out / "splits.json").write_text(json.dumps(splits))
    classes = sorted(p.name for p in color.iterdir() if p.is_dir())
    from collections import Counter
    c = Counter(v for v in splits.values())
    print(f"{len(classes)} classes, {len(new_groups)} images | fixed splits: {dict(c)} | PlantVillage images: "
          f"{sum(1 for k in new_groups if '/pv__' in k)} (split by leaf group)")


if __name__ == "__main__":
    main()
