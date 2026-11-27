"""Build a leaf-grouped PlantVillage subset WITHOUT downloading the whole 1.5 GB repo.

    python -m ml.prepare_plantvillage --out data/plantvillage --per-class 200

How: blobless shallow clone of github.com/spMohanty/PlantVillage-Dataset (file list only), pick up to --per-class images per
class (whole leaves, never half a leaf), then download just those images (parallel, raw.githubusercontent.com). Writes <out>/color/<Class>/<img>.JPG (ImageFolder
layout) and <out>/groups.json mapping every image to its leaf group. The repo ships per-class leaf maps (File -> Leaf #) for 31 of
38 classes; classes without a map get one group per image (same-leaf leakage cannot be excluded for those: reported).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import subprocess
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "https://github.com/spMohanty/PlantVillage-Dataset"


def run(cmd, cwd=None, inp=None):
    env = dict(os.environ, GIT_LITERAL_PATHSPECS="1")  # file names contain spaces, parentheses, commas
    return subprocess.run(cmd, cwd=cwd, input=inp, capture_output=True, check=True, env=env).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/plantvillage")
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    out = Path(a.out)
    repo = out / "_repo"
    out.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", REPO, str(repo)])

    files = run(["git", "ls-tree", "-r", "--name-only", "-z", "HEAD", "raw/color"], cwd=repo).decode().split("\0")
    files = [f for f in files if f.lower().endswith(".jpg")]
    by_class = defaultdict(list)
    for f in files:
        by_class[f.split("/")[2]].append(f)

    rng = random.Random(a.seed)
    chosen, groups, mapped = [], {}, 0
    for cls in sorted(by_class):
        # leaf map: "<file suffix after ___>" -> leaf number
        leaf = {}
        try:
            txt = run(["git", "show", f"HEAD:leaf_grouping/filtered_leafmaps/{cls}.csv"], cwd=repo).decode("utf-8", "ignore")
            for row in csv.reader(io.StringIO(txt)):
                if len(row) >= 2 and row[0] != "File Name":
                    leaf[row[0].strip()] = row[1].strip()
        except subprocess.CalledProcessError:
            pass
        by_group = defaultdict(list)
        for f in by_class[cls]:
            name = f.split("/")[-1]
            suffix = name.split("___", 1)[-1]
            gid = f"{cls}#leaf{leaf[suffix]}" if suffix in leaf else f"{cls}#img:{name}"
            by_group[gid].append(f)
        mapped += sum(len(v) for g, v in by_group.items() if "#leaf" in g)
        keys = sorted(by_group)
        rng.shuffle(keys)
        picked = []
        for k in keys:
            if len(picked) >= a.per_class:
                break
            picked.extend(by_group[k])
            for f in by_group[k]:
                groups[f.split("raw/color/", 1)[1]] = k
        chosen.extend(picked)
    print(f"{len(by_class)} classes | selected {len(chosen)} images | leaf-mapped fraction of repo: {mapped / len(files):.2f}")

    # download only the chosen images, in parallel, straight from raw.githubusercontent.com (pinned to the cloned commit)
    sha = run(["git", "rev-parse", "HEAD"], cwd=repo).decode().strip()
    color = out / "color"

    def fetch(f: str) -> str | None:
        rel = f.split("raw/color/", 1)[1]
        dst = color / rel
        if dst.exists() and dst.stat().st_size > 1000:
            return None
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/{sha}/" + urllib.parse.quote(f)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                if len(data) > 1000:
                    dst.write_bytes(data)
                    return None
            except Exception:
                time.sleep(1 + attempt)
        return f

    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, res in enumerate(ex.map(fetch, chosen), 1):
            if res:
                failed.append(res)
            if i % 500 == 0:
                print(f"  {i}/{len(chosen)} downloaded ({time.time() - t0:.0f}s)", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} downloads failed, e.g. {failed[:3]} - rerun to resume")
    keep = {f.split("raw/color/", 1)[1] for f in chosen}
    (out / "groups.json").write_text(json.dumps({k: v for k, v in groups.items() if k in keep}))
    n = sum(1 for _ in color.rglob("*.JPG"))
    print(f"ready: {n} images in {color}  | groups.json written")


if __name__ == "__main__":
    main()
