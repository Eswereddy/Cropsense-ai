"""Download the extra data used for field validation, new crops and the not-a-leaf detector (all from GitHub).

    python -m ml.prepare_extra --out data/extra

  plantdoc/  PlantDoc (Singh et al., CODS-COMAD 2020): real FIELD photos from the web, official train/test split,
             class names mapped onto the PlantVillage class names the model already uses.
  cotton/    AiJared/Cotton-Plant-Disease-Detection (6 classes, ~40 photos each)        -> EXPERIMENTAL
  rice/      aldrin233/RiceDiseases-DataSet (originals only) + Mr-Nobody0409 UCI subset (3 classes, no healthy class)
             -> EXPERIMENTAL
  nonleaf/   EliSchwartz/imagenet-sample-images: 1,000 ImageNet photos (one per class), negatives for the not-a-leaf probe.

Images are shrunk to <=512 px (<=320 px for nonleaf) while downloading. Every source is a public GitHub repo; check each
licence before redistributing the images (this script never commits them).
"""
from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

PLANTDOC = ("pratikkayal/PlantDoc-Dataset", {
    "Apple Scab Leaf": "Apple___Apple_scab", "Apple leaf": "Apple___healthy", "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy", "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy", "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight", "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy", "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight", "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy", "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy", "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot", "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot", "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus", "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold", "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot",
})
COTTON = ("AiJared/Cotton-Plant-Disease-Detection", "cotton-plant-disease-data", {
    "Aphids": "Cotton___Aphids", "Army worm": "Cotton___Army_worm", "Bacterial Blight": "Cotton___Bacterial_blight",
    "Healthy leaf": "Cotton___healthy", "Powdery Mildew": "Cotton___Powdery_mildew", "Target spot": "Cotton___Target_spot"})
RICE_A = ("aldrin233/RiceDiseases-DataSet", {"Bacterial leaf blight": "Rice___Bacterial_leaf_blight", "blast": "Rice___Blast",
                                              "brownspot": "Rice___Brown_spot"})
RICE_B = ("Mr-Nobody0409/Rice_Leaf_Disease_Detection", {"Bacterial leaf blight": "Rice___Bacterial_leaf_blight",
                                                         "Brown spot": "Rice___Brown_spot"})   # Leaf smut (19 images) skipped: too few
NONLEAF = "EliSchwartz/imagenet-sample-images"
IMG = re.compile(r"\.(jpe?g|png)$", re.I)


def git(*args, cwd=None) -> bytes:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True).stdout


def listing(repo: str, work: Path):
    d = work / repo.replace("/", "_")
    if not (d / ".git").exists():
        git("clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", f"https://github.com/{repo}", str(d))
    sha = git("rev-parse", "HEAD", cwd=d).decode().strip()
    files = [f for f in git("ls-tree", "-r", "--name-only", "-z", "HEAD", cwd=d).decode().split("\0") if IMG.search(f)]
    return sha, files


def download(repo: str, sha: str, path: str, dst: Path, max_side: int) -> bool:
    if dst.exists() and dst.stat().st_size > 500:
        return True
    url = f"https://raw.githubusercontent.com/{repo}/{sha}/" + urllib.parse.quote(path)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = r.read()
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.thumbnail((max_side, max_side))
            dst.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst, "JPEG", quality=90)
            return True
        except Exception:
            time.sleep(1 + attempt)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/extra")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    out = Path(a.out)
    work = out / "_repos"
    work.mkdir(parents=True, exist_ok=True)
    jobs = []   # (repo, sha, path, dst, max_side)
    manifest = {"plantdoc": {}, "cotton": {}, "rice": {}, "nonleaf": 0}

    repo, cmap = PLANTDOC
    sha, files = listing(repo, work)
    for f in files:
        parts = f.split("/")
        if len(parts) == 3 and parts[0] in ("train", "test") and parts[1] in cmap:
            cls = cmap[parts[1]]
            dst = out / "plantdoc" / parts[0] / cls / (re.sub(r"[^\w.\-]+", "_", parts[2]).rsplit(".", 1)[0] + ".jpg")
            jobs.append((repo, sha, f, dst, 512))
            manifest["plantdoc"].setdefault(parts[0], {}).setdefault(cls, 0)
            manifest["plantdoc"][parts[0]][cls] += 1

    repo, root, cmap = COTTON
    sha, files = listing(repo, work)
    for f in files:
        parts = f.split("/")
        if len(parts) == 3 and parts[0] == root and parts[1] in cmap:
            cls = cmap[parts[1]]
            jobs.append((repo, sha, f, out / "cotton" / cls / (re.sub(r"[^\w.\-]+", "_", parts[2]).rsplit(".", 1)[0] + ".jpg"), 512))
            manifest["cotton"][cls] = manifest["cotton"].get(cls, 0) + 1

    for tag, (repo, cmap) in (("a", RICE_A), ("b", RICE_B)):
        sha, files = listing(repo, work)
        for f in files:
            parts = f.split("/")
            if tag == "a" and not (len(parts) == 3 and parts[0] in cmap and parts[1].lower() == "orig"):
                continue                                   # originals only: the repo's 'rotated' copies are augmentations
            if tag == "b" and not (len(parts) == 2 and parts[0] in cmap):
                continue
            cls = cmap[parts[0]]
            jobs.append((repo, sha, f, out / "rice" / cls / f"{tag}_{re.sub(r'[^\w.\-]+', '_', parts[-1]).rsplit('.', 1)[0]}.jpg", 512))
            manifest["rice"][cls] = manifest["rice"].get(cls, 0) + 1

    sha, files = listing(NONLEAF, work)
    for f in files:
        jobs.append((NONLEAF, sha, f, out / "nonleaf" / (re.sub(r"[^\w.\-]+", "_", Path(f).name).rsplit(".", 1)[0] + ".jpg"), 320))
        manifest["nonleaf"] += 1

    print(f"{len(jobs)} images to fetch: {json.dumps({k: (sum(v.values()) if isinstance(v, dict) and k != 'plantdoc' else v) for k, v in manifest.items() if k != 'plantdoc'})}"
          f" + plantdoc {sum(sum(v.values()) for v in manifest['plantdoc'].values())}", flush=True)
    t0, failed = time.time(), []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [(j, ex.submit(download, *j)) for j in jobs]
        for i, (j, fu) in enumerate(futs, 1):
            if not fu.result():
                failed.append(j[2])
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"done: {len(jobs) - len(failed)} ok, {len(failed)} failed {failed[:3]}")


if __name__ == "__main__":
    main()
