"""Stage 5.2C comprehensive read-only & SIFT audit of RiceLeafBD (10.17632/kx9rx8p2mz.1)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

ZIP_PATH = Path(r"C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\raw_downloads\RiceLeafBD_10.17632_kx9rx8p2mz.1.zip")
OUT_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2C_Dataset_Acquisition")
EXTRACT_DIR = OUT_DIR / "extracted_riceleafbd"

# Leakage reference sources (PD test files strictly NEVER opened; only manifest SHA checked)
PD_MANIFEST = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_7_Final_Dataset_Freeze\frozen_clean_baseline_4883_manifest.csv")
PD_RAW_ROOT = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_PaddyDoctor_Audit\extracted_4class_raw")
SETHY_INV = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit\image_inventory.csv")
SETHY_ROOT = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit\official_extracted\Rice Leaf Disease Images")
MENDELEY_S3_ROOT = Path(r"C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\audit_workspace\Rice_V1_Mendeley_Stage3")
ICAR_ROOT = Path(r"C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\audit_workspace\Rice_V1_Clean")
AGML_ROOT = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_1_Final_Dataset\extracted_4class")

FOLDER_TO_CANONICAL = {
    "Bacterial Leaf Blight": "bacterial_leaf_blight",
    "Brown Spot": "brown_spot",
    "Healthy Leaf": "normal",
}


def compute_d4_phashes(rgb_arr: np.ndarray) -> List[int]:
    """Compute 8 dihedral 64-bit DCT perceptual hashes for rotation/flip invariance."""
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    hashes: List[int] = []
    for k in range(4):
        rot = np.rot90(small, k)
        for v in (rot, np.fliplr(rot)):
            dct = cv2.dct(v)
            low = dct[:8, :8]
            med = float(np.median(low.flatten()[1:]))
            bits = (low.flatten() > med).astype(np.uint64)
            h = 0
            for b in bits:
                h = (h << 1) | int(b)
            hashes.append(h)
    return hashes


def min_d4_dist(hashes_a: int, d4_b: Sequence[int]) -> int:
    return min((hashes_a ^ hb).bit_count() for hb in d4_b)


def sift_verify(path_a: Path, path_b: Path) -> Tuple[int, float]:
    img1 = cv2.imdecode(np.fromfile(str(path_a), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imdecode(np.fromfile(str(path_b), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img1 is None or img2 is None:
        return 0, 0.0
    # Resize long side to 640 max for consistent SIFT scale
    def norm_gray(g):
        h, w = g.shape
        sc = 640.0 / float(max(h, w))
        if sc < 1.0:
            g = cv2.resize(g, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        return g
    g1, g2 = norm_gray(img1), norm_gray(img2)
    sift = cv2.SIFT_create(nfeatures=800)
    kp1, des1 = sift.detectAndCompute(g1, None)
    kp2, des2 = sift.detectAndCompute(g2, None)
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return 0, 0.0
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)
    good = [m for m_n in matches if len(m_n) == 2 and m_n[0].distance < 0.75 * m_n[1].distance for m in (m_n[0],)]
    if len(good) < 10:
        return len(good), 0.0
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    if mask is None or H is None:
        return 0, 0.0
    inliers = int(mask.sum())
    if inliers < 10:
        return inliers, 0.0
    warped = cv2.warpPerspective(g1, H, (g2.shape[1], g2.shape[0]))
    nonzero = warped > 0
    if nonzero.sum() < 400:
        return inliers, 0.0
    a = warped[nonzero].astype(np.float64)
    b = g2[nonzero].astype(np.float64)
    a -= a.mean(); b -= b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    ncc = float((a * b).sum() / denom) if denom > 1e-8 else 0.0
    return inliers, ncc


def extract_and_audit_riceleafbd() -> List[Dict[str, Any]]:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf_outer:
        inner_bytes = zf_outer.read(zf_outer.namelist()[0])

    records: List[Dict[str, Any]] = []
    corrupt_files: List[str] = []
    exifs_camera = Counter()
    gps_count = 0
    studio_suspect = 0
    dims = Counter()
    modes = Counter()

    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir():
                continue
            parts = info.filename.split("/")
            if len(parts) < 3 or parts[1] not in FOLDER_TO_CANONICAL:
                continue
            orig_cls = parts[1]
            canon_cls = FOLDER_TO_CANONICAL[orig_cls]
            fname = parts[-1]
            raw = zf.read(info.filename)
            sha = hashlib.sha256(raw).hexdigest().upper()

            dst = EXTRACT_DIR / canon_cls / fname
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or dst.stat().st_size != len(raw):
                dst.write_bytes(raw)

            try:
                with Image.open(io.BytesIO(raw)) as im_v:
                    im_v.verify()
                with Image.open(io.BytesIO(raw)) as im:
                    ex = im.getexif()
                    cam = ""
                    has_gps = False
                    if ex:
                        for tag_id, val in ex.items():
                            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
                            if tag in {"Model", "Make"}:
                                cam = (cam + " " + str(val)).strip()
                            if tag == "GPSInfo":
                                has_gps = True
                    if cam:
                        exifs_camera[cam] += 1
                    if has_gps:
                        gps_count += 1
                    rgb_im = ImageOps.exif_transpose(im).convert("RGB")
                    w, h = rgb_im.size
                    dims[f"{w}x{h}"] += 1
                    modes[im.mode] += 1
                    small = rgb_im.resize((128, 128), Image.Resampling.BILINEAR)
                    arr = np.asarray(small, dtype=np.uint8)
                    # Check white-paper studio framing proxy (>35% near-white bright neutral)
                    bright_neutral = (arr[:, :, 0] > 205) & (arr[:, :, 1] > 205) & (arr[:, :, 2] > 205) & (
                        np.abs(arr[:, :, 0].astype(int) - arr[:, :, 2].astype(int)) < 18
                    )
                    bright_frac = float(bright_neutral.mean())
                    if bright_frac > 0.35:
                        studio_suspect += 1
                    d4 = compute_d4_phashes(np.asarray(rgb_im, dtype=np.uint8))
            except Exception as ex:
                corrupt_files.append(f"{info.filename}: {ex}")
                continue

            records.append(
                {
                    "id": f"RLBD-{len(records)+1:04d}",
                    "orig_class": orig_cls,
                    "canonical_class": canon_cls,
                    "rel_path": f"{canon_cls}/{fname}",
                    "abs_path": str(dst),
                    "sha256": sha,
                    "width": w,
                    "height": h,
                    "camera": cam,
                    "has_gps": has_gps,
                    "bright_neutral_frac": round(bright_frac, 4),
                    "phash0": d4[0],
                    "d4_phashes": d4,
                }
            )

    print(
        f"RiceLeafBD parsed={len(records)} | corrupt={len(corrupt_files)} | "
        f"studio_gt35={studio_suspect} | gps={gps_count} | cameras={dict(exifs_camera.most_common(5))} | "
        f"modes={dict(modes)} | top_dims={dict(dims.most_common(5))}",
        flush=True,
    )
    return records


def build_ref_hashes() -> Tuple[Dict[str, List[str]], Dict[str, Tuple[int, List[int], Path]]]:
    """Load exact SHA-256 index across all 5 audit benchmarks + pHash index (keeping PD test sealed)."""
    sha_refs: Dict[str, List[str]] = defaultdict(list)
    phash_refs: Dict[str, Tuple[int, List[int], Path]] = {}

    # 1. Paddy Doctor (manifest SHA across 4883, ONLY open 4127 train+val files)
    with open(PD_MANIFEST, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sha_refs[r["sha256"].upper()].append(f"PD:{r['new_split']}:{r['image_id']}")
            if r["new_split"] in {"train", "validation"}:
                p = PD_RAW_ROOT / r["rel_path"]
                with Image.open(p) as im:
                    arr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
                d4 = compute_d4_phashes(arr)
                phash_refs[f"PD:{r['new_split']}:{r['image_id']}"] = (d4[0], d4, p)

    # 2. Sethy et al. (5932 SHA-256 + 683 canonical paths)
    with open(SETHY_INV, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sha = r["sha256"].upper()
            sha_refs[sha].append(f"Sethy:{r['rel_path']}")
    for p in SETHY_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"))
            d4 = compute_d4_phashes(arr)
            phash_refs[f"Sethy:{p.parent.name}/{p.name}"] = (d4[0], d4, p)

    # 3. Mendeley Stage 3 + Stage 6A
    for p in MENDELEY_S3_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest().upper()
            sha_refs[sha].append(f"MendeleyS3:{p.relative_to(MENDELEY_S3_ROOT)}")
            with Image.open(io.BytesIO(raw)) as im:
                arr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            d4 = compute_d4_phashes(arr)
            phash_refs[f"MendeleyS3:{p.relative_to(MENDELEY_S3_ROOT)}"] = (d4[0], d4, p)

    # 4. ICAR Rice_V1_Clean
    for p in ICAR_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest().upper()
            sha_refs[sha].append(f"ICAR:{p.relative_to(ICAR_ROOT)}")
            with Image.open(io.BytesIO(raw)) as im:
                arr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            d4 = compute_d4_phashes(arr)
            phash_refs[f"ICAR:{p.relative_to(ICAR_ROOT)}"] = (d4[0], d4, p)

    # 5. Project-AgML (549)
    for p in AGML_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest().upper()
            sha_refs[sha].append(f"AgML:{p.relative_to(AGML_ROOT)}")
            with Image.open(io.BytesIO(raw)) as im:
                arr = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            d4 = compute_d4_phashes(arr)
            phash_refs[f"AgML:{p.relative_to(AGML_ROOT)}"] = (d4[0], d4, p)

    return sha_refs, phash_refs


def main() -> None:
    print("Stage 5.2C Step 1: Auditing RiceLeafBD...", flush=True)
    records = extract_and_audit_riceleafbd()

    # Intra-dataset exact SHA-256 deduplication
    by_sha: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_sha[r["sha256"]].append(r)
    sha_dup_groups = {s: [x["rel_path"] for x in grp] for s, grp in by_sha.items() if len(grp) > 1}
    sha_unique = [grp[0] for grp in by_sha.values()]
    print(f"RiceLeafBD raw={len(records)} | exact SHA unique={len(sha_unique)} | dup groups={len(sha_dup_groups)}", flush=True)

    # Intra-dataset D4 pHash + SIFT clustering on unique files
    n = len(sha_unique)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    ph0_arr = np.array([r["phash0"] for r in sha_unique], dtype=np.uint64)
    d4_list = [r["d4_phashes"] for r in sha_unique]
    intra_candidates = []
    for i in range(n):
        hi_d4 = d4_list[i]
        for j in range(i + 1, n):
            dist = min((sha_unique[j]["phash0"] ^ hb).bit_count() for hb in hi_d4)
            if dist <= 8:
                intra_candidates.append((i, j, dist))

    print(f"Intra-RiceLeafBD D4 pHash <= 8 candidate pairs: {len(intra_candidates)}. Running SIFT verification...", flush=True)
    sift_links = 0
    for i, j, dist in intra_candidates:
        inl, ncc = sift_verify(Path(sha_unique[i]["abs_path"]), Path(sha_unique[j]["abs_path"]))
        if dist <= 4 or (inl >= 12 and ncc >= 0.40) or inl >= 16:
            union(i, j)
            sift_links += 1

    fam_map: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for idx, r in enumerate(sha_unique):
        fam_map[find(idx)].append(r)

    class_raw = Counter(r["canonical_class"] for r in records)
    class_sha_uniq = Counter(r["canonical_class"] for r in sha_unique)
    class_fam_cnt = Counter()
    cross_class_fams = 0
    for grp in fam_map.values():
        clss = {x["canonical_class"] for x in grp}
        if len(clss) > 1:
            cross_class_fams += 1
        for c in clss:
            class_fam_cnt[c] += 1

    print(f"RiceLeafBD families={len(fam_map)} (sift_links={sift_links}, cross_class={cross_class_fams})", flush=True)
    print("By class raw:", dict(class_raw), "| sha_unique:", dict(class_sha_uniq), "| fam:", dict(class_fam_cnt), flush=True)

    # Cross-dataset leakage audit against PD, Sethy, Mendeley, ICAR, AgML
    print("Building reference hash/pHash index (PD train+val + Sethy + Mendeley + ICAR + AgML)...", flush=True)
    sha_refs, phash_refs = build_ref_hashes()

    cross_sha_hits = []
    for r in sha_unique:
        if r["sha256"] in sha_refs:
            cross_sha_hits.append({"rlbd": r["rel_path"], "matches": sha_refs[r["sha256"]]})

    ref_items = list(phash_refs.items())
    cross_phash_candidates = []
    for r in sha_unique:
        for ref_id, (r_ph0, r_d4, r_path) in ref_items:
            d = min((r["phash0"] ^ hb).bit_count() for hb in r_d4)
            if d <= 6:
                cross_phash_candidates.append((r, ref_id, r_path, d))

    print(f"Cross-dataset exact SHA hits={len(cross_sha_hits)} | D4 pHash<=6 candidates={len(cross_phash_candidates)}", flush=True)
    cross_sift_confirmed = []
    for r, ref_id, r_path, d in cross_phash_candidates:
        inl, ncc = sift_verify(Path(r["abs_path"]), r_path)
        if d <= 2 or (inl >= 12 and ncc >= 0.40) or inl >= 16:
            cross_sift_confirmed.append(
                {"rlbd": r["rel_path"], "ref": ref_id, "d4": d, "inliers": inl, "ncc": round(ncc, 4)}
            )

    summary = {
        "dataset": "RiceLeafBD (10.17632/kx9rx8p2mz.1)",
        "raw_target_count": len(records),
        "exact_sha_unique_count": len(sha_unique),
        "intra_sha_dup_groups": len(sha_dup_groups),
        "reconstructed_families": len(fam_map),
        "sift_links": sift_links,
        "cross_class_families": cross_class_fams,
        "counts_raw_by_class": dict(class_raw),
        "counts_sha_unique_by_class": dict(class_sha_uniq),
        "counts_families_by_class": dict(class_fam_cnt),
        "cross_dataset_exact_sha_hits": cross_sha_hits,
        "cross_dataset_phash_le6_count": len(cross_phash_candidates),
        "cross_dataset_sift_confirmed": cross_sift_confirmed,
    }
    (OUT_DIR / "riceleafbd_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write RiceLeafBD manifest CSV
    with open(OUT_DIR / "riceleafbd_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "canonical_class", "orig_class", "rel_path", "sha256", "width", "height", "camera", "has_gps", "bright_neutral_frac", "family_id"])
        fam_lookup = {}
        for f_idx, (root_idx, grp) in enumerate(sorted(fam_map.items()), start=1):
            fid = f"RLBD-FAM-{f_idx:04d}"
            for x in grp:
                fam_lookup[x["id"]] = fid
        for r in sha_unique:
            w.writerow([r["id"], r["canonical_class"], r["orig_class"], r["rel_path"], r["sha256"], r["width"], r["height"], r["camera"], r["has_gps"], r["bright_neutral_frac"], fam_lookup[r["id"]]])

    print("DONE RiceLeafBD audit:", json.dumps({
        "raw": len(records),
        "sha_unique": len(sha_unique),
        "families": len(fam_map),
        "cross_sha_hits": len(cross_sha_hits),
        "cross_sift_confirmed": len(cross_sift_confirmed),
    }), flush=True)


if __name__ == "__main__":
    main()
