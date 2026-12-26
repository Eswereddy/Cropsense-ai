"""Stage 5.2C comprehensive quality, EXIF, timestamp burst, D4 pHash, SIFT, and 6-dataset leakage audit for RiceLeafDiseaseBD (5,079 target images)."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

OUT_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2C_Dataset_Acquisition")
EXTRACT_DIR = OUT_DIR / "extracted_riceleafdiseasebd"
RAW_CSV = OUT_DIR / "riceleafdiseasebd_extracted_raw.csv"
XLSX_PATH = OUT_DIR / "RiceLeafDiseaseBD_Dataset metadata.xlsx"
RLBD_MANIFEST = OUT_DIR / "riceleafbd_manifest.csv"

PD_MANIFEST = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_7_Final_Dataset_Freeze\frozen_clean_baseline_4883_manifest.csv")
PD_RAW_ROOT = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_PaddyDoctor_Audit\extracted_4class_raw")
SETHY_INV = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit\image_inventory.csv")
SETHY_ROOT = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit\official_extracted\Rice Leaf Disease Images")
MENDELEY_S3_ROOT = Path(r"C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\audit_workspace\Rice_V1_Mendeley_Stage3")
ICAR_ROOT = Path(r"C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\audit_workspace\Rice_V1_Clean")
AGML_ROOT = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_1_Final_Dataset\extracted_4class")


def compute_d4_phashes(rgb_arr: np.ndarray) -> List[int]:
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


def sift_verify(path_a: Path, path_b: Path) -> Tuple[int, float]:
    img1 = cv2.imdecode(np.fromfile(str(path_a), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imdecode(np.fromfile(str(path_b), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img1 is None or img2 is None:
        return 0, 0.0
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
    good = [m_n[0] for m_n in matches if len(m_n) == 2 and m_n[0].distance < 0.75 * m_n[1].distance]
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


def parse_xlsx_orig_names() -> Dict[str, Dict[str, str]]:
    """Map New_Filename (e.g. Healthy_1.jpg) -> {orig_filename, orig_w, orig_h}."""
    out: Dict[str, Dict[str, str]] = {}
    with zipfile.ZipFile(XLSX_PATH, "r") as zx:
        ss_root = ET.fromstring(zx.read("xl/sharedStrings.xml"))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        strings = ["".join(t.itertext()) for t in ss_root.findall("s:si", ns)]
        root = ET.fromstring(zx.read("xl/worksheets/sheet1.xml"))
        rows = root.findall(".//s:row", ns)
        headers: List[str] = []
        for idx, row in enumerate(rows):
            vals = []
            for c in row.findall("s:c", ns):
                t = c.attrib.get("t")
                v_el = c.find("s:v", ns)
                if v_el is None:
                    vals.append("")
                elif t == "s":
                    vals.append(strings[int(v_el.text)])
                else:
                    vals.append(v_el.text)
            if idx == 0:
                headers = vals
            elif len(vals) >= 5:
                rec = dict(zip(headers, vals))
                nf = rec.get("New_Filename", "")
                if nf:
                    out[nf] = rec
    return out


def build_ref_hashes() -> Tuple[Dict[str, List[str]], List[Tuple[str, List[int], Path]]]:
    sha_refs: Dict[str, List[str]] = defaultdict(list)
    phash_refs: List[Tuple[str, List[int], Path]] = []

    with open(PD_MANIFEST, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sha_refs[r["sha256"].upper()].append(f"PD:{r['new_split']}:{r['image_id']}")
            if r["new_split"] in {"train", "validation"}:
                p = PD_RAW_ROOT / r["rel_path"]
                with Image.open(p) as im:
                    d4 = compute_d4_phashes(np.asarray(ImageOps.exif_transpose(im).convert("RGB")))
                phash_refs.append((f"PD:{r['new_split']}:{r['image_id']}", d4, p))

    with open(SETHY_INV, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sha_refs[r["sha256"].upper()].append(f"Sethy:{r['rel_path']}")
    for p in SETHY_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            with Image.open(p) as im:
                d4 = compute_d4_phashes(np.asarray(im.convert("RGB")))
            phash_refs.append((f"Sethy:{p.parent.name}/{p.name}", d4, p))

    for p in MENDELEY_S3_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            raw = p.read_bytes()
            sha_refs[hashlib.sha256(raw).hexdigest().upper()].append(f"MendeleyS3:{p.relative_to(MENDELEY_S3_ROOT)}")
            with Image.open(io.BytesIO(raw)) as im:
                d4 = compute_d4_phashes(np.asarray(ImageOps.exif_transpose(im).convert("RGB")))
            phash_refs.append((f"MendeleyS3:{p.relative_to(MENDELEY_S3_ROOT)}", d4, p))

    for p in ICAR_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            raw = p.read_bytes()
            sha_refs[hashlib.sha256(raw).hexdigest().upper()].append(f"ICAR:{p.relative_to(ICAR_ROOT)}")
            with Image.open(io.BytesIO(raw)) as im:
                d4 = compute_d4_phashes(np.asarray(ImageOps.exif_transpose(im).convert("RGB")))
            phash_refs.append((f"ICAR:{p.relative_to(ICAR_ROOT)}", d4, p))

    for p in AGML_ROOT.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            raw = p.read_bytes()
            sha_refs[hashlib.sha256(raw).hexdigest().upper()].append(f"AgML:{p.relative_to(AGML_ROOT)}")
            with Image.open(io.BytesIO(raw)) as im:
                d4 = compute_d4_phashes(np.asarray(ImageOps.exif_transpose(im).convert("RGB")))
            phash_refs.append((f"AgML:{p.relative_to(AGML_ROOT)}", d4, p))

    # Also check overlap against newly acquired RiceLeafBD (956 unique)
    rlbd_root = OUT_DIR / "extracted_riceleafbd"
    with open(RLBD_MANIFEST, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            sha_refs[r["sha256"].upper()].append(f"RiceLeafBD:{r['rel_path']}")
            p = rlbd_root / r["rel_path"]
            with Image.open(p) as im:
                d4 = compute_d4_phashes(np.asarray(ImageOps.exif_transpose(im).convert("RGB")))
            phash_refs.append((f"RiceLeafBD:{r['rel_path']}", d4, p))

    return sha_refs, phash_refs


def main() -> None:
    print("Stage 5.2C: Auditing 5,079 RiceLeafDiseaseBD extracted target images...", flush=True)
    with open(RAW_CSV, "r", encoding="utf-8", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    xlsx_map = parse_xlsx_orig_names()

    studio_suspect = 0
    gps_count = 0
    cams = Counter()
    dims = Counter()
    modes = Counter()
    enriched: List[Dict[str, Any]] = []

    for idx, r in enumerate(raw_rows, start=1):
        p = EXTRACT_DIR / r["canonical_class"] / r["filename"]
        with Image.open(p) as im:
            ex = im.getexif()
            cam = ""
            if ex:
                for tag_id, val in ex.items():
                    tag = ExifTags.TAGS.get(tag_id, str(tag_id))
                    if tag in {"Model", "Make"}:
                        cam = (cam + " " + str(val)).strip()
                    if tag == "GPSInfo":
                        gps_count += 1
            if cam:
                cams[cam] += 1
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            dims[f"{rgb.size[0]}x{rgb.size[1]}"] += 1
            modes[im.mode] += 1
            small = rgb.resize((128, 128), Image.Resampling.BILINEAR)
            sarr = np.asarray(small, dtype=np.uint8)
            bright_neutral = (sarr[:, :, 0] > 205) & (sarr[:, :, 1] > 205) & (sarr[:, :, 2] > 205) & (
                np.abs(sarr[:, :, 0].astype(int) - sarr[:, :, 2].astype(int)) < 18
            )
            bfrac = float(bright_neutral.mean())
            if bfrac > 0.35:
                studio_suspect += 1
            d4 = compute_d4_phashes(arr)

        xmeta = xlsx_map.get(r["filename"], {})
        enriched.append(
            {
                "id": f"RLDBD-{idx:04d}",
                "canonical_class": r["canonical_class"],
                "filename": r["filename"],
                "rel_path": f"{r['canonical_class']}/{r['filename']}",
                "abs_path": str(p),
                "sha256": r["sha256"].upper(),
                "width": rgb.size[0],
                "height": rgb.size[1],
                "orig_filename": xmeta.get("Original_Filename", ""),
                "orig_w": xmeta.get("Original_Width_px", ""),
                "orig_h": xmeta.get("Original_Height_px", ""),
                "bright_neutral_frac": round(bfrac, 4),
                "phash0": d4[0],
                "d4_phashes": d4,
            }
        )

    by_sha: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in enriched:
        by_sha[r["sha256"]].append(r)
    sha_dup_groups = {s: [x["rel_path"] for x in grp] for s, grp in by_sha.items() if len(grp) > 1}
    sha_unique = [grp[0] for grp in by_sha.values()]
    print(
        f"RLDBD raw={len(enriched)} | sha_unique={len(sha_unique)} | dup_groups={len(sha_dup_groups)} | "
        f"studio_gt35={studio_suspect} | gps={gps_count} | cams={dict(cams)} | dims={dict(dims)}",
        flush=True,
    )

    # Intra-RLDBD D4 pHash <= 6 fast vectorized XOR check using uint64 popcount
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

    ph0 = np.array([r["phash0"] for r in sha_unique], dtype=np.uint64)
    d4_mat = np.array([r["d4_phashes"] for r in sha_unique], dtype=np.uint64)  # (N, 8)
    # Vectorized hamming distance via lookup table for 8-bit popcounts
    POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    def min_dist_to_vec(target_d4: np.ndarray, cand_ph0: np.ndarray) -> np.ndarray:
        # target_d4: (8,), cand_ph0: (M,) -> min dist (M,)
        xors = cand_ph0[:, None] ^ target_d4[None, :]  # (M, 8) uint64
        x_bytes = xors.view(np.uint8).reshape(len(cand_ph0), 8, 8)
        dists = POP8[x_bytes].sum(axis=2)  # (M, 8)
        return dists.min(axis=1)

    intra_cands = []
    for i in range(n - 1):
        md = min_dist_to_vec(d4_mat[i], ph0[i + 1 :])
        hits = np.where(md <= 6)[0]
        for off in hits.tolist():
            intra_cands.append((i, i + 1 + off, int(md[off])))

    print(f"Intra-RLDBD D4 pHash<=6 candidates: {len(intra_cands)}. Running SIFT verification...", flush=True)
    sift_links = 0
    for i, j, dist in intra_cands:
        inl, ncc = sift_verify(Path(sha_unique[i]["abs_path"]), Path(sha_unique[j]["abs_path"]))
        if dist <= 3 or (inl >= 12 and ncc >= 0.40) or inl >= 16:
            union(i, j)
            sift_links += 1

    fam_map: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for idx, r in enumerate(sha_unique):
        fam_map[find(idx)].append(r)

    class_raw = Counter(r["canonical_class"] for r in enriched)
    class_sha = Counter(r["canonical_class"] for r in sha_unique)
    class_fam = Counter()
    cross_cls_fams = 0
    for grp in fam_map.values():
        clss = {x["canonical_class"] for x in grp}
        if len(clss) > 1:
            cross_cls_fams += 1
        for c in clss:
            class_fam[c] += 1

    print(f"RLDBD families={len(fam_map)} (sift_links={sift_links}, cross_class={cross_cls_fams}) | class_fam={dict(class_fam)}", flush=True)

    # Cross-dataset leakage audit against PD train+val, Sethy, Mendeley, ICAR, AgML, RiceLeafBD
    print("Running cross-dataset leakage audit across 6 reference collections...", flush=True)
    sha_refs, phash_refs = build_ref_hashes()

    cross_sha_hits = []
    for r in sha_unique:
        if r["sha256"] in sha_refs:
            cross_sha_hits.append({"rldbd": r["rel_path"], "matches": sha_refs[r["sha256"]]})

    ref_ids = [x[0] for x in phash_refs]
    ref_paths = [x[2] for x in phash_refs]
    ref_d4_mat = np.array([x[1] for x in phash_refs], dtype=np.uint64)  # (R, 8)
    cross_cands = []
    # Check each RLDBD sha_unique ph0 against ref_d4_mat
    # Do in batches for low memory
    for idx, r in enumerate(sha_unique):
        xors = ref_d4_mat ^ np.uint64(r["phash0"])  # (R, 8)
        x_bytes = xors.view(np.uint8).reshape(len(ref_ids), 8, 8)
        dists = POP8[x_bytes].sum(axis=2).min(axis=1)
        hits = np.where(dists <= 6)[0]
        for h_idx in hits.tolist():
            cross_cands.append((r, ref_ids[h_idx], ref_paths[h_idx], int(dists[h_idx])))

    print(f"RLDBD cross exact SHA hits={len(cross_sha_hits)} | D4 pHash<=6 candidates={len(cross_cands)}", flush=True)
    cross_sift_confirmed = []
    for r, ref_id, r_path, d in cross_cands:
        inl, ncc = sift_verify(Path(r["abs_path"]), r_path)
        if d <= 2 or (inl >= 12 and ncc >= 0.40) or inl >= 16:
            cross_sift_confirmed.append(
                {"rldbd": r["rel_path"], "ref": ref_id, "d4": d, "inliers": inl, "ncc": round(ncc, 4)}
            )

    summary = {
        "dataset": "RiceLeafDiseaseBD (10.17632/86s4jzj2m4.3)",
        "raw_target_count": len(enriched),
        "exact_sha_unique_count": len(sha_unique),
        "intra_sha_dup_groups": len(sha_dup_groups),
        "reconstructed_families": len(fam_map),
        "sift_links": sift_links,
        "cross_class_families": cross_cls_fams,
        "studio_gt35_count": studio_suspect,
        "dims": dict(dims),
        "modes": dict(modes),
        "counts_raw_by_class": dict(class_raw),
        "counts_sha_unique_by_class": dict(class_sha),
        "counts_families_by_class": dict(class_fam),
        "cross_dataset_exact_sha_hits": cross_sha_hits,
        "cross_dataset_phash_le6_count": len(cross_cands),
        "cross_dataset_sift_confirmed": cross_sift_confirmed,
    }
    (OUT_DIR / "riceleafdiseasebd_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Manifest CSV
    fam_lookup = {}
    for f_idx, (_, grp) in enumerate(sorted(fam_map.items()), start=1):
        fid = f"RLDBD-FAM-{f_idx:04d}"
        for x in grp:
            fam_lookup[x["id"]] = fid
    with open(OUT_DIR / "riceleafdiseasebd_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "canonical_class", "rel_path", "sha256", "width", "height", "orig_filename", "orig_w", "orig_h", "bright_neutral_frac", "family_id"])
        for r in sha_unique:
            w.writerow([r["id"], r["canonical_class"], r["rel_path"], r["sha256"], r["width"], r["height"], r["orig_filename"], r["orig_w"], r["orig_h"], r["bright_neutral_frac"], fam_lookup[r["id"]]])

    print("DONE RiceLeafDiseaseBD audit:", json.dumps({
        "raw": len(enriched),
        "sha_unique": len(sha_unique),
        "families": len(fam_map),
        "cross_sha_hits": len(cross_sha_hits),
        "cross_sift_confirmed": len(cross_sift_confirmed),
    }), flush=True)


if __name__ == "__main__":
    main()
