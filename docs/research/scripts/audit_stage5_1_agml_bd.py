import hashlib
import io
import json
import math
import pathlib
import random
from collections import Counter, defaultdict

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps, ExifTags

S51_DIR = pathlib.Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_1_Final_Dataset")
PARQUET = S51_DIR / "raw_parquet" / "train-00000-of-00001.parquet"
EXT_DIR = S51_DIR / "extracted_4class"
EVID_DIR = S51_DIR / "visual_evidence"
EXT_DIR.mkdir(parents=True, exist_ok=True)
EVID_DIR.mkdir(parents=True, exist_ok=True)

# Label mapping from AgML card
LABEL_NAMES = {
    0: ("bacterial_leaf_blight", "bacterial_leaf_blight"),
    1: ("brown_spot", "brown_spot"),
    2: ("healthy", "normal"),
    3: ("leaf_blast", "blast"),
    4: ("leaf_scald", None),
    5: ("narrow_brown_spot", None),
}

# External / reference datasets to check zero leakage against
S48_EXT_MANIFEST = pathlib.Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_8_External_Dataset_Preparation\frozen_external_manifest.csv")
S47_DIR = pathlib.Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit\official_extracted\Rice Leaf Disease Images")
M3_DIR = pathlib.Path(r"C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\audit_workspace\Rice_V1_Mendeley_Stage3")
PD_MANIFEST = pathlib.Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_7_Final_Dataset_Freeze\frozen_clean_baseline_4883_manifest.csv")


def compute_d4(rgb: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sm = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    vs = [sm, np.rot90(sm, 1), np.rot90(sm, 2), np.rot90(sm, 3)]
    fl = np.fliplr(sm)
    vs += [fl, np.rot90(fl, 1), np.rot90(fl, 2), np.rot90(fl, 3)]
    out = []
    for v in vs:
        low = cv2.dct(v)[:8, :8].flatten()
        med = np.median(low[1:])
        val = np.uint64(0)
        for b in (low > med):
            val = (val << np.uint64(1)) | np.uint64(int(b))
        out.append(val)
    return np.array(out, dtype=np.uint64)


def popcount(a: np.ndarray) -> np.ndarray:
    lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return lut[a.view(np.uint8).reshape(a.shape + (8,))].sum(axis=-1, dtype=np.uint8)


def verify_pair_sift(p1, d1, g1, p2, d2, g2, bf):
    if len(d1) < 8 or len(d2) < 8:
        return 0, 0.0
    m12 = bf.knnMatch(d1, d2, k=2)
    good12 = {p[0].queryIdx: p[0].trainIdx for p in m12 if len(p) == 2 and p[0].distance < 0.75 * p[1].distance}
    if len(good12) < 4:
        return 0, 0.0
    m21 = bf.knnMatch(d2, d1, k=2)
    sym = [(p[0].trainIdx, p[0].queryIdx) for p in m21 if len(p) == 2 and p[0].distance < 0.75 * p[1].distance and good12.get(p[0].trainIdx, -1) == p[0].queryIdx]
    if len(sym) < 4:
        return 0, 0.0
    src = np.float32([p1[i] for i, _ in sym])
    dst = np.float32([p2[j] for _, j in sym])
    aff_M, aff_mk = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0, maxIters=500)
    aff_inl = int(aff_mk.sum()) if aff_mk is not None else 0
    hom_H, hom_mk = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0, maxIters=500)
    hom_inl = int(hom_mk.sum()) if hom_mk is not None else 0
    best_inl = max(aff_inl, hom_inl)
    ncc = 0.0
    h2, w2 = g2.shape[:2]

    def calc_ncc(wg, rg, mv):
        idx = mv > 0
        if idx.sum() < 400:
            return 0.0
        v1 = wg[idx].astype(np.float32)
        v2 = rg[idx].astype(np.float32)
        if v1.std() < 1e-4 or v2.std() < 1e-4:
            return 0.0
        return float(np.mean((v1 - v1.mean()) * (v2 - v2.mean())) / (v1.std() * v2.std()))

    if aff_M is not None and aff_inl >= 6:
        sc = math.hypot(aff_M[0, 0], aff_M[0, 1])
        if 0.25 <= sc <= 4.0:
            w1 = cv2.warpAffine(g1, aff_M, (w2, h2), flags=cv2.INTER_LINEAR, borderValue=0)
            m1 = cv2.warpAffine(np.ones_like(g1, dtype=np.uint8) * 255, aff_M, (w2, h2), flags=cv2.INTER_NEAREST, borderValue=0)
            ncc = max(ncc, calc_ncc(w1, g2, m1))
    if hom_H is not None and hom_inl >= 10 and ncc < 0.45:
        try:
            w1h = cv2.warpPerspective(g1, hom_H, (w2, h2), flags=cv2.INTER_LINEAR, borderValue=0)
            m1h = cv2.warpPerspective(np.ones_like(g1, dtype=np.uint8) * 255, hom_H, (w2, h2), flags=cv2.INTER_NEAREST, borderValue=0)
            if (m1h > 0).sum() >= 0.05 * w2 * h2:
                ncc = max(ncc, calc_ncc(w1h, g2, m1h))
        except cv2.error:
            pass
    return best_inl, round(ncc, 4)


def main():
    df_pq = pd.read_parquet(PARQUET)
    print("Total parquet rows:", len(df_pq), "Label dist:", df_pq["label"].value_counts().sort_index().to_dict())

    records = []
    sha_to_grp = {}
    grp_seq = 0
    excluded_non_target = 0

    for idx, row in df_pq.iterrows():
        orig_cls, canon_cls = LABEL_NAMES[int(row["label"])]
        if canon_cls is None:
            excluded_non_target += 1
            continue
        img_dict = row["image"]
        raw_bytes = img_dict["bytes"]
        sha = hashlib.sha256(raw_bytes).hexdigest().upper()
        if sha not in sha_to_grp:
            grp_seq += 1
            sha_to_grp[sha] = f"AGML-SHA-{grp_seq:04d}"
            is_canon = True
        else:
            is_canon = False

        cls_dir = EXT_DIR / canon_cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        fname = pathlib.Path(img_dict.get("path") or f"{canon_cls}_{idx:04d}.jpg").name
        out_path = cls_dir / f"{idx:04d}_{fname}"
        if not out_path.exists():
            out_path.write_bytes(raw_bytes)

        decode_ok = True
        mode = ""
        w = h = 0
        bright_neutral = 0.0
        camera = ""
        gps = False
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.verify()
            with Image.open(io.BytesIO(raw_bytes)) as im:
                mode = im.mode
                ex = im.getexif()
                if ex:
                    for k, v in ex.items():
                        t = ExifTags.TAGS.get(k, str(k))
                        if t == "Model":
                            camera = str(v)
                        elif t == "GPSInfo":
                            gps = True
                rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
                h, w = rgb.shape[:2]
                sm = cv2.resize(rgb, (128, 128))
                mn, mx = sm.min(axis=2), sm.max(axis=2)
                bright_neutral = float(((mn > 170) & ((mx - mn) < 35)).mean())
        except Exception:
            decode_ok = False
            rgb = None

        d4 = compute_d4(rgb) if decode_ok else np.zeros(8, dtype=np.uint64)
        records.append({
            "image_id": f"BD25-{idx:04d}",
            "canonical_class": canon_cls,
            "original_class": orig_cls,
            "rel_path": out_path.relative_to(S51_DIR).as_posix(),
            "abs_path": str(out_path),
            "size_bytes": len(raw_bytes),
            "sha256": sha,
            "sha256_group_id": sha_to_grp[sha],
            "is_sha256_canonical": is_canon,
            "decode_ok": decode_ok,
            "mode": mode,
            "width": w,
            "height": h,
            "aspect_ratio": round(w / max(1, h), 4),
            "bright_neutral_frac": round(bright_neutral, 4),
            "camera_model": camera or "NONE",
            "gps": gps,
            "d4": d4,
            "rgb": rgb,
        })

    n_raw = len(records)
    uniq = [r for r in records if r["is_sha256_canonical"] and r["decode_ok"]]
    print(f"Target 4-class raw={n_raw}, excluded_non_target={excluded_non_target}, unique_sha256={len(uniq)}, corrupt={sum(not r['decode_ok'] for r in records)}")

    # Extract SIFT-800 on canonical unique images
    sift = cv2.SIFT_create(nfeatures=800)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    u_pts, u_desc, u_grays = [], [], []
    for r in uniq:
        g = cv2.cvtColor(r["rgb"], cv2.COLOR_RGB2GRAY)
        if max(g.shape) > 800:
            sc = 800.0 / max(g.shape)
            g = cv2.resize(g, (int(g.shape[1] * sc), int(g.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        u_grays.append(g)
        kp, des = sift.detectAndCompute(g, None)
        u_pts.append(np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32))
        u_desc.append(des.astype(np.float32) if des is not None else np.zeros((0, 128), np.float32))

    # Build BoVW K=256 + D4<=14 candidate discovery
    rng = np.random.default_rng(42)
    samp = np.vstack([d[rng.choice(len(d), min(30, len(d)), replace=False)] for d in u_desc if len(d) > 0]).astype(np.float32)
    samp /= (np.linalg.norm(samp, axis=1, keepdims=True) + 1e-8)
    K = 256
    _, _, ctrs = cv2.kmeans(samp, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 1, cv2.KMEANS_PP_CENTERS)
    ctrs /= (np.linalg.norm(ctrs, axis=1, keepdims=True) + 1e-8)
    hist = np.zeros((len(uniq), K), dtype=np.float32)
    for i, d in enumerate(u_desc):
        if len(d) == 0:
            continue
        dn = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
        np.add.at(hist[i], np.argmax(dn @ ctrs.T, axis=1), 1.0)
    idf = np.log((len(uniq) + 1.0) / ((hist > 0).sum(axis=0) + 1.0)) + 1.0
    tfidf = hist * idf
    tfidf /= (np.linalg.norm(tfidf, axis=1, keepdims=True) + 1e-8)
    sim = tfidf @ tfidf.T
    np.fill_diagonal(sim, -1.0)

    d4_mat = np.stack([r["d4"] for r in uniq], axis=0)
    d4_0 = d4_mat[:, 0]
    cand = {}
    xor_all = d4_0[:, None, None] ^ d4_mat[None, :, :]
    dist_all = popcount(xor_all).min(axis=2)
    rs, cs = np.where(dist_all <= 14)
    for r_i, c_i in zip(rs, cs):
        if r_i < c_i:
            cand[(int(r_i), int(c_i))] = int(dist_all[r_i, c_i])
    for i in range(len(uniq)):
        top10 = np.argpartition(sim[i], -10)[-10:]
        for j in top10:
            if sim[i, j] >= 0.20:
                a, b = (i, int(j)) if i < j else (int(j), i)
                if (a, b) not in cand:
                    cand[(a, b)] = int(dist_all[a, b])

    print(f"Within-dataset candidates to SIFT verify: {len(cand)}")
    uf = list(range(len(uniq)))
    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            uf[rb] = ra

    linked = []
    cross_class_hits = []
    for (i, j), dval in sorted(cand.items()):
        inl, ncc = verify_pair_sift(u_pts[i], u_desc[i], u_grays[i], u_pts[j], u_desc[j], u_grays[j], bf)
        is_link = (inl >= 20 and ncc >= 0.45) or (inl >= 14 and ncc >= 0.35) or (dval <= 8 and inl >= 12 and ncc >= 0.45)
        if is_link:
            union(i, j)
            linked.append((uniq[i]["image_id"], uniq[j]["image_id"], uniq[i]["canonical_class"], uniq[j]["canonical_class"], dval, inl, ncc))
            if uniq[i]["canonical_class"] != uniq[j]["canonical_class"]:
                cross_class_hits.append((uniq[i]["image_id"], uniq[j]["image_id"], inl, ncc))

    comps = defaultdict(list)
    for i in range(len(uniq)):
        comps[find(i)].append(i)
    comp_list = sorted(comps.values(), key=lambda m: (uniq[m[0]]["canonical_class"], -len(m), uniq[m[0]]["image_id"]))
    sha_to_fam = {}
    for fi, m in enumerate(comp_list, 1):
        fid = f"BD25-FAM-{fi:04d}"
        for ui in m:
            sha_to_fam[uniq[ui]["sha256_group_id"]] = fid
    for r in records:
        r["sift_family_id"] = sha_to_fam[r["sha256_group_id"]]
    for r in uniq:
        r["sift_family_id"] = sha_to_fam[r["sha256_group_id"]]

    print(f"Within-dataset SIFT: linked={len(linked)}, families={len(comp_list)}, cross_class_links={len(cross_class_hits)}, max_fam_size={max(len(m) for m in comp_list)}")

    # Check leakage against Stage 4.8 frozen_external_manifest.csv (683 Sethy + 118 Stage 6A) + Paddy Doctor train+val (4127)!
    ext_df = pd.read_csv(S48_EXT_MANIFEST)
    ext_shas = set(ext_df["sha256"].str.upper())
    pd_df = pd.read_csv(PD_MANIFEST)
    pd_tv = pd_df[pd_df["new_split"].isin(["train", "validation"])]
    pd_shas = set(pd_tv["sha256"].str.upper())

    our_shas = {r["sha256"] for r in uniq}
    ext_sha_ov = len(our_shas & ext_shas)
    pd_sha_ov = len(our_shas & pd_shas)

    # Compute D4_0 for Stage 4.8 Track A + Track B (801 images) to verify D4 & SIFT against external benchmark
    ext_d4_0 = []
    ext_paths = []
    for er in ext_df.itertuples(index=False):
        p = (S47_DIR / er.rel_path) if er.eval_track.startswith("Track_A") else (M3_DIR / er.rel_path)
        ext_paths.append(p)
        with Image.open(p) as im:
            rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
        ext_d4_0.append(compute_d4(rgb)[0])
    ext_d4_0 = np.array(ext_d4_0, dtype=np.uint64)
    xor_ext = d4_mat[:, None, :] ^ ext_d4_0[None, :, None]
    dist_ext = popcount(xor_ext).min(axis=2)
    ei, ej = np.where(dist_ext <= 12)
    ext_sift_hits = []
    for a, b in zip(ei, ej):
        with Image.open(ext_paths[int(b)]) as im:
            eg = cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2GRAY)
        if max(eg.shape) > 800:
            sc = 800.0 / max(eg.shape)
            eg = cv2.resize(eg, (int(eg.shape[1] * sc), int(eg.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        ek, ed = sift.detectAndCompute(eg, None)
        ep = np.float32([k.pt for k in ek]) if ek else np.zeros((0, 2), np.float32)
        ed = ed.astype(np.float32) if ed is not None else np.zeros((0, 128), np.float32)
        inl, ncc = verify_pair_sift(u_pts[int(a)], u_desc[int(a)], u_grays[int(a)], ep, ed, eg, bf)
        if inl >= 14 and ncc >= 0.35:
            ext_sift_hits.append((uniq[int(a)]["image_id"], ext_df.iloc[int(b)]["ext_eval_id"], inl, ncc))

    # Build atomic family-grouped 70 / 15 / 15 stratified split (seed=42) on canonical unique images
    # (exact SHA duplicates excluded from splits so 0 dup leakage!)
    fam_info = {}
    for fi, m in enumerate(comp_list, 1):
        fid = uniq[m[0]]["sift_family_id"]
        cls = Counter(uniq[u]["canonical_class"] for u in m).most_common(1)[0][0]
        fam_info[fid] = {"class": cls, "members": m}

    rng_split = random.Random(42)
    fam_split = {}
    for cls in sorted({"bacterial_leaf_blight", "blast", "brown_spot", "normal"}):
        c_fams = sorted([fid for fid, info in fam_info.items() if info["class"] == cls], key=lambda f: (-len(fam_info[f]["members"]), f))
        # Shuffle within equal sizes deterministically, keep largest greedy balance
        rng_split.shuffle(c_fams)
        c_fams.sort(key=lambda f: -len(fam_info[f]["members"]))
        tot = sum(len(fam_info[f]["members"]) for f in c_fams)
        tgt = {"train": 0.70 * tot, "validation": 0.15 * tot, "test": 0.15 * tot}
        cur = {"train": 0, "validation": 0, "test": 0}
        for fid in c_fams:
            sz = len(fam_info[fid]["members"])
            # Normalized deficit
            sp = max(["train", "validation", "test"], key=lambda s: (tgt[s] - cur[s]) / max(1.0, tgt[s]))
            fam_split[fid] = sp
            cur[sp] += sz

    manifest_rows = []
    for r in uniq:
        manifest_rows.append({
            "image_id": r["image_id"],
            "canonical_class": r["canonical_class"],
            "original_class": r["original_class"],
            "rel_path": r["rel_path"],
            "size_bytes": r["size_bytes"],
            "sha256": r["sha256"],
            "sift_family_id": r["sift_family_id"],
            "split": fam_split[r["sift_family_id"]],
            "mode": r["mode"],
            "width": r["width"],
            "height": r["height"],
            "aspect_ratio": r["aspect_ratio"],
            "bright_neutral_frac": r["bright_neutral_frac"],
            "camera_model": r["camera_model"],
            "source_doi": "10.5281/zenodo.21140529",
            "license": "CC BY 4.0",
        })
    man_df = pd.DataFrame(manifest_rows)
    man_path = S51_DIR / "stage5_1_final_dataset_manifest.csv"
    man_df.to_csv(man_path, index=False)

    # Save visual contact sheet across all 4 classes + largest SIFT families
    rows_vis = []
    for cls in ["bacterial_leaf_blight", "blast", "brown_spot", "normal"]:
        sub = [r for r in uniq if r["canonical_class"] == cls][::15][:6]
        rows_vis.append((f"{cls} (u={sum(r['canonical_class']==cls for r in uniq)})", [(r["abs_path"], f"{r['image_id']} ({r['width']}x{r['height']})") for r in sub]))
    cw, ch, lw, margin = 200, 210, 230, 14
    sheet = Image.new("RGB", (lw + 6 * cw + margin * 2, 40 + 4 * ch + margin * 2), (245, 246, 248))
    dr = ImageDraw.Draw(sheet)
    dr.text((margin, 10), "Stage 5.1 Verified CC BY 4.0 Dataset (IoT-RiceMobileNet BD Aman 2025) Sample Verification", fill=(15, 15, 15))
    for ri, (lab, items) in enumerate(rows_vis):
        y0 = 40 + ri * ch + margin
        dr.text((margin, y0 + 70), lab, fill=(10, 40, 100))
        for ci, (ip, cap) in enumerate(items):
            with Image.open(ip) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.thumbnail((185, 175))
                sheet.paste(rgb, (lw + ci * cw, y0))
            dr.text((lw + ci * cw, y0 + 180), cap[:28], fill=(30, 30, 30))
    sheet.save(EVID_DIR / "stage5_1_class_samples_sheet.png", quality=92)

    split_tbl = man_df.groupby(["canonical_class", "split"]).agg(images=("image_id", "count"), families=("sift_family_id", "nunique")).to_dict()
    audit = {
        "raw_target_images": n_raw,
        "excluded_non_target": excluded_non_target,
        "corrupt_images": sum(not r["decode_ok"] for r in records),
        "exact_unique_sha256": len(uniq),
        "exact_sha256_duplicates": n_raw - len(uniq),
        "modes": dict(Counter(r["mode"] for r in records)),
        "top_dims": dict(Counter(f"{r['width']}x{r['height']}" for r in records).most_common(10)),
        "bright_neutral_gt_35pct": sum(r["bright_neutral_frac"] > 0.35 for r in records),
        "camera_models": dict(Counter(r["camera_model"] for r in records)),
        "sift_linked_edges": len(linked),
        "sift_families_total": len(comp_list),
        "cross_class_sift_links": len(cross_class_hits),
        "ext_sha256_overlap": ext_sha_ov,
        "pd_tv_sha256_overlap": pd_sha_ov,
        "ext_d4_le_12_pairs": int(len(ei)),
        "ext_sift_verified_hits": len(ext_sift_hits),
        "manifest_sha256": hashlib.sha256(man_path.read_bytes()).hexdigest().upper(),
        "split_counts": man_df.groupby(["split", "canonical_class"]).size().unstack(fill_value=0).to_dict(),
        "family_split_counts": man_df.groupby("split")["sift_family_id"].nunique().to_dict(),
    }
    (S51_DIR / "stage5_1_audit_summary.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
