import pathlib
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

S51 = pathlib.Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_1_Final_Dataset")
man = pd.read_csv(S51 / "stage5_1_final_dataset_manifest.csv")
ext = pd.read_csv(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_8_External_Dataset_Preparation\frozen_external_manifest.csv")
S47_DIR = pathlib.Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage4_7_Official_Source_SIFT_Audit\official_extracted\Rice Leaf Disease Images")
M3_DIR = pathlib.Path(r"C:\Users\guruc\Desktop\cropsense-ai\Cropsense-ai\backend\data\audit_workspace\Rice_V1_Mendeley_Stage3")
PD_MAN = pd.read_csv(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_7_Final_Dataset_Freeze\frozen_clean_baseline_4883_manifest.csv")
PD_TV = PD_MAN[PD_MAN["new_split"].isin(["train", "validation"])].reset_index(drop=True)
PD_RAW = pathlib.Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage2_PaddyDoctor_Audit\extracted_4class_raw")


def d4(p):
    with Image.open(p) as im:
        g = cv2.cvtColor(np.array(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2GRAY)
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


lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def pop(a):
    return lut[a.view(np.uint8).reshape(a.shape + (8,))].sum(axis=-1, dtype=np.uint8)


m_d4 = np.stack([d4(S51 / rp) for rp in man["rel_path"]], axis=0)
e_paths = [(S47_DIR / r.rel_path) if r.eval_track.startswith("Track_A") else (M3_DIR / r.rel_path) for r in ext.itertuples()]
e_d4 = np.array([d4(p)[0] for p in e_paths], dtype=np.uint64)
d_me = pop(m_d4[:, None, :] ^ e_d4[None, :, None]).min(axis=2)
print("AgML vs Ext TrackA/B min_D4=", int(d_me.min()), "D4<=6:", int((d_me <= 6).sum()), "D4<=10:", int((d_me <= 10).sum()), "D4<=12:", int((d_me <= 12).sum()))

p_d4 = np.array([d4(PD_RAW / rp)[0] for rp in PD_TV["rel_path"]], dtype=np.uint64)
d_mp = pop(m_d4[:, None, :] ^ p_d4[None, :, None]).min(axis=2)
print("AgML vs PD_TV min_D4=", int(d_mp.min()), "D4<=6:", int((d_mp <= 6).sum()), "D4<=10:", int((d_mp <= 10).sum()), "D4<=12:", int((d_mp <= 12).sum()))

sift = cv2.SIFT_create(nfeatures=800)
bf = cv2.BFMatcher(cv2.NORM_L2)


def check_hits(dmat, label, get_b):
    is_, js_ = np.where(dmat <= 12)
    out = []
    for a, b in zip(is_, js_):
        pa = S51 / man.loc[int(a), "rel_path"]
        pb, lblb = get_b(int(b))
        ga = cv2.imread(str(pa), cv2.IMREAD_GRAYSCALE)
        gb = cv2.imread(str(pb), cv2.IMREAD_GRAYSCALE)
        ka, da = sift.detectAndCompute(ga, None)
        kb, db = sift.detectAndCompute(gb, None)
        if da is None or db is None or len(da) < 8 or len(db) < 8:
            continue
        m = bf.knnMatch(da, db, k=2)
        good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        if len(good) < 8:
            continue
        pa_pts = np.float32([ka[g.queryIdx].pt for g in good])
        pb_pts = np.float32([kb[g.trainIdx].pt for g in good])
        _, mk = cv2.estimateAffinePartial2D(pa_pts, pb_pts, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        inl = int(mk.sum()) if mk is not None else 0
        if inl >= 14:
            out.append((man.loc[int(a), "image_id"], man.loc[int(a), "canonical_class"], lblb, int(dmat[a, b]), inl, pa, pb))
    print(f"{label} SIFT>=14 hits: {len(out)}")
    for x in sorted(out, key=lambda t: -t[4])[:10]:
        print(" ", x[:5])
    return out


h_ext = check_hits(d_me, "AgML vs Ext", lambda b: (e_paths[b], f"{ext.loc[b, 'eval_track'][:7]}:{ext.loc[b, 'canonical_class']}:{ext.loc[b, 'ext_eval_id']}"))
h_pd = check_hits(d_mp, "AgML vs PD_TV", lambda b: (PD_RAW / PD_TV.loc[b, "rel_path"], f"PD:{PD_TV.loc[b, 'label']}:{PD_TV.loc[b, 'image_id']}"))

all_vis = sorted(h_pd, key=lambda t: -t[4])[:4] + sorted(h_ext, key=lambda t: -t[4])[:4]
if all_vis:
    sheet = Image.new("RGB", (720, 40 + len(all_vis) * 200), (245, 246, 248))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 10), "Top AgML BD Cross-Dataset SIFT Hits Check", fill=(10, 10, 10))
    for ri, (iid, icls, lblb, dval, inl, pa, pb) in enumerate(all_vis):
        y0 = 40 + ri * 200
        dr.text((12, y0 + 70), f"inl={inl} d4={dval}", fill=(10, 40, 100))
        for ci, (pp, cap) in enumerate([(pa, f"{iid} ({icls})"), (pb, lblb)]):
            with Image.open(pp) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((200, 165))
                sheet.paste(rgb, (160 + ci * 240, y0))
            dr.text((160 + ci * 240, y0 + 170), cap[:34], fill=(20, 20, 20))
    sheet.save(S51 / "visual_evidence" / "agml_cross_hits.png", quality=92)
    print("Saved agml_cross_hits.png")
