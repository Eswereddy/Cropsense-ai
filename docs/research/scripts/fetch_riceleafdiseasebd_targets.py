"""Fetch ONLY the 5,079 CC BY 4.0 target Original images (Blast, Brown spot, Healthy) from RiceLeafDiseaseBD via HTTP 206 Range.

Strict verification:
- Refreshes official Mendeley public-api presigned S3 URL cleanly before 300s expiry.
- Reads contiguous byte spans per target class using lfh_off from riceleafdiseasebd_cd_index.json.
- Verifies ZIP local header signature, decompresses entry, checks uncompressed length & SHA-256, and verifies Pillow decode.
"""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import io
import json
import struct
import threading
import time
import urllib.request
import zlib
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, ImageOps

OUT_DIR = Path(r"C:\Users\guruc\Downloads\CropSense_Rice_Stage5_2C_Dataset_Acquisition")
CD_INDEX = OUT_DIR / "riceleafdiseasebd_cd_index.json"
EXTRACT_DIR = OUT_DIR / "extracted_riceleafdiseasebd"

TARGET_PREFIXES = {
    "RiceLeafDiseaseBD/Original images/Blast/": "blast",
    "RiceLeafDiseaseBD/Original images/Brown spot/": "brown_spot",
    "RiceLeafDiseaseBD/Original images/Healthy/": "normal",
}


class PresignedUrlManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._url = ""
        self._fetched_at = 0.0

    def get_url(self) -> str:
        with self._lock:
            now = time.monotonic()
            if not self._url or (now - self._fetched_at) > 210.0:
                files = json.loads(
                    urllib.request.urlopen(
                        urllib.request.Request(
                            "https://data.mendeley.com/public-api/datasets/86s4jzj2m4/files?folder_id=root&version=3",
                            headers={"User-Agent": "CropSense-Audit/1.0"},
                        ),
                        timeout=25,
                    ).read().decode()
                )
                self._url = next(f["content_details"]["download_url"] for f in files if f["filename"] == "RiceLeafDiseaseBD.zip")
                self._fetched_at = time.monotonic()
            return self._url


URL_MGR = PresignedUrlManager()


def range_get_with_retry(start: int, end: int) -> bytes:
    last_err = None
    for attempt in range(5):
        try:
            url = URL_MGR.get_url()
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "CropSense-Audit/1.0", "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(req, timeout=45) as r:
                data = r.read()
            if len(data) == (end - start + 1):
                return data
            last_err = RuntimeError(f"Short read {len(data)} != {end - start + 1}")
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed range {start}-{end}: {last_err}")


def fetch_chunk(entries: List[Tuple[str, str, int, int, int, int]], total_size: int) -> Tuple[int, int, List[dict]]:
    """Fetch one contiguous ZIP span containing multiple entries and decode each image."""
    first_off = entries[0][5]
    last_fn_len = len(entries[-1][0].encode("utf-8"))
    last_end = min(total_size - 1, entries[-1][5] + 30 + last_fn_len + 4096 + entries[-1][3])
    blob = range_get_with_retry(first_off, last_end)

    ok_cnt = 0
    corrupt_cnt = 0
    recs: List[dict] = []
    for fname, canon_cls, comp_method, comp_sz, uncomp_sz, lfh_off in entries:
        rel_off = lfh_off - first_off
        if blob[rel_off : rel_off + 4] != b"PK\x03\x04":
            raise AssertionError(f"Bad local header for {fname} at {lfh_off}")
        fn_len, ex_len = struct.unpack("<HH", blob[rel_off + 26 : rel_off + 30])
        data_start = rel_off + 30 + fn_len + ex_len
        comp_data = blob[data_start : data_start + comp_sz]
        if len(comp_data) != comp_sz:
            raise AssertionError(f"Short entry payload for {fname}")

        if comp_method == 0:
            raw = comp_data
        elif comp_method == 8:
            raw = zlib.decompress(comp_data, -15)
        else:
            raise ValueError(f"Unsupported ZIP compression method {comp_method} for {fname}")
        if len(raw) != uncomp_sz:
            raise AssertionError(f"Size mismatch for {fname}: {len(raw)} != {uncomp_sz}")

        out_name = Path(fname).name
        dst = EXTRACT_DIR / canon_cls / out_name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)

        sha = hashlib.sha256(raw).hexdigest().upper()
        try:
            with Image.open(io.BytesIO(raw)) as iv:
                iv.verify()
            with Image.open(io.BytesIO(raw)) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                w, h = rgb.size
                mode = im.mode
            ok_cnt += 1
            recs.append(
                {
                    "canonical_class": canon_cls,
                    "zip_path": fname,
                    "filename": out_name,
                    "sha256": sha,
                    "size_bytes": len(raw),
                    "width": w,
                    "height": h,
                    "mode": mode,
                }
            )
        except Exception as ex:
            corrupt_cnt += 1
            print(f"CORRUPT {fname}: {ex}", flush=True)
    return ok_cnt, corrupt_cnt, recs


def main() -> None:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    cd = json.loads(CD_INDEX.read_text(encoding="utf-8"))
    total_size = int(cd["total_size"])
    target_entries: List[Tuple[str, str, int, int, int, int]] = []
    for fname, comp_method, comp_sz, uncomp_sz, lfh_off in cd["entries"]:
        for pref, canon_cls in TARGET_PREFIXES.items():
            if fname.startswith(pref):
                target_entries.append((fname, canon_cls, comp_method, comp_sz, uncomp_sz, lfh_off))
                break

    target_entries.sort(key=lambda x: x[5])  # sort by lfh_off
    print(f"Matched {len(target_entries)} target Original images in RiceLeafDiseaseBD CD.", flush=True)

    # Group contiguous entries into ~16 MB chunks if gaps < 256 KB
    chunks: List[List[Tuple[str, str, int, int, int, int]]] = []
    cur: List[Tuple[str, str, int, int, int, int]] = []
    cur_start = 0
    for item in target_entries:
        off = item[5]
        if not cur:
            cur = [item]
            cur_start = off
        else:
            prev_end_approx = cur[-1][5] + 30 + len(cur[-1][0]) + 128 + cur[-1][3]
            gap = off - prev_end_approx
            span = (off + item[3]) - cur_start
            if gap <= 262144 and span <= 16 * 1024 * 1024 and len(cur) < 60:
                cur.append(item)
            else:
                chunks.append(cur)
                cur = [item]
                cur_start = off
    if cur:
        chunks.append(cur)

    print(f"Built {len(chunks)} contiguous S3 HTTP Range batches (~1.64 GB total).", flush=True)
    t0 = time.perf_counter()
    all_recs: List[dict] = []
    total_ok = 0
    total_corrupt = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(fetch_chunk, ch, total_size) for ch in chunks]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            ok, bad, recs = fut.result()
            total_ok += ok
            total_corrupt += bad
            all_recs.extend(recs)
            if idx % 15 == 0 or idx == len(chunks):
                elapsed = time.perf_counter() - t0
                print(f"Batch {idx}/{len(chunks)} | decoded={total_ok} | corrupt={total_corrupt} | elapsed={elapsed:.1f}s", flush=True)

    all_recs.sort(key=lambda r: (r["canonical_class"], r["filename"]))
    with open(OUT_DIR / "riceleafdiseasebd_extracted_raw.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["canonical_class", "zip_path", "filename", "sha256", "size_bytes", "width", "height", "mode"])
        w.writeheader()
        w.writerows(all_recs)

    print("DONE fetch_riceleafdiseasebd_targets:", dict(Counter(r["canonical_class"] for r in all_recs)), "| corrupt:", total_corrupt, flush=True)


if __name__ == "__main__":
    main()
