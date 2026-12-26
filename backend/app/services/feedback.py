"""Farmer feedback + consented field-photo store.

Privacy: no name/phone/location/free text is collected. A photo is stored ONLY if the farmer ticked the consent box
(`consent=1`); it is re-encoded (EXIF/GPS stripped), shrunk to <=512 px and stored with the verdict and the model's guess.
Storage: SQLite file by default (LOG_DIR/feedback.db; ephemeral on Render free tier) or PostgreSQL when DATABASE_URL is set
(psycopg v3 required; the same SQL runs on both).
"""
from __future__ import annotations

from contextlib import closing
import io
import os
import sqlite3
import threading
import time
from typing import Optional

from PIL import Image

from .. import config

VERDICTS = {"correct", "wrong", "unsure"}
SPECIAL_LABELS = {"other", "not_leaf"}
MAX_PHOTOS = int(os.getenv("MAX_FEEDBACK_PHOTOS", "3000"))

_SCHEMA = """CREATE TABLE IF NOT EXISTS feedback (
    id {pk}, record_id TEXT, created_at TEXT, model_version TEXT, lang TEXT,
    predicted TEXT, confidence REAL, withheld INTEGER, verdict TEXT, true_label TEXT,
    consent INTEGER, photo {blob})"""


def clean_photo(data: bytes) -> bytes:
    """Decode, drop all metadata (EXIF/GPS), cap at 512 px, re-encode as JPEG."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((512, 512))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=88)
    return out.getvalue()


class FeedbackStore:
    def __init__(self, url: Optional[str] = None, path=None):
        self.url = url if url is not None else os.getenv("DATABASE_URL", "")
        self.path = path or (config.LOG_DIR / "feedback.db")
        self.pg = self.url.startswith(("postgres://", "postgresql://"))
        self._lock = threading.Lock()
        self.ok = False
        try:
            self._init()
            self.ok = True
        except Exception as e:  # never break predictions because the feedback DB is down
            self.error = str(e)

    # -- connections ---------------------------------------------------------
    def _conn(self):
        if self.pg:
            import psycopg
            return psycopg.connect(self.url, connect_timeout=8)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.path, timeout=10)

    def _q(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.pg else sql

    def _init(self):
        pk, blob = ("SERIAL PRIMARY KEY", "BYTEA") if self.pg else ("INTEGER PRIMARY KEY AUTOINCREMENT", "BLOB")
        with self._lock, closing(self._conn()) as c, c:
            c.execute(_SCHEMA.format(pk=pk, blob=blob))

    # -- API -----------------------------------------------------------------
    @property
    def backend(self) -> str:
        return "postgres" if self.pg else "sqlite"

    def status(self) -> dict:
        return {"ok": self.ok, "backend": self.backend, "persistent": self.pg}

    def add(self, *, record_id: str, verdict: str, true_label: Optional[str], predicted: Optional[str],
            confidence: Optional[float], withheld: Optional[bool], model_version: str, lang: str,
            consent: bool, photo: Optional[bytes]) -> dict:
        if verdict not in VERDICTS:
            raise ValueError("verdict must be correct, wrong or unsure")
        blob = None
        if consent and photo:
            if self.count_photos() >= MAX_PHOTOS:
                consent = False                      # storage cap reached: keep the verdict, drop the photo
            else:
                blob = clean_photo(photo)
        stored_photo = blob is not None
        row = (record_id[:32], time.strftime("%Y-%m-%dT%H:%M:%S%z"), model_version, lang, predicted, confidence,
               None if withheld is None else int(withheld), verdict, true_label, int(bool(consent)), blob)
        with self._lock, closing(self._conn()) as c, c:
            c.execute(self._q("INSERT INTO feedback (record_id, created_at, model_version, lang, predicted, confidence, "
                              "withheld, verdict, true_label, consent, photo) VALUES (?,?,?,?,?,?,?,?,?,?,?)"), row)
        return {"stored": True, "photo_stored": stored_photo}

    def count_photos(self) -> int:
        with self._lock, closing(self._conn()) as c, c:
            return int(c.execute("SELECT COUNT(*) FROM feedback WHERE photo IS NOT NULL").fetchone()[0])

    def stats(self) -> dict:
        with self._lock, closing(self._conn()) as c, c:
            rows = c.execute("SELECT verdict, COUNT(*) FROM feedback GROUP BY verdict").fetchall()
            photos = c.execute("SELECT COUNT(*) FROM feedback WHERE photo IS NOT NULL").fetchone()[0]
        by = {k: int(v) for k, v in rows}
        n = sum(by.values())
        judged = by.get("correct", 0) + by.get("wrong", 0)
        return {"backend": self.backend, "total": n, "by_verdict": by, "photos": int(photos),
                "farmer_reported_accuracy": (by.get("correct", 0) / judged) if judged else None}

    def export(self, with_photos: bool = False, limit: int = 5000) -> list[dict]:
        cols = "id, record_id, created_at, model_version, lang, predicted, confidence, withheld, verdict, true_label, consent"
        with self._lock, closing(self._conn()) as c, c:
            rows = c.execute(self._q(f"SELECT {cols}{', photo' if with_photos else ''} FROM feedback ORDER BY id DESC LIMIT ?"),
                             (limit,)).fetchall()
        names = cols.split(", ") + (["photo"] if with_photos else [])
        return [dict(zip(names, r)) for r in rows]

    def photo(self, fid: int) -> Optional[bytes]:
        with self._lock, closing(self._conn()) as c, c:
            r = c.execute(self._q("SELECT photo FROM feedback WHERE id = ?"), (fid,)).fetchone()
        return bytes(r[0]) if r and r[0] is not None else None
