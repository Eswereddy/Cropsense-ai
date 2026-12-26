"""Accounts, scan history and the anonymous district outbreak reports.

Privacy design
  * username + password only (no phone, e-mail, name or GPS). Passwords: scrypt with a per-user salt. Tokens: HMAC-signed, 30 days.
  * history keeps the diagnosis summary only, NEVER the photo.
  * a district comes from a drop-down chosen by the farmer (coarse), never from GPS.
  * outbreak reports are stored WITHOUT user id; the map shows a district/disease only when >= K_ANON reports exist.
  * a user can delete their history and their account (reports already submitted stay, they cannot be linked back).
Storage: SQLite (ephemeral on Render free) or PostgreSQL via DATABASE_URL, same as the feedback store.
"""
from __future__ import annotations

import base64
from contextlib import closing
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from typing import Optional

from .. import config
from ..knowledge import DISTRICTS

K_ANON = int(os.getenv("OUTBREAK_K", "3"))
TOKEN_TTL = 30 * 86400
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
log = logging.getLogger("cropsense.accounts")

_SCHEMA = [
    "CREATE TABLE IF NOT EXISTS users (id {pk}, username TEXT UNIQUE, pw_hash TEXT, salt TEXT, district TEXT, created_at TEXT)",
    "CREATE TABLE IF NOT EXISTS scans (id {pk}, user_id INTEGER, created_at TEXT, record_id TEXT, crop TEXT, disease_key TEXT, "
    "disease_name TEXT, disease_name_te TEXT, confidence REAL, withheld INTEGER, severity_pct REAL, yield_t_ha REAL, reported INTEGER DEFAULT 0)",
    "CREATE TABLE IF NOT EXISTS reports (id {pk}, ts BIGINT, district TEXT, crop TEXT, disease_key TEXT)",
]


class AuthError(Exception):
    pass


def _hash(pw: str, salt: bytes) -> str:
    return hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32).hex()


class AccountStore:
    def __init__(self, url: Optional[str] = None, path=None, secret: Optional[str] = None):
        self.url = url if url is not None else os.getenv("DATABASE_URL", "")
        self.path = path or (config.LOG_DIR / "accounts.db")
        self.pg = self.url.startswith(("postgres://", "postgresql://"))
        sec = secret or config.AUTH_SECRET or os.getenv("AUTH_SECRET", "")
        self.persistent_secret = bool(sec)
        if not sec:
            log.warning("AUTH_SECRET is not set; using an ephemeral secret (user sessions reset on restart).")
        self.secret = (sec or secrets.token_hex(32)).encode()      # without AUTH_SECRET, logins reset at every restart
        self._lock = threading.Lock()
        self.ok = False
        try:
            self._init()
            self.ok = True
        except Exception as e:
            self.error = str(e)

    def status(self) -> dict:
        return {
            "ok": self.ok,
            "backend": "postgres" if self.pg else "sqlite",
            "persistent": self.pg,
            "persistent_auth_secret": self.persistent_secret,
        }

    # -- db plumbing ----------------------------------------------------------
    def _conn(self):
        if self.pg:
            import psycopg
            return psycopg.connect(self.url, connect_timeout=8)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.path, timeout=10)

    def _q(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.pg else sql

    def _init(self):
        pk = "SERIAL PRIMARY KEY" if self.pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
        with self._lock, closing(self._conn()) as c, c:
            for stmt in _SCHEMA:
                c.execute(stmt.format(pk=pk))

    def _one(self, sql, args=()):
        with self._lock, closing(self._conn()) as c, c:
            return c.execute(self._q(sql), args).fetchone()

    def _all(self, sql, args=()):
        with self._lock, closing(self._conn()) as c, c:
            return c.execute(self._q(sql), args).fetchall()

    def _run(self, sql, args=()):
        with self._lock, closing(self._conn()) as c, c:
            cur = c.execute(self._q(sql), args)
            return cur.rowcount

    def _insert_id(self, sql, args=()) -> int:
        with self._lock, closing(self._conn()) as c, c:
            if self.pg:
                return int(c.execute(self._q(sql) + " RETURNING id", args).fetchone()[0])
            cur = c.execute(sql, args)
            return int(cur.lastrowid)

    # -- tokens ---------------------------------------------------------------
    def make_token(self, uid: int) -> str:
        body = base64.urlsafe_b64encode(json.dumps({"u": uid, "e": int(time.time()) + TOKEN_TTL}).encode()).decode().rstrip("=")
        sig = hmac.new(self.secret, body.encode(), hashlib.sha256).hexdigest()
        return f"{body}.{sig}"

    def verify_token(self, token: Optional[str]) -> Optional[int]:
        try:
            body, sig = (token or "").split(".")
            good = hmac.new(self.secret, body.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, good):
                return None
            data = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
            return int(data["u"]) if data["e"] > time.time() else None
        except Exception:
            return None

    # -- users ----------------------------------------------------------------
    def register(self, username: str, password: str, district: Optional[str]) -> dict:
        if not USERNAME_RE.match(username or ""):
            raise AuthError("Username: 3-32 letters, digits, . _ -")
        if len(password or "") < 8:
            raise AuthError("Password must be at least 8 characters")
        if district and district not in DISTRICTS:
            raise AuthError("Unknown district")
        if self._one("SELECT id FROM users WHERE username = ?", (username.lower(),)):
            raise AuthError("Username already taken")
        salt = secrets.token_bytes(16)
        try:
            uid = self._insert_id(
                "INSERT INTO users (username, pw_hash, salt, district, created_at) VALUES (?,?,?,?,?)",
                (username.lower(), _hash(password, salt), salt.hex(), district, time.strftime("%Y-%m-%dT%H:%M:%S%z")),
            )
        except Exception as e:
            if isinstance(e, sqlite3.IntegrityError) or "unique" in str(e).lower() or "duplicate" in str(e).lower():
                raise AuthError("Username already taken")
            raise
        return {"token": self.make_token(uid), "username": username.lower(), "district": district}

    def login(self, username: str, password: str) -> dict:
        row = self._one("SELECT id, pw_hash, salt, district FROM users WHERE username = ?", ((username or "").lower(),))
        if not row or not hmac.compare_digest(row[1], _hash(password or "", bytes.fromhex(row[2]))):
            raise AuthError("Wrong username or password")
        return {"token": self.make_token(row[0]), "username": username.lower(), "district": row[3]}

    def me(self, uid: int) -> Optional[dict]:
        r = self._one("SELECT username, district FROM users WHERE id = ?", (uid,))
        return {"username": r[0], "district": r[1]} if r else None

    def set_district(self, uid: int, district: str):
        if district not in DISTRICTS:
            raise AuthError("Unknown district")
        self._run("UPDATE users SET district = ? WHERE id = ?", (district, uid))

    def delete_user(self, uid: int):
        self._run("DELETE FROM scans WHERE user_id = ?", (uid,))
        self._run("DELETE FROM users WHERE id = ?", (uid,))

    # -- scans ----------------------------------------------------------------
    def add_scan(self, uid: int, rec: dict) -> int:
        d, y = rec.get("disease") or {}, rec.get("yield") or {}
        sev = (rec.get("severity") or {}).get("percent")
        return self._insert_id(
            "INSERT INTO scans (user_id, created_at, record_id, crop, disease_key, disease_name, disease_name_te, confidence, "
            "withheld, severity_pct, yield_t_ha) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (uid, rec.get("created_at"), rec.get("id"), d.get("crop_label") or y.get("crop"), d.get("key"), d.get("name"),
             d.get("name_te"), d.get("confidence"), None if not d else int(bool(d.get("withheld"))), sev, y.get("t_ha")),
        )

    def scans(self, uid: int, limit: int = 100) -> list[dict]:
        cols = "id, created_at, crop, disease_key, disease_name, disease_name_te, confidence, withheld, severity_pct, yield_t_ha, reported"
        rows = self._all(f"SELECT {cols} FROM scans WHERE user_id = ? ORDER BY id DESC LIMIT ?", (uid, limit))
        return [dict(zip(cols.split(", "), r)) for r in rows]

    def delete_scan(self, uid: int, sid: int) -> bool:
        return self._run("DELETE FROM scans WHERE id = ? AND user_id = ?", (sid, uid)) > 0

    # -- outbreak reports ------------------------------------------------------
    def report(self, uid: int, sid: int) -> dict:
        u = self._one("SELECT district FROM users WHERE id = ?", (uid,))
        s = self._one("SELECT disease_key, crop, confidence, withheld, reported FROM scans WHERE id = ? AND user_id = ?", (sid, uid))
        if not s:
            raise AuthError("Scan not found")
        if not u or not u[0]:
            raise AuthError("Choose your district first")
        key, crop, conf, withheld, reported = s
        if reported:
            raise AuthError("Already reported")
        if not key or withheld or key.lower().endswith("healthy") or key.split("___")[0] in ("Rice", "Cotton"):
            raise AuthError("Only confident, non-experimental disease diagnoses can be reported")
        self._run("INSERT INTO reports (ts, district, crop, disease_key) VALUES (?,?,?,?)", (int(time.time()), u[0], crop, key))
        self._run("UPDATE scans SET reported = 1 WHERE id = ?", (sid,))
        return {"reported": True, "district": u[0]}

    def outbreak(self, days: int = 30) -> dict:
        now = int(time.time())
        rows = self._all("SELECT ts, district, disease_key FROM reports WHERE ts >= ?", (now - days * 86400,))
        agg: dict = {}
        for ts, dist, key in rows:
            a = agg.setdefault(dist, {}).setdefault(key, {"n": 0, "last7": 0})
            a["n"] += 1
            a["last7"] += ts >= now - 7 * 86400
        out = []
        for dist, dd in agg.items():
            shown = [{"disease_key": k, "reports": v["n"], "last_7_days": v["last7"],
                      "rising": v["last7"] >= K_ANON and v["last7"] >= 0.5 * v["n"]}
                     for k, v in dd.items() if v["n"] >= K_ANON]            # k-anonymity: hide small counts
            if shown and dist in DISTRICTS:
                out.append({"district": dist, "lat": DISTRICTS[dist][0], "lon": DISTRICTS[dist][1],
                            "total": sum(s["reports"] for s in shown), "diseases": sorted(shown, key=lambda s: -s["reports"])})
        return {"days": days, "min_reports_shown": K_ANON, "districts": sorted(out, key=lambda d: -d["total"]),
                "total_reports": len(rows)}
