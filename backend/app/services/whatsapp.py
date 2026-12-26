"""WhatsApp bot on the Meta WhatsApp Cloud API: a farmer sends a leaf photo, gets the diagnosis back in Telugu or English.

Env vars (all required to enable; otherwise the endpoints answer 503):
  WHATSAPP_VERIFY_TOKEN   any secret string you type into Meta's webhook setup
  WHATSAPP_APP_SECRET     Meta app secret (used to check the X-Hub-Signature-256 of every POST)
  WHATSAPP_TOKEN          permanent/system-user access token
  WHATSAPP_PHONE_ID       phone-number id of the WhatsApp Business number
Privacy: phone numbers are never stored or logged; the language choice and rate limit live in memory under a salted hash.
NOT tested against the live WhatsApp service (needs a Meta business account): covered by unit tests with the HTTP calls mocked.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
import urllib.request
from collections import defaultdict, deque
from typing import Callable, Optional

GRAPH = "https://graph.facebook.com/v21.0"
RATE_PER_HOUR = int(os.getenv("WHATSAPP_RATE_PER_HOUR", "12"))
TE_SCRIPT = re.compile(r"[ఀ-౿]")

HELP = {
    "en": "🌾 CropSense: send ONE clear photo of an affected leaf (daylight, close up, leaf fills the frame) and I will tell you the likely disease.\nReply *తెలుగు* for Telugu, *english* for English.",
    "te": "🌾 CropSense: ప్రభావిత ఆకు యొక్క ఒక స్పష్టమైన ఫోటో పంపండి (పగటి వెలుతురు, దగ్గరగా, ఆకు ఫ్రేమ్ నిండా) — సంభావ్య తెగులు చెబుతాను.\nఇంగ్లీష్ కోసం *english* అని పంపండి.",
}
TXT = {
    "en": dict(busy="Too many photos in the last hour. Please try again later.", err="Sorry, I could not read that photo. Please send it again as a photo (not a file).",
              likely="Likely", conf="confidence", hold="I am not sure enough to name a disease from this photo. Please retake it or show it to your KVK / agriculture officer.",
              sev="Visible damage (rough estimate)", read="Read more", sources="Sources", exp="Experimental class: confirm with an expert.",
              tips="Photo tips"),
    "te": dict(busy="గత గంటలో చాలా ఫోటోలు పంపారు. దయచేసి కొంత సేపటి తర్వాత ప్రయత్నించండి.", err="క్షమించండి, ఆ ఫోటో చదవలేకపోయాను. దయచేసి ఫోటోగా (ఫైల్ కాకుండా) మళ్లీ పంపండి.",
              likely="సంభావ్యత", conf="నమ్మకం", hold="ఈ ఫోటో నుంచి తెగులు పేరు చెప్పేంత నమ్మకం లేదు. మళ్లీ ఫోటో తీయండి లేదా మీ KVK / వ్యవసాయ అధికారికి చూపించండి.",
              sev="కనిపించే నష్టం (అంచనా)", read="మరింత చదవండి", sources="మూలాలు", exp="ప్రయోగాత్మక తరగతి: నిపుణుడితో నిర్ధారించుకోండి.",
              tips="ఫోటో సూచనలు"),
}


def verify_signature(body: bytes, header: Optional[str], secret: str) -> bool:
    if not header or not header.startswith("sha256=") or not secret:
        return False
    return hmac.compare_digest(header[7:], hmac.new(secret.encode(), body, hashlib.sha256).hexdigest())


def extract_messages(payload: dict) -> list[dict]:
    out = []
    for entry in payload.get("entry", []):
        for ch in entry.get("changes", []):
            for m in ch.get("value", {}).get("messages", []) or []:
                out.append(m)
    return out


def format_reply(rec: dict, lang: str) -> str:
    t = TXT[lang]
    te = lang == "te"
    d = rec.get("disease")
    lines = []
    if d and not d.get("withheld"):
        lines.append(f"🌿 *{d['crop_label_te'] if te else d['crop_label']}* – *{d['name_te'] if te else d['name']}*")
        lines.append(f"{t['conf']}: {round(100 * d['confidence'])}%")
        if d.get("experimental"):
            lines.append("⚠️ " + t["exp"])
        sev = rec.get("severity")
        if sev and sev.get("percent") is not None:
            lines.append(f"{t['sev']}: ~{round(sev['percent'])}% ({sev['band']})")
        adv = d.get("advice_te" if te else "advice")
        if adv:
            lines.append(adv)
        g = (rec.get("guidance") or [])[:1]
        if g:
            lines.append(f"📖 {g[0]['title']}: {g[0]['text'][:420]}…")
            lines.append(t["sources"] + ": " + ", ".join(s["url"] for s in g[0]["sources"][:2]))
    else:
        codes = {n["code"] for n in rec.get("notes", [])}
        if "bad_image" in codes:
            lines.append("⚠️ " + t["err"])
        elif "vision_untrained" in codes:
            note = next((n for n in rec.get("notes", []) if n["code"] == "vision_untrained"), None)
            lines.append("⚠️ " + (note["te"] if te else note["en"]))
        else:
            note = next((n for n in rec.get("notes", []) if n["code"] in ("not_leaf", "poor_photo")), None)
            lines.append(("⚠️ " + (note["te"] if te else note["en"])) if note else "⚠️ " + t["hold"])
    q = (rec.get("quality") or {}).get("issues") or []
    if q:
        lines.append(f"📷 {t['tips']}: " + " ".join(i["message"] for i in q[:2]))
    if rec.get("disclaimer"):
        lines.append("— " + rec["disclaimer"])
    return "\n".join(l for l in lines if l)[:3900]


class WhatsAppBot:
    def __init__(self, pipeline_getter: Callable, env=os.environ, fetch_media=None, send=None):
        self.pipe = pipeline_getter
        self.verify_token = env.get("WHATSAPP_VERIFY_TOKEN", "")
        self.app_secret = env.get("WHATSAPP_APP_SECRET", "")
        self.token = env.get("WHATSAPP_TOKEN", "")
        self.phone_id = env.get("WHATSAPP_PHONE_ID", "")
        self.enabled = all([self.verify_token, self.app_secret, self.token, self.phone_id])
        self._salt = secrets.token_bytes(8)
        self.lang: dict[str, str] = {}
        self.hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()
        self._fetch_media, self._send = fetch_media or self._graph_media, send or self._graph_send

    def _who(self, phone: str) -> str:
        return hashlib.sha256(self._salt + phone.encode()).hexdigest()[:16]

    # -- Meta HTTP -----------------------------------------------------------------
    def _graph_media(self, media_id: str) -> bytes:
        h = {"Authorization": f"Bearer {self.token}"}
        meta = json.loads(urllib.request.urlopen(urllib.request.Request(f"{GRAPH}/{media_id}", headers=h), timeout=20).read())
        return urllib.request.urlopen(urllib.request.Request(meta["url"], headers=h), timeout=30).read()

    def _graph_send(self, to: str, text: str):
        body = json.dumps({"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text, "preview_url": False}}).encode()
        req = urllib.request.Request(f"{GRAPH}/{self.phone_id}/messages", data=body, method="POST",
                                     headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=20).read()

    # -- logic ---------------------------------------------------------------------
    def allowed(self, who: str, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            q = self.hits[who]
            while q and q[0] < now - 3600:
                q.popleft()
            if len(q) >= RATE_PER_HOUR:
                return False
            q.append(now)
            if len(self.hits) > 10000:
                stale = [k for k, v in self.hits.items() if not v or v[-1] < now - 3600]
                for k in stale:
                    del self.hits[k]
            return True

    def handle(self, m: dict):
        phone, who = m.get("from", ""), self._who(m.get("from", ""))
        kind = m.get("type")
        if kind == "text":
            body = ((m.get("text") or {}).get("body") or "").strip().lower()
            with self._lock:
                if body in ("english", "en"):
                    self.lang[who] = "en"
                elif body in ("తెలుగు", "telugu", "te") or TE_SCRIPT.search(body):
                    self.lang[who] = "te"
                if len(self.lang) > 10000:
                    self.lang.pop(next(iter(self.lang)))
                lang = self.lang.get(who, "en")
            self._send(phone, HELP[lang])
            return
        with self._lock:
            lang = self.lang.get(who, "en")
        if kind != "image":
            self._send(phone, HELP[lang])
            return
        if not self.allowed(who):
            self._send(phone, TXT[lang]["busy"])
            return
        try:
            data = self._fetch_media((m.get("image") or {})["id"])
            rec = self.pipe().run(data, None, lang=lang, explain=False)
            self._send(phone, format_reply(rec, lang))
        except Exception:
            self._send(phone, TXT[lang]["err"])
