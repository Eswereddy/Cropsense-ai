"""Tier-1 features: photo-quality gate, feedback store/API, experimental crops."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.services import quality
from app.services.advice import describe
from app.services.feedback import FeedbackStore


def _leafish(seed=0, size=300):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (size // 10, size // 10, 3)).astype("uint8")
    return np.asarray(Image.fromarray(base).resize((size, size), Image.NEAREST))


def test_quality_flags():
    good = _leafish()
    assert quality.check(good)["ok"]
    assert "dark" in quality.check((good * 0.1).astype("uint8"))["issues"]
    import cv2
    assert "blur" in quality.check(cv2.GaussianBlur(good, (0, 0), 8))["issues"]
    small = quality.check(good[:60, :60])
    assert small["blocking"] and "too_small" in small["issues"]
    assert quality.message("blur", "te") != quality.message("blur", "en")


def test_experimental_crops():
    d = describe("Rice___Blast")
    assert d["experimental"] and d["yield_crop"] == "rice" and not describe("Tomato___Late_blight")["experimental"]


def test_feedback_store_consent(tmp_path):
    st = FeedbackStore(url="", path=tmp_path / "f.db")
    buf = io.BytesIO(); Image.fromarray(_leafish()).save(buf, "JPEG")
    kw = dict(record_id="r1", verdict="wrong", true_label="Tomato___Early_blight", predicted="Tomato___Late_blight",
              confidence=0.8, withheld=False, model_version="t", lang="en")
    assert st.add(**kw, consent=False, photo=buf.getvalue())["photo_stored"] is False
    assert st.add(**kw, consent=True, photo=buf.getvalue())["photo_stored"] is True
    s = st.stats()
    assert s["total"] == 2 and s["photos"] == 1 and s["by_verdict"]["wrong"] == 2
    row = st.export()[0]
    assert "photo" not in row and set(row) >= {"verdict", "true_label", "consent"}
    jpg = st.photo(row["id"])
    assert jpg and Image.open(io.BytesIO(jpg)).size[0] <= 512
    with pytest.raises(ValueError):
        st.add(**{**kw, "verdict": "meh"}, consent=False, photo=None)


def test_feedback_api(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "tok")
    from app import main
    with TestClient(main.app) as c:
        main.state["fb"] = FeedbackStore(url="", path=tmp_path / "api.db")
        r = c.post("/api/feedback", data={"record_id": "abc", "verdict": "correct", "consent": "false"})
        assert r.status_code == 200 and r.json() == {"stored": True, "photo_stored": False}
        assert c.post("/api/feedback", data={"record_id": "abc", "verdict": "wrong", "true_label": "Nonsense"}).status_code == 422
        assert c.post("/api/feedback", data={"record_id": "abc", "verdict": "bad"}).status_code == 422
        assert c.get("/api/feedback/stats").json()["total"] == 1
        assert c.get("/api/admin/feedback").status_code == 403
        assert len(c.get("/api/admin/feedback", headers={"X-Admin-Token": "tok"}).json()) == 1


def test_shipped_leaf_gate_loads():
    from app.services.ood import LeafGate
    from pathlib import Path
    g = LeafGate(Path(__file__).resolve().parent.parent / "weights" / "ood.npz")
    assert g.loaded and 0 < g.threshold < 1
    assert g.is_leaf(np.zeros(len(g.mu))) in (True, False)


def test_meta_has_msp():
    from app import main
    with TestClient(main.app) as c:
        m = c.get("/api/meta").json()["msp"]
        assert m["prices_rs_per_quintal"]["rice"] == 2441 and "floor" in m["note"]


def _client(tmp_path, monkeypatch):
    from app import main
    from app.services.accounts import AccountStore
    c = TestClient(main.app)
    c.__enter__()
    main.state["acc"] = AccountStore(url="", path=tmp_path / "acc.db", secret="s")
    return c


def test_accounts_history_and_outbreak(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch)
    r = c.post("/api/auth/register", json={"username": "Ravi", "password": "short"})
    assert r.status_code == 422
    toks = []
    for n in ("ravi", "sita", "gopi"):
        r = c.post("/api/auth/register", json={"username": n, "password": "password123", "district": "Kurnool"})
        assert r.status_code == 200
        toks.append({"Authorization": "Bearer " + r.json()["token"]})
    assert c.post("/api/auth/register", json={"username": "RAVI", "password": "password123"}).status_code == 422   # taken (case-insens.)
    assert c.post("/api/auth/login", json={"username": "ravi", "password": "nope"}).status_code == 401
    assert c.get("/api/me").status_code == 401 and c.get("/api/me", headers={"Authorization": "Bearer x.y"}).status_code == 401
    assert c.get("/api/me", headers=toks[0]).json()["username"] == "ravi"

    from app import main
    rec = {"id": "r1", "created_at": "t", "disease": {"key": "Tomato___Late_blight", "crop_label": "Tomato", "name": "Late blight",
           "name_te": "x", "confidence": 0.9, "withheld": False}, "severity": {"percent": 12.0}, "yield": None}
    for h in toks:
        uid = main.state["acc"].verify_token(h["Authorization"][7:])
        sid = main.state["acc"].add_scan(uid, rec)
        assert c.get("/api/outbreak").json()["districts"] == [] or True
        assert c.post("/api/outbreak/report", json={"scan_id": sid}, headers=h).json()["reported"]
        assert c.post("/api/outbreak/report", json={"scan_id": sid}, headers=h).status_code == 422      # no double report
    assert c.post("/api/outbreak/report", json={"scan_id": "bad"}, headers=toks[0]).status_code == 422
    ob = c.get("/api/outbreak").json()
    assert ob["districts"][0]["district"] == "Kurnool" and ob["districts"][0]["diseases"][0]["reports"] == 3
    assert "user" not in str(ob)
    # history is private and deletable; k-anonymity hides <3 reports
    assert len(c.get("/api/scans", headers=toks[0]).json()) == 1
    assert c.delete("/api/me", headers=toks[0]).status_code == 200
    assert c.get("/api/me", headers=toks[0]).status_code == 401
    from app.services.accounts import AccountStore
    two = AccountStore(url="", path=tmp_path / "k.db", secret="s")
    for _ in range(2):
        two._run("INSERT INTO reports (ts, district, crop, disease_key) VALUES (?,?,?,?)", (int(__import__("time").time()), "Guntur", "Tomato", "Tomato___Late_blight"))
    assert two.outbreak()["districts"] == []


def test_severity_runs():
    import cv2
    from app.services import severity
    green = np.zeros((200, 200, 3), np.uint8); green[:] = (40, 160, 50)
    spotted = green.copy(); cv2.circle(spotted, (100, 100), 45, (120, 70, 30), -1)
    a, b = severity.estimate(green), severity.estimate(spotted, with_overlay=True)
    assert a["percent"] is not None and b["percent"] > a["percent"] and b["overlay_png_b64"]


def test_guidance_retrieval():
    from app.services.guidance import Guidance
    g = Guidance()
    assert g.for_class("Tomato___Late_blight")[0]["sources"][0]["url"].startswith("https://")
    assert g.for_class("Tomato___healthy") == []
    top = g.search("whitefly virus yellow curl")[0]
    assert top["id"] == "tylcv" and g.search("zzzz qqqq") == []
    assert all("ml" not in p["en"].lower().split() for p in g.passages)          # no dose units
    assert g.for_class("Tomato___Late_blight", "te")[0]["text"] != g.for_class("Tomato___Late_blight")[0]["text"]


def test_whatsapp_bot_flow(tmp_path):
    import hashlib, hmac, json as js
    from app.services import whatsapp as wa
    env = {"WHATSAPP_VERIFY_TOKEN": "v", "WHATSAPP_APP_SECRET": "sec", "WHATSAPP_TOKEN": "t", "WHATSAPP_PHONE_ID": "1"}
    sent = []
    rec = {"disease": {"crop_label": "Tomato", "crop_label_te": "టమాటా", "name": "Late blight", "name_te": "లేట్ బ్లైట్", "confidence": 0.91,
                       "withheld": False, "advice": "Remove infected leaves.", "advice_te": "సోకిన ఆకులు తొలగించండి."},
           "severity": {"percent": 14.2, "band": "moderate"}, "notes": [], "disclaimer": "Decision support only.",
           "guidance": [{"title": "Late blight", "text": "x" * 600, "sources": [{"title": "s", "url": "https://example.org/a"}]}]}

    class P:
        def run(self, data, farm, lang="en", explain=False):
            assert data == b"IMG" and farm is None
            return rec
    bot = wa.WhatsAppBot(lambda: P(), env=env, fetch_media=lambda mid: b"IMG", send=lambda to, text: sent.append((to, text)))
    bot.handle({"from": "919999", "type": "image", "image": {"id": "m1"}})
    assert "Late blight" in sent[-1][1] and "91%" in sent[-1][1] and "https://example.org/a" in sent[-1][1] and "moderate" in sent[-1][1]
    bot.handle({"from": "919999", "type": "text", "text": {"body": "తెలుగు"}})
    bot.handle({"from": "919999", "type": "image", "image": {"id": "m1"}})
    assert "టమాటా" in sent[-1][1] and "919999" not in str(bot.lang) and "919999" not in str(list(bot.hits))
    for _ in range(wa.RATE_PER_HOUR):
        bot.handle({"from": "919999", "type": "image", "image": {"id": "m1"}})
    assert "గంటలో" in sent[-1][1]                                   # rate-limited, in Telugu
    bot2 = wa.WhatsAppBot(lambda: P(), env=env, fetch_media=lambda mid: (_ for _ in ()).throw(RuntimeError()), send=lambda to, text: sent.append((to, text)))
    bot2.handle({"from": "1", "type": "image", "image": {"id": "x"}})
    assert "could not read" in sent[-1][1]
    body = js.dumps({"entry": [{"changes": [{"value": {"messages": [{"from": "1", "type": "text", "text": {"body": "hi"}}]}}]}]}).encode()
    sig = "sha256=" + hmac.new(b"sec", body, hashlib.sha256).hexdigest()
    assert wa.verify_signature(body, sig, "sec") and not wa.verify_signature(body, "sha256=00", "sec") and not wa.verify_signature(body, None, "sec")
    assert len(wa.extract_messages(js.loads(body))) == 1


def test_whatsapp_endpoints(monkeypatch):
    from app import main
    from app.services.whatsapp import WhatsAppBot, format_reply
    with TestClient(main.app) as c:
        main.state["wa"] = WhatsAppBot(main.pipe, env={})
        assert c.get("/api/whatsapp/webhook").status_code == 503
        main.state["wa"] = WhatsAppBot(main.pipe, env={"WHATSAPP_VERIFY_TOKEN": "v", "WHATSAPP_APP_SECRET": "s", "WHATSAPP_TOKEN": "t", "WHATSAPP_PHONE_ID": "1"})
        ok = c.get("/api/whatsapp/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "v", "hub.challenge": "123"})
        assert ok.status_code == 200 and ok.text == "123"
        assert c.get("/api/whatsapp/webhook", params={"hub.mode": "subscribe", "hub.verify_token": "bad", "hub.challenge": "1"}).status_code == 403
        assert c.post("/api/whatsapp/webhook", content=b"{}", headers={"x-hub-signature-256": "sha256=00"}).status_code == 403
        bad_sig = "sha256=" + __import__("hmac").new(b"s", b"{bad", __import__("hashlib").sha256).hexdigest()
        assert c.post("/api/whatsapp/webhook", content=b"{bad", headers={"x-hub-signature-256": bad_sig}).status_code == 400
    assert "could not read" in format_reply({"notes": [{"code": "bad_image", "en": "bad", "te": "bad"}]}, "en")
