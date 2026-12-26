import json

from fastapi.testclient import TestClient

from app.main import app
from app.services import tomato


def day(t, h, r=0.0, d="2026-01-01"):
    return {"date": d, "temp_c": t, "humidity_pct": h, "rain_mm": r}


def test_knowledge_is_complete_in_both_languages():
    assert len(tomato.CLASSES) == 15
    for c in tomato.CLASSES.values():
        for f in ("name", "causes", "effects", "spread", "prevention"):
            assert c[f]["en"] and c[f]["te"], (c["key"], f)
        assert c["type"] == "healthy" or c["sources"]


def test_cool_wet_week_raises_late_blight():
    out = tomato.early_warning([day(18, 92, 5)] * 3)
    lv = {r["key"]: r["level"] for r in out["risks"]}
    assert lv["Tomato___Late_blight"] == "high"
    assert lv["Tomato___Target_Spot"] == "low"


def test_proxy_rules_never_say_high():
    out = tomato.early_warning([day(33, 40)] * 7)
    assert all(r["level"] != "high" for r in out["risks"] if r["basis"] == "proxy")


def test_endpoints():
    with TestClient(app) as c:
        r = c.post("/api/tomato/early-warning", json={"days": [day(27, 80, 4), day(26, 82, 2)], "lang": "te"})
        assert r.status_code == 200 and r.json()["risks"][0]["level"] == "high"
        assert c.post("/api/tomato/early-warning", json={"days": []}).status_code == 422
        assert len(c.get("/api/tomato/classes").json()["classes"]) == 15
