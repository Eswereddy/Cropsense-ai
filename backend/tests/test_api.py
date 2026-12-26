import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import SAMPLE_FARM, app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _jpeg(color=(40, 130, 50), size=(300, 260)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


def test_health_and_meta(client):
    h = client.get("/api/health").json()
    assert h["ok"] and h["vision"]["loaded"] and h["yield"]["loaded"]
    m = client.get("/api/meta").json()
    assert len(m["crops"]) == 10 and m["sample_farm"]["crop"] == "tomato" and len(m["classes"]) == 4


def test_structured_only(client):
    r = client.post("/api/predict/structured", json={"farm": SAMPLE_FARM, "lang": "te"}).json()
    assert r["mode"] == "structured_only" and r["disease"] is None
    assert r["yield"]["t_ha"] > 0 and r["yield"]["low_t_ha"] <= r["yield"]["t_ha"] <= r["yield"]["high_t_ha"]
    assert r["explanation"]["shap"]
    assert any(n["code"] == "no_image" for n in r["notes"])
    assert "వ్యవసాయ" in r["disclaimer"]


def test_image_and_farm_multipart(client):
    r = client.post("/api/predict", files={"image": ("leaf.jpg", _jpeg(), "image/jpeg")},
                    data={"farm": json.dumps(SAMPLE_FARM), "lang": "en"}).json()
    assert r["disease"] and r["yield"] and r["explanation"]["gradcam_png_b64"]
    d = r["disease"]
    assert 0 < d["confidence"] <= 1 and len(d["top_k"]) == 3
    # random-weight smoke checkpoint is flagged, never silently trusted, and its output is not fed into the yield model
    assert any(n["code"] == "vision_smoke" for n in r["notes"])
    assert r["yield"]["used_disease_evidence"] is False


def test_low_confidence_is_withheld(client):
    from app.main import pipe
    old, old_smoke = pipe().vision.threshold, pipe().vision.smoke
    pipe().vision.threshold, pipe().vision.smoke = 0.999, False
    try:
        r = client.post("/api/predict", files={"image": ("leaf.jpg", _jpeg(), "image/jpeg")},
                        data={"farm": json.dumps(SAMPLE_FARM)}).json()
    finally:
        pipe().vision.threshold, pipe().vision.smoke = old, old_smoke
    d = r["disease"]
    assert d["withheld"] and d["review_recommended"] and d["advice"] is None
    assert r["yield"]["used_disease_evidence"] is False
    assert any(n["code"] == "low_confidence" for n in r["notes"])


def test_corrupt_image_falls_back_to_structured(client):
    r = client.post("/api/predict", files={"image": ("x.jpg", b"not an image", "image/jpeg")},
                    data={"farm": json.dumps(SAMPLE_FARM)}).json()
    assert r["mode"] == "structured_only" and r["yield"]
    assert any(n["code"] == "bad_image" for n in r["notes"])


def test_image_only_returns_disease_only(client):
    r = client.post("/api/predict", files={"image": ("leaf.jpg", _jpeg(), "image/jpeg")}).json()
    assert r["mode"] == "disease_only" and r["yield"] is None
    assert any(n["code"] == "no_farm" for n in r["notes"])


def test_validation_errors(client):
    assert client.post("/api/predict", data={}).status_code == 400
    bad = dict(SAMPLE_FARM, soil_ph=99)
    assert client.post("/api/predict", data={"farm": json.dumps(bad)}).status_code == 422
    assert client.post("/api/predict", data={"farm": "{oops"}).status_code == 422
    assert client.post("/api/predict/structured", json={"farm": dict(SAMPLE_FARM, crop="banana")}).status_code == 422


def test_farm_schema_has_no_personal_fields():
    from app.schemas import FarmInput
    banned = {"name", "address", "phone", "aadhaar", "email", "village"}
    assert not banned & set(FarmInput.model_fields)


def test_records_log_has_no_image_data(client, monkeypatch):
    assert client.get("/api/records").status_code == 403
    monkeypatch.setenv("ADMIN_TOKEN", "tok")
    assert client.get("/api/records", headers={"X-Admin-Token": "wrong"}).status_code == 403
    recs = client.get("/api/records", headers={"X-Admin-Token": "tok"}).json()
    assert recs and all(r["explanation"].get("gradcam_png_b64") is None for r in recs)


def test_rate_limiting(client, monkeypatch):
    from app import config
    from app.main import RateLimiter, state
    monkeypatch.setattr(config, "AUTH_RATE_PER_MIN", 2)
    monkeypatch.setattr(config, "TRUST_PROXY", False)
    old_rl = state["rl"]
    state["rl"] = RateLimiter()
    try:
        # When TRUST_PROXY=False, spoofed X-Forwarded-For headers must be ignored
        assert client.post("/api/auth/login", json={"username": "nobody", "password": "wrong"},
                           headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 401
        assert client.post("/api/auth/login", json={"username": "nobody", "password": "wrong"},
                           headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 401
        assert client.post("/api/auth/login", json={"username": "nobody", "password": "wrong"},
                           headers={"X-Forwarded-For": "3.3.3.3"}).status_code == 429

        # When TRUST_PROXY=True (1 hop), rightmost proxy-appended IP is used, ignoring spoofed prefix
        monkeypatch.setattr(config, "TRUST_PROXY", True)
        state["rl"] = RateLimiter()
        assert client.post("/api/auth/login", json={"username": "nobody", "password": "wrong"},
                           headers={"X-Forwarded-For": "9.9.9.9, 203.0.113.5"}).status_code == 401
        assert client.post("/api/auth/login", json={"username": "nobody", "password": "wrong"},
                           headers={"X-Forwarded-For": "8.8.8.8, 203.0.113.5"}).status_code == 401
        assert client.post("/api/auth/login", json={"username": "nobody", "password": "wrong"},
                           headers={"X-Forwarded-For": "7.7.7.7, 203.0.113.5"}).status_code == 429
    finally:
        state["rl"] = old_rl


def test_admin_reload_requires_token(client, monkeypatch):
    assert client.post("/api/admin/reload").status_code == 403
    monkeypatch.setenv("ADMIN_TOKEN", "tok")
    assert client.post("/api/admin/reload", headers={"X-Admin-Token": "wrong"}).status_code == 403
    assert client.post("/api/admin/reload", headers={"X-Admin-Token": "tok"}).status_code == 200
