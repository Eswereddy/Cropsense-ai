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
