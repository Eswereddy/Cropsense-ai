"""Cited guidance: condensed passages from extension / ICAR-TNAU pages, retrieved by disease class or by free-text question (TF-IDF).

No generated advice: every passage carries its source links. Passages contain no chemical product names or doses (pesticide
choice and dose must come from your KVK / agriculture officer, and labels differ by country and year).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

DATA = Path(__file__).resolve().parent.parent / "data" / "guidance.json"
MIN_SIM = 0.12


class Guidance:
    def __init__(self, path: Path = DATA):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.note, self.passages = d["note"], d["passages"]
        self.by_key = {}
        for p in self.passages:
            for k in p["keys"]:
                self.by_key.setdefault(k, []).append(p)
        self._vec = self._mat = None

    @staticmethod
    def _view(p: dict, lang: str) -> dict:
        return {"id": p["id"], "title": p["title"], "text": p["te"] if lang == "te" else p["en"], "sources": p["sources"]}

    def for_class(self, key: str, lang: str = "en") -> list[dict]:
        return [self._view(p, lang) for p in self.by_key.get(key, [])]

    def search(self, q: str, lang: str = "en", k: int = 3) -> list[dict]:
        from sklearn.feature_extraction.text import TfidfVectorizer
        if self._vec is None:
            docs = [f'{p["title"]} {p["en"]} {" ".join(p["keys"]).replace("_", " ")}' for p in self.passages]
            self._vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            self._mat = self._vec.fit_transform(docs)
        sims = (self._mat @ self._vec.transform([q]).T).toarray().ravel()
        order = sims.argsort()[::-1][:k]
        return [{**self._view(self.passages[i], lang), "score": round(float(sims[i]), 3)} for i in order if sims[i] >= MIN_SIM]
