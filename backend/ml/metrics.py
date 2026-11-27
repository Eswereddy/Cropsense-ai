"""Metrics used in paper Sec. VI-B/C: accuracy, precision, recall, F1, MAE, RMSE, R2, ECE, McNemar, Wilcoxon."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def classification_metrics(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f),
            "precision_weighted": float(pw), "recall_weighted": float(rw), "f1_weighted": float(fw)}


def reliability(probs: np.ndarray, labels: np.ndarray, bins: int = 15) -> dict:
    """Confidence-vs-accuracy bins (reliability diagram data) and the expected calibration error."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == labels).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        acc, c = correct[m].mean(), conf[m].mean()
        ece += m.mean() * abs(acc - c)
        out.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()), "acc": float(acc), "conf": float(c)})
    return {"ece": float(ece), "bins": out}


def ece(probs, labels, bins: int = 15) -> float:
    return reliability(np.asarray(probs), np.asarray(labels), bins)["ece"]


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test on paired correctness vectors (A vs B)."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int(((~a) & b).sum())  # A wrong, B right
    n10 = int((a & (~b)).sum())  # A right, B wrong
    n = n01 + n10
    p = 1.0 if n == 0 else float(stats.binomtest(min(n01, n10), n, 0.5).pvalue)
    return {"a_wrong_b_right": n01, "a_right_b_wrong": n10, "p_value": p}


def wilcoxon_paired(err_a: np.ndarray, err_b: np.ndarray) -> dict:
    """Paired Wilcoxon signed-rank test on absolute errors (A vs B)."""
    d = np.asarray(err_a) - np.asarray(err_b)
    if np.allclose(d, 0):
        return {"statistic": 0.0, "p_value": 1.0, "median_diff": 0.0}
    res = stats.wilcoxon(err_a, err_b)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "median_diff": float(np.median(d))}


def bootstrap_ci(values: np.ndarray, fn=np.mean, n: int = 1000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    stat = [fn(values[rng.integers(0, len(values), len(values))]) for _ in range(n)]
    return [float(np.quantile(stat, alpha / 2)), float(np.quantile(stat, 1 - alpha / 2))]
