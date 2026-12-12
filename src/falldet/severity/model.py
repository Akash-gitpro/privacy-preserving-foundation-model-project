"""Learned severity model: monotone logistic regression on the 0..1 features.

    score = 100 * sigmoid(bias + sum_i w_i * f_i),   w_i >= 0

Why this model:

* **Monotone**: every weight is non-negative and every feature is oriented so
  that higher = worse. More time on the floor can never *lower* the score, so
  the score behaves the way a nurse expects, even far from the training data.
* **Explainable**: ``w_i * f_i`` is each feature's share of the score, so the
  one-line reason is simply the two biggest shares, summed per theme (impact,
  posture, time down, get-up attempts, zone, response):
  "silent and not moving (may be unconscious); down for 2:10".
* **Small**: 13 numbers in a JSON file, trained in a second on the CPU, and
  fine-tuned later from nurses' ratings (see :mod:`.teacher` and
  ``scripts/train_severity.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .features import FEATURES, REASON_GROUPS, normalize, phrase, vector

GREEN, AMBER, RED = "green", "amber", "red"
BAND_RANK = {GREEN: 0, AMBER: 1, RED: 2}
DEFAULT_BANDS = {"amber": 40, "red": 70}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class SeverityResult:
    score: int
    band: str
    reason: str
    features: dict[str, float]  # normalised model inputs
    raw: dict  # human units

    def to_dict(self) -> dict:
        raw = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.raw.items()}
        return {"severity": self.score, "band": self.band, "severity_reason": self.reason, "severity_features": raw}


@dataclass
class SeverityModel:
    weights: dict[str, float]
    bias: float
    bands: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_BANDS))
    zone_risk: dict[str, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ inference
    def band(self, score: float) -> str:
        return RED if score >= self.bands["red"] else AMBER if score >= self.bands["amber"] else GREEN

    def score_features(self, f: dict[str, float]) -> float:
        w = np.array([self.weights.get(k, 0.0) for k in FEATURES])
        return float(100 * _sigmoid(self.bias + w @ vector(f)))

    def predict(self, raw: dict, top_k: int = 2, min_share: float = 0.05) -> SeverityResult:
        """Score + band + one-line reason for one set of raw features."""
        f = normalize(raw, self.zone_risk)
        score = self.score_features(f)
        contrib = sorted(((sum(self.weights.get(k, 0.0) * f[k] for k in ks), g) for g, ks in REASON_GROUPS.items()), reverse=True)
        total = sum(c for c, _ in contrib) or 1.0
        top = [g for c, g in contrib[:top_k] if c / total >= min_share]
        reason = "; ".join(phrase(g, raw, f) for g in top) or "no warning signs"
        s = int(round(score))
        return SeverityResult(s, self.band(s), reason, f, dict(raw))

    # ------------------------------------------------------------------ training
    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None, l2: float = 1e-3,
            steps: int = 3000, lr: float = 0.5, init: SeverityModel | None = None, **kw) -> SeverityModel:
        """Projected gradient descent on soft-label cross-entropy, weights clipped at 0.

        ``y`` is a target severity in 0..1 (a soft label). ``init`` starts from an
        existing model (fine-tuning on nurse ratings).
        """
        X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
        sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, np.float64)
        sw = sw / sw.sum()
        w = np.array([init.weights.get(k, 0.0) for k in FEATURES]) if init else np.zeros(X.shape[1])
        b = init.bias if init else 0.0
        mw, vw, mb, vb = np.zeros_like(w), np.zeros_like(w), 0.0, 0.0  # Adam
        for i in range(1, steps + 1):
            err = (_sigmoid(X @ w + b) - y) * sw
            gw, gb = X.T @ err + l2 * w, err.sum()
            mw, vw = 0.9 * mw + 0.1 * gw, 0.999 * vw + 0.001 * gw**2
            mb, vb = 0.9 * mb + 0.1 * gb, 0.999 * vb + 0.001 * gb**2
            c1, c2 = 1 - 0.9**i, 1 - 0.999**i
            w = np.maximum(0.0, w - lr * 0.1 * (mw / c1) / (np.sqrt(vw / c2) + 1e-8))
            b = b - lr * 0.1 * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
        return cls({k: round(float(v), 5) for k, v in zip(FEATURES, w, strict=True)}, round(float(b), 5), **kw)

    def predict_array(self, X: np.ndarray) -> np.ndarray:
        """Scores 0..100 for a matrix of normalised feature vectors."""
        w = np.array([self.weights.get(k, 0.0) for k in FEATURES])
        return 100 * _sigmoid(self.bias + np.asarray(X) @ w)

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return {"features": list(FEATURES), "weights": self.weights, "bias": self.bias, "bands": self.bands,
                "zone_risk": self.zone_risk, "meta": self.meta}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> SeverityModel:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["weights"], d["bias"], d.get("bands", dict(DEFAULT_BANDS)), d.get("zone_risk", {}), d.get("meta", {}))


def _ranks(a: np.ndarray) -> np.ndarray:
    r = np.empty(len(a))
    r[np.argsort(a, kind="stable")] = np.arange(len(a))
    return r


def evaluate(model: SeverityModel, X: np.ndarray, y: np.ndarray) -> dict:
    """Agreement of the model with target severities (0..1): error, rank correlation, band agreement."""
    if len(y) == 0:
        return {"n": 0}
    pred = model.predict_array(X)
    target = 100 * np.asarray(y)
    band = np.vectorize(model.band)
    pb, tb = band(pred), band(target)
    under = np.mean([BAND_RANK[a] < BAND_RANK[b] for a, b in zip(pb, tb, strict=True)])
    return {
        "n": int(len(y)),
        "mae_points": round(float(np.abs(pred - target).mean()), 2),
        "spearman": round(float(np.corrcoef(_ranks(pred), _ranks(target))[0, 1]), 4) if len(y) > 2 else None,
        "band_agreement": round(float((pb == tb).mean()), 4),
        "band_too_low": round(float(under), 4),  # the dangerous error: red case shown as amber / green
        "red_recall": round(float((pb[tb == RED] == RED).mean()), 4) if (tb == RED).any() else None,
    }
