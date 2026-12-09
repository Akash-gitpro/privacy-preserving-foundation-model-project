"""Baseline: frozen VideoMAE features + L2-regularised logistic regression.

``C`` is chosen by grouped K-fold CV on train+val (groups = videos), then the
model is refit on train+val and evaluated once on test.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from ..data.clip_dataset import make_loader
from ..data.windows import Window
from ..models.videomae import pooled_features

log = logging.getLogger(__name__)


@torch.no_grad()
def extract_features(
    model: nn.Module, windows: list[Window], frames, device: str, cfg: dict, batch_size: int = 8
) -> np.ndarray:
    d = cfg["data"]
    model.eval().to(device)
    out = []
    loader = make_loader(windows, frames, batch_size, num_workers=cfg["train"]["num_workers"], window=d["window"], num_frames=d["num_frames"])
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            f = pooled_features(model, x.to(device))
        out.append(f.float().cpu().numpy())
    dim = getattr(getattr(model, "config", None), "hidden_size", 768)
    return np.concatenate(out) if out else np.zeros((0, dim), np.float32)


def make_lr(C: float) -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def select_C(X: np.ndarray, y: np.ndarray, groups: np.ndarray, Cs: list[float], folds: int = 5) -> tuple[float, dict]:
    """Grouped CV: no video contributes clips to both the fit and the score."""
    n_splits = min(folds, len(set(groups)))
    scores = {}
    for C in Cs:
        f1s = [
            f1_score(y[te], make_lr(C).fit(X[tr], y[tr]).predict(X[te]), zero_division=0)
            for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups)
            if len(set(y[tr])) > 1
        ]
        scores[C] = (float(np.mean(f1s)) if f1s else 0.0, float(np.std(f1s)) if f1s else 0.0)
        log.info("C=%-6g CV F1 = %.3f ± %.3f", C, *scores[C])
    best = max(scores, key=lambda c: scores[c][0])
    return best, scores
