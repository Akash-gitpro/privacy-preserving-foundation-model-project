"""Temperature scaling: one number ``T`` that makes the model's probabilities honest.

Deep video models are over-confident: a clip scored 0.95 is a fall far less
than 95 % of the time. Dividing the logits by ``T`` (fitted on validation
clips by minimising the negative log-likelihood) fixes that without changing
which clips rank higher, so F1/AUC stay the same while thresholds such as
"alert at once above 0.9" start to mean what they say.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def fit_temperature(logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> float:
    """Temperature ``T`` (clamped to [0.05, 20]) minimising NLL of ``softmax(logits / T)``."""
    if len(logits) == 0 or len(np.unique(labels)) < 2:
        return 1.0
    x = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(np.clip(log_t.exp().item(), 0.05, 20.0))


def expected_calibration_error(p_fall: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """ECE of the fall probability: mean |accuracy - confidence| over equal-width confidence bins."""
    p_fall, labels = np.asarray(p_fall, float), np.asarray(labels, int)
    if len(p_fall) == 0:
        return float("nan")
    pred = (p_fall >= 0.5).astype(int)
    conf = np.where(pred == 1, p_fall, 1 - p_fall)
    edges = np.linspace(0.5, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf >= lo) & ((conf < hi) | (hi == 1.0))
        if m.any():
            ece += m.mean() * abs((pred[m] == labels[m]).mean() - conf[m].mean())
    return float(ece)


def nll(p_fall: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(np.asarray(p_fall, float), 1e-7, 1 - 1e-7)
    y = np.asarray(labels, int)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()) if len(p) else float("nan")
