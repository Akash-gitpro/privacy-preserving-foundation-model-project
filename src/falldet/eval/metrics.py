"""Metrics shared by every model so results tables are comparable."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from ..data.windows import Window
from ..detect.events import find_events


def window_metrics(y: Sequence[int], p: Sequence[float], threshold: float = 0.5) -> dict[str, float]:
    """Clip-level accuracy / precision / recall / F1 / ROC-AUC."""
    y, p = np.asarray(y), np.asarray(p)
    yhat = (p >= threshold).astype(int)
    m = {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "auc": roc_auc_score(y, p) if len(set(y.tolist())) > 1 else float("nan"),
        "n": len(y),
        "n_fall": int(y.sum()),
    }
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in m.items()}


def video_level(
    windows: Sequence[Window],
    probs: Sequence[float],
    has_fall: dict[str, bool],
    threshold: float = 0.5,
    min_consecutive: int = 2,
) -> dict[str, float | int]:
    """Real-world view: was an alarm raised for each fall video, and for how many non-fall videos?

    ``has_fall`` maps ``uid -> video-level label``.
    """
    by: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for w, p in zip(windows, probs, strict=True):
        by[w.uid].append((w.start, float(p)))
    alarm = {uid: bool(find_events([p for _, p in sorted(v)], threshold, min_consecutive)) for uid, v in by.items()}
    falls = [u for u in alarm if has_fall.get(u, False)]
    adls = [u for u in alarm if not has_fall.get(u, False)]
    return {
        "fall_videos": len(falls),
        "falls_detected": sum(alarm[u] for u in falls),
        "video_recall": round(sum(alarm[u] for u in falls) / len(falls), 4) if falls else float("nan"),
        "nonfall_videos": len(adls),
        "false_alarm_videos": sum(alarm[u] for u in adls),
        "false_alarm_rate": round(sum(alarm[u] for u in adls) / len(adls), 4) if adls else float("nan"),
    }
