"""One results format for every model (teacher, student, pose baseline), so tables compare like with like."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import false_alarms_per_hour, hard_negative_metrics, video_level, window_metrics


def summarize_model(data, cfg: dict, p_train, y_train, p_val, p_test) -> dict[str, Any]:
    """Standard result block for one model on one prepared split (``falldet.train.data.PreparedData``)."""
    det, d = cfg["detect"], cfg["data"]
    th, mc = det["threshold"], det["min_consecutive"]
    test_w = data.windows["test"]
    y_val = data.labels("val")
    return {
        "train_f1": window_metrics(y_train, p_train, th)["f1"],
        "val_f1": window_metrics(y_val, p_val, th)["f1"] if len(y_val) else float("nan"),
        "test": window_metrics(data.labels("test"), p_test, th),
        "test_video": video_level(test_w, p_test, data.has_fall, th, mc),
        "test_alarms": false_alarms_per_hour(test_w, p_test, data.has_fall, d["fps"], d["window"], th, mc),
        "test_hard_negatives": hard_negative_metrics(test_w, p_test, data.hard_negative, th, mc),
    }


def run_meta(cfg: dict) -> dict[str, Any]:
    """What a results table needs to know about how a run was made."""
    d = cfg["data"]
    return {
        "datasets": list(d["datasets"]),
        "protocol": d.get("protocol", "within"),
        "test_dataset": d.get("test_dataset"),
        "privacy": d.get("privacy", "rgb"),
        "seed": cfg.get("seed"),
    }


def save_results(out_dir: Path, results: dict, probs: dict[str, np.ndarray] | None = None) -> Path:
    """Write ``results.json`` (and ``test_probs_<name>.npy``) into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, p in (probs or {}).items():
        np.save(out_dir / f"test_probs_{name}.npy", p)
    path = out_dir / "results.json"
    path.write_text(json.dumps(results, indent=1, default=float))
    return path
