"""Read what a training run left behind, and re-score it with confidence intervals.

A run folder (``runs/<name>``) holds ``results.json`` and, per model,
``test_probs_<model>.npy`` plus ``test_windows.json`` (which clip each
probability belongs to). With the probabilities, the step 9 tables can add
things the training scripts did not compute: bootstrap confidence intervals,
alarm rates per hard-negative activity and accuracy vs number of people.
Runs made before ``test_windows.json`` existed still give every number that
is in ``results.json``; ``scripts/export_test_windows.py`` adds the file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..data.windows import Window
from .metrics import false_alarms_per_hour, video_level, window_metrics

# arch in results.json -> how the model is named in the report
DISPLAY = {
    "videomae_base_lora": "Teacher: VideoMAE-B + LoRA",
    "videomae_tiny_lora": "Teacher: VideoMAE-tiny + LoRA",
    "videomae_base_frozen_lr": "Frozen VideoMAE-B + logistic reg.",
    "x3d_xs": "Student: X3D-XS (distilled)",
    "x3d_s": "Student: X3D-S (distilled)",
    "x3d_m": "Student: X3D-M (distilled)",
    "tiny3d": "Student: tiny 3D CNN",
    "stgcn": "Pose: ST-GCN",
    "gru": "Pose: GRU",
}
ROLE = {"videomae_base_lora": "teacher", "videomae_tiny_lora": "teacher", "videomae_base_frozen_lr": "baseline",
        "stgcn": "pose", "gru": "pose"}


def display_name(block: dict, name: str) -> str:
    arch = block.get("arch", name)
    label = DISPLAY.get(arch, arch)
    return label + (" + KD" if block.get("cross_modal_kd") else "")


def role(block: dict, name: str) -> str:
    return ROLE.get(block.get("arch", name), "student")


@dataclass
class ModelRun:
    run: str  # run folder name
    name: str  # key in results.json (lora, baseline, teacher, student, pose_stgcn)
    block: dict
    meta: dict
    probs: np.ndarray | None = None

    @property
    def label(self) -> str:
        return display_name(self.block, self.name)

    @property
    def role(self) -> str:
        return role(self.block, self.name)

    @property
    def privacy(self) -> str:
        return self.meta.get("privacy", "rgb")

    @property
    def test_set(self) -> str:
        if self.meta.get("protocol") == "lodo":
            return f"unseen {self.meta.get('test_dataset')}"
        return "+".join(self.meta.get("datasets", [])) or "?"


@dataclass
class RunOutput:
    path: Path
    results: dict
    models: list[ModelRun]
    windows: list[Window] = field(default_factory=list)
    videos: dict[str, dict] = field(default_factory=dict)
    settings: dict = field(default_factory=dict)

    @property
    def meta(self) -> dict:
        return self.results.get("meta", {})

    def has_fall(self) -> dict[str, bool]:
        return {u: bool(v.get("has_fall")) for u, v in self.videos.items()}


def load_run(path: str | Path) -> RunOutput:
    path = Path(path)
    run_dir = path if path.is_dir() else path.parent
    res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    meta = res.get("meta", {})
    windows, videos, settings = [], {}, {}
    wpath = run_dir / "test_windows.json"
    if wpath.exists():
        w = json.loads(wpath.read_text(encoding="utf-8"))
        windows = [Window(u, int(s), int(lab)) for u, s, lab in w["windows"]]
        videos, settings = w.get("videos", {}), w.get("settings") or {}
    models = []
    for name, block in res.items():
        if not isinstance(block, dict) or "test" not in block:
            continue
        p, probs = run_dir / f"test_probs_{name}.npy", None
        if p.exists() and windows:
            probs = np.load(p)
            if len(probs) != len(windows):  # stale file: ignore rather than mis-attribute
                probs = None
        models.append(ModelRun(run_dir.name, name, block, meta, probs))
    return RunOutput(run_dir, res, models, windows, videos, settings)


# ---------------------------------------------------------------------------- bootstrap


def _scores(windows: list[Window], p: np.ndarray, has_fall: dict[str, bool], th: float, mc: int, fps: float, win: int) -> dict:
    y = np.array([w.label for w in windows])
    m = window_metrics(y, p, th)
    v = video_level(windows, p, has_fall, th, mc)
    fa = false_alarms_per_hour(windows, p, has_fall, fps, win, th, mc)
    return {"f1": m["f1"], "recall": m["recall"], "precision": m["precision"], "auc": m["auc"],
            "video_recall": v["video_recall"], "false_alarms_per_hour": fa["false_alarms_per_hour"]}


def bootstrap(
    windows: list[Window],
    p: np.ndarray,
    has_fall: dict[str, bool],
    threshold: float = 0.5,
    min_consecutive: int = 2,
    fps: float = 30.0,
    window: int = 32,
    n: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, tuple[float, float | None, float | None]]:
    """``metric -> (value, lo, hi)``: percentile CI from resampling **videos** (clips of one video move together).

    Clips of one video are strongly correlated, so resampling clips would give
    intervals that are far too narrow. Few test videos -> wide intervals, which
    is the honest answer.
    """
    p = np.asarray(p, float)
    point = _scores(windows, p, has_fall, threshold, min_consecutive, fps, window)
    by: dict[str, list[int]] = {}
    for i, w in enumerate(windows):
        by.setdefault(w.uid, []).append(i)
    uids = sorted(by)
    if len(uids) < 3 or n <= 0:
        return {k: (v, None, None) for k, v in point.items()}
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n):
        pick = rng.choice(len(uids), len(uids), replace=True)
        idx, ws, hf = [], [], {}
        for j, u in enumerate(pick):  # a video drawn twice counts as two videos
            key = f"{uids[u]}#{j}"
            hf[key] = has_fall.get(uids[u], False)
            for i in by[uids[u]]:
                idx.append(i)
                ws.append(Window(key, windows[i].start, windows[i].label))
        s = _scores(ws, p[idx], hf, threshold, min_consecutive, fps, window)
        for k, v in s.items():
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                draws[k].append(v)
    a = (1 - level) / 2
    out = {}
    for k, v in point.items():
        d = draws[k]
        out[k] = (v, round(float(np.quantile(d, a)), 4), round(float(np.quantile(d, 1 - a)), 4)) if len(d) >= 20 else (v, None, None)
    return out


def subset_scores(windows: list[Window], p: np.ndarray, has_fall: dict[str, bool], keep: set[str],
                  threshold: float = 0.5, min_consecutive: int = 2) -> dict[str, Any]:
    """Window F1 / recall, video recall and false-alarm video rate on the videos in ``keep``."""
    idx = [i for i, w in enumerate(windows) if w.uid in keep]
    if not idx:
        return {}
    ws, pp = [windows[i] for i in idx], np.asarray(p)[idx]
    y = np.array([w.label for w in ws])
    m = window_metrics(y, pp, threshold)
    v = video_level(ws, pp, has_fall, threshold, min_consecutive)
    return {"videos": len({w.uid for w in ws}), "clips": len(ws), "f1": m["f1"] if y.any() else None,
            "recall": m["recall"] if y.any() else None, "video_recall": v["video_recall"],
            "false_alarm_rate": v["false_alarm_rate"], "fall_videos": v["fall_videos"], "nonfall_videos": v["nonfall_videos"]}
