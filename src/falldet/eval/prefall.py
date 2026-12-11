"""Does the step 6 unsteady warning fire **before** real falls, and how often on normal activity?

The warning is a fixed rule (lean / trunk tip / knee buckle, thresholds in
configs/risk.yaml), not a trained model, so it can be scored on every video of
every dataset, not only the test split. Input is the YOLO-pose keypoint cache
that ``scripts/train_pose.py`` builds (``(T, 17, 3)``, x / width, y / height,
confidence, one main person per video).

Per fall video: time of the first warning relative to the annotated fall start
(``lead_s`` > 0 means before it). Optionally also relative to the moment the
fall **alarm** went off for that video in a trained run, which is the number
that matters to staff: how many seconds earlier they would hear about it.
Per non-fall video: warnings per hour (all false), split into hard negatives
(yoga, prayer, floor sitting, lying down on purpose) and other daily activity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..detect.events import find_events
from ..risk.instability import InstabilityDetector
from ..severity.features import PoseState
from ..vision.pose import Person


def persons_from_keypoints(k: np.ndarray, width: float, height: float, min_conf: float = 0.3) -> list[Person | None]:
    """``(T, 17, 3)`` normalised keypoints -> one :class:`Person` (pixels, track 0) or None per frame."""
    out: list[Person | None] = []
    for f in k:
        vis = f[:, 2] >= min_conf
        if vis.sum() < 4:
            out.append(None)
            continue
        px = f.copy()
        px[:, 0] *= width
        px[:, 1] *= height
        xs, ys = px[vis, 0], px[vis, 1]
        h = max(1.0, float(ys.max() - ys.min()))
        box = np.array([xs.min() - 0.05 * h, ys.min() - 0.1 * h, xs.max() + 0.05 * h, ys.max() + 0.05 * h], np.float32)
        out.append(Person(0, box, float(f[vis, 2].mean()), px.astype(np.float32)))
    return out


def warning_times(k: np.ndarray, fps: float, cfg: dict | None = None, size: float = 224.0) -> list[float]:
    """Seconds (from the video start) at which the unsteady warning fires."""
    det = InstabilityDetector(cfg)
    times = []
    for i, p in enumerate(persons_from_keypoints(k, size, size)):
        if p is None:
            continue
        t = i / fps
        for ev in det.update(t, {0: PoseState.from_person(p, t)}):
            times.append(round(ev.t, 3))
    return times


def alarm_times(windows, probs, fps: float, window: int, threshold: float = 0.5, min_consecutive: int = 2) -> dict[str, float]:
    """``uid -> seconds`` at which the first fall alarm of a trained run went off (end of the clip that raised it)."""
    by: dict[str, list[tuple[int, float]]] = {}
    for w, p in zip(windows, probs, strict=True):
        by.setdefault(w.uid, []).append((w.start, float(p)))
    out = {}
    for uid, v in by.items():
        v.sort()
        ev = find_events([p for _, p in v], threshold, min_consecutive)
        if ev:
            j = min(len(v) - 1, ev[0][0] + min_consecutive - 1)  # alarm is raised on the min_consecutive-th positive clip
            out[uid] = (v[j][0] + window) / fps
    return out


def evaluate_videos(records, keypoint_dir: str | Path, fps: float, cfg: dict | None = None, size: float = 224.0,
                    pre_s: float = 3.0, post_s: float = 1.0, alarms: dict[str, float] | None = None) -> list[dict[str, Any]]:
    """One row per video that has a keypoint file."""
    rows = []
    for r in records:
        path = Path(keypoint_dir) / f"{r.uid}.npy"
        if not path.exists():
            continue
        k = np.load(path)
        times = warning_times(k, fps, cfg, size)
        row: dict[str, Any] = {"uid": r.uid, "dataset": r.dataset, "has_fall": bool(r.has_fall), "hard_negative": bool(r.hard_negative),
                               "activity": r.activity, "duration_s": round(len(k) / fps, 2), "warnings": len(times), "warning_times": times}
        if r.has_fall and r.fall_segments:
            onset = float(r.fall_segments[0][0])
            near = [t for t in times if onset - pre_s <= t <= onset + post_s]
            row["fall_start_s"] = onset
            row["warned"] = bool(near)
            row["lead_s"] = round(onset - near[0], 3) if near else None
            row["false_warnings"] = len([t for t in times if t < onset - pre_s])  # well before the fall: not about it
            if alarms is not None and r.uid in alarms:
                row["alarm_s"] = round(alarms[r.uid], 3)
                row["lead_over_alarm_s"] = round(alarms[r.uid] - near[0], 3) if near and near[0] < alarms[r.uid] else None
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict[str, Any]:
    """Numbers for the report table."""
    falls = [r for r in rows if r["has_fall"] and "warned" in r]
    hard = [r for r in rows if not r["has_fall"] and r["hard_negative"]]
    adl = [r for r in rows if not r["has_fall"] and not r["hard_negative"]]

    def per_hour(rs: list[dict]) -> float | None:
        hours = sum(r["duration_s"] for r in rs) / 3600
        return round(sum(r["warnings"] for r in rs) / hours, 2) if hours > 0 else None

    leads = [r["lead_s"] for r in falls if r.get("lead_s") is not None]
    before = [x for x in leads if x > 0]
    over = [r["lead_over_alarm_s"] for r in falls if r.get("lead_over_alarm_s") is not None]
    with_alarm = [r for r in falls if "alarm_s" in r]
    return {
        "fall_videos": len(falls),
        "warned_share": round(sum(r["warned"] for r in falls) / len(falls), 4) if falls else None,
        "warned_before_start_share": round(len(before) / len(falls), 4) if falls else None,
        "median_lead_s": round(float(np.median(leads)), 2) if leads else None,
        "falls_with_alarm": len(with_alarm),
        "warned_before_alarm_share": round(len(over) / len(with_alarm), 4) if with_alarm else None,
        "median_lead_over_alarm_s": round(float(np.median(over)), 2) if over else None,
        "adl_videos": len(adl), "adl_hours": round(sum(r["duration_s"] for r in adl) / 3600, 3),
        "adl_warnings_per_hour": per_hour(adl),
        "hard_neg_videos": len(hard), "hard_neg_hours": round(sum(r["duration_s"] for r in hard) / 3600, 3),
        "hard_neg_warnings_per_hour": per_hour(hard),
    }
