"""Where the severity model's training labels come from.

No public fall dataset has severity labels, and AKASH is not recording one.
So the model is trained by **weak supervision**, in two stages:

1. **Expert teacher** (:func:`expert_severity`). Rules written from fall-care
   guidance turn a situation into a target 0..1. They are not a linear sum:
   they contain hard overrides ("silent, still and lying = possible
   unconsciousness = at least 0.8", "on the floor 5+ minutes = long lie").
   Situations come from :func:`sample_situations`: the fall itself (drop
   speed, drop height, head speed) is taken from **real fall clips** of the
   public datasets when their YOLO-pose keypoint cache is given
   (:func:`dataset_kinematics`), otherwise from a parametric stand-in; what
   happens after the fall (lying, moving, time down, get-up attempts, zone,
   voice answer) is sampled from four outcomes: got up quickly / down but
   talking / cannot get up / unresponsive.
   The monotone model then distils the rules into one smooth, explainable score.

2. **Nurse feedback** (:func:`load_feedback`). Every alert written to
   ``runs/events.jsonl`` carries its raw severity features. When a nurse rates
   an event (``"nurse_severity": "green" | "amber" | "red"`` or 0..100; the
   step 7 alert service saves it to ``runs/alerts/feedback.jsonl``), ``scripts/train_severity.py --feedback`` fine-tunes
   the model on those ratings with a high weight. This is how the score adapts
   to one ward.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .features import FEATURES, ZONE_RISK, fall_kinematics, normalize, vector

log = logging.getLogger(__name__)

RATING_TARGET = {"green": 0.2, "amber": 0.55, "red": 0.85}
OUTCOMES = {  # what happens after the fall: share of sampled situations
    "got_up": 0.30,
    "down_talking": 0.30,
    "cannot_get_up": 0.25,
    "unresponsive": 0.15,
}


def expert_severity(f: dict[str, float]) -> float:
    """Rule-based target severity (0..1) from normalised features."""
    impact = 0.08 * f["drop_speed"] + 0.06 * f["drop_height"] + 0.14 * f["head_speed"] + 0.08 * f["zone_risk"]
    down = f["lying"] * (0.10 + 0.25 * f["time_down"]) + 0.12 * f["failed_getup"]
    response = 0.22 * f["voice_distress"] + 0.30 * f["unresponsive"] * f["lying"]
    s = 0.05 + impact + down + response
    if f["unresponsive"] > 0.6 and f["lying"] > 0.5:  # silent, still, lying: possible loss of consciousness
        s = max(s, 0.80)
    if f["head_speed"] > 0.7 and f["still_lying"] > 0.6:  # head-first fall, then not moving
        s = max(s, 0.75)
    if f["time_down"] > 0.84 and f["lying"] > 0.5:  # long lie: 5+ minutes on the floor
        s = max(s, 0.75)
    if f["voice_distress"] == 0.0 and f["lying"] < 0.3 and f["time_down"] < 0.3:  # said okay and got up fast
        s = min(s, 0.30)
    return float(np.clip(s, 0.0, 1.0))


def parametric_kinematics(rng: np.random.Generator, n: int) -> list[dict]:
    """Stand-in for real fall kinematics (hips ~1.5-3 bh/s, ~0.4-0.6 bh drop) when no keypoint cache is given."""
    return [{
        "drop_speed": float(rng.gamma(6.0, 0.33)),
        "drop_height": float(np.clip(rng.normal(0.45, 0.15), 0.05, 0.9)),
        "head_speed": float(rng.gamma(5.0, 0.45)),
    } for _ in range(n)]


def _after_fall(outcome: str, rng: np.random.Generator) -> dict:
    u = rng.uniform
    if outcome == "got_up":
        return {"lying": u(0, 0.4), "motion": u(0.2, 0.8), "time_down_s": u(2, 40), "failed_getups": int(rng.integers(0, 2)),
                "voice": rng.choice(["okay", "okay", "none", "unclear"])}
    if outcome == "down_talking":
        return {"lying": u(0.5, 1), "motion": u(0.05, 0.5), "time_down_s": rng.lognormal(np.log(60), 1.0),
                "failed_getups": int(rng.integers(0, 2)), "voice": rng.choice(["okay", "help", "none", "unclear"])}
    if outcome == "cannot_get_up":
        return {"lying": u(0.6, 1), "motion": u(0.05, 0.4), "time_down_s": rng.lognormal(np.log(120), 1.0),
                "failed_getups": int(rng.integers(1, 4)), "voice": rng.choice(["help", "help", "none", "unclear"])}
    return {"lying": u(0.8, 1), "motion": u(0.0, 0.08), "time_down_s": rng.lognormal(np.log(60), 1.0),  # unresponsive
            "failed_getups": 0, "voice": rng.choice(["silence", "silence", "none"])}


def sample_situations(n: int, kinematics: list[dict] | None = None, seed: int = 0, noise: float = 0.04,
                      zone_risk: dict | None = None) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """``n`` (features, expert target, raw) triples. Real fall kinematics are reused with small jitter."""
    rng = np.random.default_rng(seed)
    bank = kinematics or parametric_kinematics(rng, 500)
    names, probs = list(OUTCOMES), np.array(list(OUTCOMES.values()))
    zones = list(ZONE_RISK)
    X, y, raws = [], [], []
    for _ in range(n):
        k = bank[rng.integers(len(bank))]
        kin = {key: max(0.0, v * rng.uniform(0.85, 1.15)) for key, v in k.items()}
        raw = kin | _after_fall(str(rng.choice(names, p=probs / probs.sum())), rng) | {"zone": str(rng.choice(zones))}
        raw["voice"] = str(raw["voice"])
        f = normalize(raw, zone_risk)
        X.append(vector(f))
        y.append(float(np.clip(expert_severity(f) + rng.normal(0, noise), 0.01, 0.99)))
        raws.append(raw)
    return np.array(X), np.array(y), raws


def dataset_kinematics(records, keypoint_dir: str | Path, fps: float, pre_s: float = 3.0, min_conf: float = 0.3) -> list[dict]:
    """Fall kinematics of every fall video that has a cached keypoint file (``(T, 17, 3)``, image-normalised).

    The window is the ``pre_s`` seconds before the end of the first second of
    the annotated fall segment, as in the live monitor (which looks back
    ``pre_s`` from the alarm).
    """
    out = []
    for r in records:
        if not r.has_fall or not r.fall_segments:
            continue
        path = Path(keypoint_dir) / f"{r.uid}.npy"
        if not path.exists():
            continue
        k = np.load(path)
        end = min(len(k), int((r.fall_segments[0][0] + 1.0) * fps))
        sl = k[max(0, end - int(pre_s * fps)) : end]
        hips, heads = sl[:, (11, 12)], sl[:, (0, 1, 2, 3, 4)]
        ok = (hips[..., 2] >= min_conf).any(1) & (heads[..., 2] >= min_conf).any(1)
        if ok.sum() < 5:
            continue

        def mean_y(a):
            w = (a[..., 2] >= min_conf).astype(np.float64)
            return (a[..., 1] * w).sum(1) / np.maximum(w.sum(1), 1)

        vis = sl[..., 2] >= min_conf
        ys = np.where(vis, sl[..., 1], np.nan)
        height = np.nanmax(np.nanmax(ys, 1) - np.nanmin(ys, 1)) * 1.1  # keypoint extent ~ 0.9 of the box
        t = np.arange(len(sl))[ok] / fps
        out.append(fall_kinematics(t, mean_y(hips)[ok], mean_y(heads)[ok], float(height)) | {"uid": r.uid})
    log.info("fall kinematics from %d real fall videos", len(out))
    return [{k: v for k, v in d.items() if k != "uid"} for d in out]


def load_feedback(path: str | Path, zone_risk: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Nurse-rated events from an events.jsonl -> (features, target)."""
    X, y = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        rating, raw = e.get("nurse_severity"), e.get("severity_features")
        if rating is None or not raw:
            continue
        target = RATING_TARGET.get(rating) if isinstance(rating, str) else float(rating) / 100.0
        if target is None:
            continue
        X.append(vector(normalize(raw, zone_risk)))
        y.append(float(np.clip(target, 0.01, 0.99)))
    return np.array(X).reshape(-1, len(FEATURES)), np.array(y)
