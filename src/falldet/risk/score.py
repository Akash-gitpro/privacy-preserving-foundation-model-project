"""Slow fall-risk score 0-100 per room, from days of passive measurements.

This is the long-term part of fall prevention: not "is someone falling now"
but "is this resident becoming more likely to fall this week", so staff can
act early (walking aid, physiotherapy, bed alarm on, medication review).

Each factor is scaled 0..1 between a "no concern" and a "high concern" value,
using cut-offs that clinicians use for the same measurements:

================  ===========================  ========  ==========  ======
factor            source                       0 at      1 at        weight
================  ===========================  ========  ==========  ======
slow gait         median walking speed         1.0 m/s   0.4 m/s     0.25
irregular steps   median step-time CV          0.03      0.10        0.15
slow cadence      median steps / minute        105       75          0.05
trunk sway        median trunk-angle std       3 deg     10 deg      0.05
slow chair rise   median sit-to-stand time     1.5 s     4.0 s       0.20
near-falls        unsteady warnings per day    0         3           0.10
falls             fall alerts in the period    0         1           0.20
================  ===========================  ========  ==========  ======

Only factors with data count; the weights of the others are spread over them,
and the report says how many walks and chair rises the score rests on. Bands:
low < 30 <= moderate < 60 <= high.

The weights are a documented starting point, not fitted: no public video
dataset follows residents until they fall. ``weights:`` in configs/risk.yaml
can change them; with a ward's own history (who fell later) they can be fitted
like the severity model.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

FACTORS = {  # name: (measurement, statistic source, value at 0, value at 1, weight, phrase)
    "slow_gait": ("walk", "speed_mps", 1.0, 0.4, 0.25, "walks slowly ({:.2f} m/s)"),
    "irregular_steps": ("walk", "step_cv", 0.03, 0.10, 0.15, "irregular steps (variability {:.0%})"),
    "slow_cadence": ("walk", "cadence", 105, 75, 0.05, "short, slow steps ({:.0f}/min)"),
    "trunk_sway": ("walk", "sway_deg", 3.0, 10.0, 0.05, "sways while walking ({:.1f} deg)"),
    "slow_chair_rise": ("sit_to_stand", "rise_s", 1.5, 4.0, 0.20, "slow to stand up ({:.1f} s)"),
    "near_falls": ("warning", "per_day", 0.0, 3.0, 0.10, "{:.1f} unsteady moments a day"),
    "falls": ("fall", "count", 0.0, 1.0, 0.20, "{:.0f} fall(s) recorded"),
}
LOW, MODERATE, HIGH = "low", "moderate", "high"


def _scale(v: float, a: float, b: float) -> float:
    return float(np.clip((v - a) / (b - a), 0.0, 1.0))


def fall_risk(records: list[dict], days: float, weights: dict | None = None) -> dict:
    """Score from measurement / warning / fall records (``kind`` = walk | sit_to_stand | warning | fall)."""
    walks = [r for r in records if r["kind"] == "walk"]
    rises = [r for r in records if r["kind"] == "sit_to_stand"]
    values: dict[str, float] = {}
    for name, (kind, stat, *_rest) in FACTORS.items():
        if kind in ("walk", "sit_to_stand"):
            xs = [r[stat] for r in (walks if kind == "walk" else rises) if stat in r]
            if xs:
                values[name] = float(np.median(xs))
        elif kind == "warning":
            values[name] = sum(r["kind"] == "warning" and r.get("type") == "unsteady" for r in records) / max(days, 1.0)
        else:
            values[name] = float(sum(r["kind"] == "fall" for r in records))
    w = {n: (weights or {}).get(n, FACTORS[n][4]) for n in values}
    total_w = sum(w.values())
    parts = {n: w[n] * _scale(values[n], FACTORS[n][2], FACTORS[n][3]) for n in values}
    score = int(round(100 * sum(parts.values()) / total_w)) if total_w and (walks or rises) else None
    top = [n for n in sorted(parts, key=parts.get, reverse=True)[:2] if parts[n] > 0.02 * total_w]
    return {
        "score": score,
        "band": None if score is None else HIGH if score >= 60 else MODERATE if score >= 30 else LOW,
        "reason": ("not enough walking or chair rises seen yet" if score is None
                   else "; ".join(FACTORS[n][5].format(values[n]) for n in top) or "no warning signs"),
        "values": {n: round(v, 3) for n, v in values.items()},
        "n_walks": len(walks),
        "n_rises": len(rises),
        "days": round(days, 2),
    }


class RiskStore:
    """Append-only JSONL of measurements, warnings and falls for one camera; scored over the last ``days``."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, record: dict, wall: float | None = None) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record | {"wall": round(wall if wall is not None else time.time(), 1)}) + "\n")

    def records(self, days: float = 7.0, now: float | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        now = now if now is not None else time.time()
        out = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [r for r in out if now - r.get("wall", now) <= days * 86400]

    def score(self, days: float = 7.0, weights: dict | None = None, now: float | None = None) -> dict:
        recs = self.records(days, now)
        span = (max(r["wall"] for r in recs) - min(r["wall"] for r in recs)) / 86400 if recs else 0.0
        return fall_risk(recs, max(span, 1.0), weights)

    def daily(self, days: float = 14.0, weights: dict | None = None, now: float | None = None) -> list[dict]:
        """One score per calendar day (trend: is the resident getting worse?)."""
        by_day: dict[str, list[dict]] = {}
        for r in self.records(days, now):
            by_day.setdefault(time.strftime("%Y-%m-%d", time.localtime(r["wall"])), []).append(r)
        return [{"day": d} | fall_risk(rs, 1.0, weights) for d, rs in sorted(by_day.items())]
