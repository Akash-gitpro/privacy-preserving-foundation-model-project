"""Triage: turn (probability, uncertainty) into one of three actions.

``no_fall``    p < t_low                       nothing happens
``uncertain``  t_low <= p, but not confident   ask the person "Are you okay?" first (voice check)
``confident``  p >= t_high and std <= u_max    alert staff at once (voice check still runs for information)

Thresholds are chosen on **validation** clips:

* ``t_low``  the highest threshold that still catches ``target_recall`` of the
  fall clips: missing a fall is the worst error, so the net is wide.
* ``t_high`` the lowest threshold at which clips that pass it (with low
  uncertainty) are falls at least ``target_precision`` of the time.

So only clearly-sure cases skip the question, and everything doubtful gets a
quick check instead of waking a nurse. The report gives how many clips each
band takes and how accurate the automatic decisions are.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

NO_FALL, UNCERTAIN, CONFIDENT = "no_fall", "uncertain", "confident"


@dataclass
class TriagePolicy:
    t_low: float = 0.5
    t_high: float = 0.9
    u_max: float = 0.15

    def decide(self, p: float, u: float = 0.0) -> str:
        if p < self.t_low:
            return NO_FALL
        return CONFIDENT if p >= self.t_high and u <= self.u_max else UNCERTAIN

    def to_dict(self) -> dict:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d: dict | None) -> TriagePolicy:
        return cls(**{k: float(v) for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


def fit_policy(p: np.ndarray, u: np.ndarray, y: np.ndarray, target_recall: float = 0.97,
               target_precision: float = 0.95, u_max: float = 0.15, min_support: int = 5) -> TriagePolicy:
    """Choose ``t_low`` / ``t_high`` on validation clips (see module docstring)."""
    p, u, y = np.asarray(p, float), np.asarray(u, float), np.asarray(y, int)
    grid = np.round(np.arange(0.05, 0.991, 0.01), 2)
    t_low = 0.5
    if y.sum():
        ok = [t for t in grid if (p[y == 1] >= t).mean() >= target_recall]
        t_low = float(min(max(ok), 0.5)) if ok else 0.05
    t_high = 1.01  # unreachable: no clip is confident enough to skip the voice check
    for t in grid[grid >= t_low]:
        sel = (p >= t) & (u <= u_max)
        if sel.sum() >= min_support and y[sel].mean() >= target_precision:
            t_high = float(t)
            break
    return TriagePolicy(t_low, max(t_high, t_low), u_max)


def triage_report(policy: TriagePolicy, p: np.ndarray, u: np.ndarray, y: np.ndarray) -> dict:
    """Share of clips per band and how good the automatic decisions are."""
    p, u, y = np.asarray(p, float), np.asarray(u, float), np.asarray(y, int)
    d = np.array([policy.decide(a, b) for a, b in zip(p, u, strict=True)]) if len(p) else np.array([])
    n, falls = max(1, len(y)), max(1, int(y.sum()))

    def frac(mask) -> float:
        return round(float(mask.sum()) / n, 4)

    conf, unc, none = d == CONFIDENT, d == UNCERTAIN, d == NO_FALL
    return {
        "confident_share": frac(conf), "uncertain_share": frac(unc), "no_fall_share": frac(none),
        "confident_precision": round(float(y[conf].mean()), 4) if conf.any() else None,
        "fall_recall_any_alarm": round(float((~none & (y == 1)).sum()) / falls, 4),  # caught by either band
        "fall_recall_confident": round(float((conf & (y == 1)).sum()) / falls, 4),
        "missed_falls": int((none & (y == 1)).sum()),
        "no_fall_clips_sent_to_voice_check": int((unc & (y == 0)).sum()),
        "no_fall_clips_alerted_directly": int((conf & (y == 0)).sum()),
    }
