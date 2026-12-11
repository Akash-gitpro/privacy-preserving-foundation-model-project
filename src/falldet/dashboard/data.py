"""Numbers behind the dashboard and the daily report, computed from the files steps 6-7 write.

``runs/alerts/incidents.json``  one record per incident (step 7 alert service)
``runs/status/<camera>.json``   live state of each camera (``scripts/demo_live.py``, see :mod:`.status`)
``runs/risk/<camera>.jsonl``    fall-risk measurements (step 6)

Everything here is plain functions on lists of dicts, so it is easy to test and
to reuse for the printed report (``scripts/daily_report.py``).
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import statistics
import time
from pathlib import Path

ALERT_TYPES = ("fall", "bed_exit")  # incidents that need someone to go (the ladder)
NOTICE_TYPES = ("bed_sit_up", "unsteady")
CSV_FIELDS = ("incident", "day", "time", "room", "type", "state", "severity", "band", "reason", "level", "reminders",
              "responder", "response_s", "resolve_s", "closed_by", "rating")


def day_of(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(ts)) if ts else ""


def response_s(inc: dict) -> float | None:
    """Seconds from the alert to "I'm going"."""
    if inc.get("accepted_at") is None or inc.get("opened") is None:
        return None
    return round(inc["accepted_at"] - inc["opened"], 1)


def resolve_s(inc: dict) -> float | None:
    if inc.get("state") != "resolved" or inc.get("closed_at") is None:
        return None
    return round(inc["closed_at"] - inc["opened"], 1)


def load_incidents(alerts_dir: str | Path = "runs/alerts", rooms: dict | None = None) -> list[dict]:
    """All incidents, oldest first, with ``day``, ``room``, ``response_s`` and ``resolve_s`` filled in."""
    p = Path(alerts_dir) / "incidents.json"
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return []
    out = []
    for inc in raw.values():
        inc = dict(inc)
        inc["day"] = day_of(inc.get("opened"))
        inc["room"] = (rooms or {}).get(inc.get("room") or "", inc.get("room")) or "unknown room"
        inc["response_s"], inc["resolve_s"] = response_s(inc), resolve_s(inc)
        out.append(inc)
    return sorted(out, key=lambda i: (i.get("opened") or 0, i["incident"]))


def _stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "median": None, "p90": None, "max": None, "mean": None}
    xs = sorted(xs)
    p90 = xs[min(len(xs) - 1, int(round(0.9 * (len(xs) - 1))))]
    return {"n": len(xs), "median": round(statistics.median(xs), 1), "p90": round(p90, 1), "max": round(xs[-1], 1),
            "mean": round(statistics.fmean(xs), 1)}


def summarize(incs: list[dict]) -> dict:
    """Counts, false-alarm rate and response times for a set of incidents."""
    alerts = [i for i in incs if i.get("type") in ALERT_TYPES]
    by_state = {s: sum(i.get("state") == s for i in alerts)
                for s in ("open", "accepted", "resolved", "false_alarm", "cancelled", "expired")}
    judged = by_state["resolved"] + by_state["false_alarm"]
    resp = [i["response_s"] for i in alerts if i.get("response_s") is not None]
    return {
        "alerts": len(alerts),
        "falls": sum(i.get("type") == "fall" for i in alerts),
        "bed_exits": sum(i.get("type") == "bed_exit" for i in alerts),
        "notices": sum(i.get("type") in NOTICE_TYPES for i in incs),
        "states": by_state,
        "false_alarms": by_state["false_alarm"],
        "false_alarm_rate": round(by_state["false_alarm"] / judged, 3) if judged else None,
        "escalated": sum((i.get("level") or 0) > 0 for i in alerts),
        "reminders": sum(i.get("reminders") or 0 for i in alerts),
        "red": sum(i.get("band") == "red" for i in alerts),
        "response": _stats(resp),
        "resolve": _stats([i["resolve_s"] for i in alerts if i.get("resolve_s") is not None]),
    }


def daily_report(incs: list[dict], day: str) -> dict:
    """Handover report for one day: totals, per room, per hour, per responder, and the incident list."""
    today = [i for i in incs if i["day"] == day]
    rooms = sorted({i["room"] for i in today})
    by_hour = [0] * 24
    for i in today:
        if i.get("type") in ALERT_TYPES and i.get("opened"):
            by_hour[time.localtime(i["opened"]).tm_hour] += 1
    responders: dict[str, list[float]] = {}
    for i in today:
        if i.get("responder") and i.get("response_s") is not None:
            responders.setdefault(i["responder"], []).append(i["response_s"])
    return {
        "day": day,
        "summary": summarize(today),
        "rooms": [{"room": r} | summarize([i for i in today if i["room"] == r]) for r in rooms],
        "by_hour": by_hour,
        "responders": [{"contact": k} | _stats(v) for k, v in sorted(responders.items())],
        "incidents": today,
    }


def history(incs: list[dict], days: int = 14, today: str | None = None) -> list[dict]:
    """One row per calendar day (oldest first, empty days included) for the trend charts."""
    end = dt.date.fromisoformat(today) if today else dt.date.today()
    out = []
    for k in range(days - 1, -1, -1):
        d = (end - dt.timedelta(days=k)).isoformat()
        s = summarize([i for i in incs if i["day"] == d])
        st = s["states"]
        out.append({"day": d, "alerts": s["alerts"], "false_alarms": st["false_alarm"], "cancelled": st["cancelled"],
                    "genuine": s["alerts"] - st["false_alarm"] - st["cancelled"],
                    "median_response_s": s["response"]["median"], "escalated": s["escalated"]})
    return out


def to_csv(incs: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, CSV_FIELDS, extrasaction="ignore")
    w.writeheader()
    for i in incs:
        w.writerow(i)
    return buf.getvalue()


def live_status(status_dir: str | Path = "runs/status", stale_s: float = 10.0, now: float | None = None) -> list[dict]:
    """Latest state of each camera; ``online`` is false when the demo has not written for ``stale_s``."""
    now = now if now is not None else time.time()
    out = []
    for p in sorted(Path(status_dir).glob("*.json")):
        try:
            s = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # being written right now; next poll
        s["online"] = now - s.get("wall", 0) <= stale_s
        s["age_s"] = round(now - s.get("wall", 0), 1)
        out.append(s)
    return out


def risk_scores(risk_dir: str | Path = "runs/risk", days: float = 7.0, weights: dict | None = None) -> dict[str, dict]:
    from ..risk import RiskStore

    out = {}
    for p in sorted(Path(risk_dir).glob("*.jsonl")):
        r = RiskStore(p).score(days, weights)
        out[p.stem] = {k: r[k] for k in ("score", "band", "reason", "n_walks", "n_rises")}
    return out
