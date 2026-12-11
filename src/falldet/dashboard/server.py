"""Step 8: the nurse dashboard, served by the step 7 alert service's web server.

    GET  /                      the dashboard page (live, history, daily report, false alarms)
    GET  /api/live              cameras + open incidents + contacts (polled every 2 s)
    GET  /api/history?days=14   one row per day for the trend charts
    GET  /api/report?day=...    daily report numbers
    GET  /api/incidents?days=N  incident list;  /incidents.csv  the same as a spreadsheet
    GET  /report/<day>          printable daily handover report
    GET  /img/snap/<file>       alert snapshot;  /img/live/<camera>.jpg  latest privacy-filtered frame
    POST /api/act               incident, contact, action  (I'm going / pass / resolved / false alarm / rating)

Every page here asks for ``DASHBOARD_PASSWORD`` when it is set in .env.
"""

from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path

from ..alerts.message import ACTIONS, BUTTON_TEXT
from . import data

STATIC = Path(__file__).parent / "static"


def _json(obj, status: int = 200):
    return status, "application/json", json.dumps(obj).encode()


def _file(path: Path, ctype: str):
    try:
        return 200, ctype, path.read_bytes()
    except (FileNotFoundError, PermissionError):
        return 404, "text/plain", b"not found"


class Dashboard:
    def __init__(self, service, runs: str | Path = "runs", risk_days: float = 7.0, risk_weights: dict | None = None) -> None:
        self.service = service
        self.runs = Path(runs)
        self.alerts_dir = service.out if service is not None else self.runs / "alerts"
        self.rooms = (service.cfg.get("rooms") if service is not None else None) or {}
        self.risk_days, self.risk_weights = risk_days, risk_weights

    def attach(self, web) -> None:
        r = web.route
        r("GET", r"/", lambda q, m: _file(STATIC / "index.html", "text/html; charset=utf-8"), auth=True)
        r("GET", r"/api/live", self.api_live, auth=True)
        r("GET", r"/api/history", self.api_history, auth=True)
        r("GET", r"/api/report", self.api_report, auth=True)
        r("GET", r"/api/incidents", self.api_incidents, auth=True)
        r("GET", r"/incidents\.csv", self.csv, auth=True)
        r("GET", r"/report/(\d{4}-\d{2}-\d{2})", self.report_page, auth=True)
        r("GET", r"/img/snap/([\w.-]+\.jpg)", self.snap, auth=True)
        r("GET", r"/img/live/([\w.-]+)\.jpg", self.live_img, auth=True)
        r("POST", r"/api/act", self.api_act, auth=True)

    # ------------------------------------------------------------------ data
    def name(self, key: str | None) -> str | None:
        people = self.service.contacts.people if self.service is not None else {}
        return people[key].name if key in people else key

    def incidents(self) -> list[dict]:
        incs = data.load_incidents(self.alerts_dir, self.rooms)
        for i in incs:
            img = i.get("image")
            i["image_url"] = f"/img/snap/{Path(img).name}" if img else None
            i["responder_name"], i["closed_by_name"] = self.name(i.get("responder")), self.name(i.get("closed_by"))
        return incs

    def report(self, day: str) -> dict:
        rep = data.daily_report(self.incidents(), day)
        for r in rep["responders"]:
            r["name"] = self.name(r["contact"])
        return rep

    def api_live(self, req, m):
        incs = self.incidents()
        open_now = [i for i in incs if i.get("state") in ("open", "accepted")]
        risk = data.risk_scores(self.runs / "risk", self.risk_days, self.risk_weights)
        cams = data.live_status(self.runs / "status")
        for c in cams:
            c["room_name"] = self.rooms.get(c.get("camera"), c.get("room"))
            c["risk"] = risk.get(c.get("camera"))
        people = self.service.contacts.people if self.service is not None else {}
        today = data.daily_report(incs, dt.date.today().isoformat())["summary"]
        return _json({"cameras": cams, "open": open_now, "today": today, "risk": risk,
                      "contacts": [{"key": k, "name": c.label} for k, c in people.items()],
                      "buttons": BUTTON_TEXT, "can_act": self.service is not None})

    def api_history(self, req, m):
        days = max(1, min(90, int(req.query.get("days", 14))))
        incs = self.incidents()
        start = (dt.date.today() - dt.timedelta(days=days - 1)).isoformat()
        period = [i for i in incs if i["day"] >= start]
        by_hour = [0] * 24
        for i in period:
            if i.get("type") in data.ALERT_TYPES and i.get("opened"):
                by_hour[dt.datetime.fromtimestamp(i["opened"]).hour] += 1
        return _json({"days": data.history(incs, days), "summary": data.summarize(period), "by_hour": by_hour})

    def api_report(self, req, m):
        day = req.query.get("day") or dt.date.today().isoformat()
        return _json(self.report(day))

    def api_incidents(self, req, m):
        days = max(1, min(365, int(req.query.get("days", 7))))
        start = (dt.date.today() - dt.timedelta(days=days - 1)).isoformat()
        incs = [i for i in self.incidents() if i["day"] >= start]
        if req.query.get("state"):
            incs = [i for i in incs if i.get("state") == req.query["state"]]
        return _json(list(reversed(incs)))

    def csv(self, req, m):
        return 200, "text/csv; charset=utf-8", data.to_csv(self.incidents()).encode(), \
            {"Content-Disposition": "attachment; filename=incidents.csv"}

    def snap(self, req, m):
        return _file(self.runs / "snapshots" / m[1], "image/jpeg")

    def live_img(self, req, m):
        return _file(self.runs / "status" / f"{m[1]}.jpg", "image/jpeg")

    def api_act(self, req, m):
        if self.service is None:
            return _json({"ok": False, "reply": "read-only dashboard: start scripts/alert_service.py to answer"}, 409)
        f = req.form
        contact, action = f.get("contact", ""), f.get("action", "")
        if contact not in self.service.contacts or action not in ACTIONS:
            return _json({"ok": False, "reply": "choose who you are first"}, 400)
        reply = self.service.act(f.get("incident"), contact, action, via="dashboard")
        return _json({"ok": True, "reply": reply})

    # ------------------------------------------------------------------ printable report
    def report_page(self, req, m):
        return 200, "text/html; charset=utf-8", render_report(self.report(m[1])).encode()


def _fmt_s(x) -> str:
    if x is None:
        return "-"
    return f"{x:.0f} s" if x < 120 else f"{x / 60:.1f} min"


def render_report(rep: dict) -> str:
    """Daily handover report as a standalone, printable HTML page."""
    s = rep["summary"]
    e = html.escape
    rate = "-" if s["false_alarm_rate"] is None else f"{100 * s['false_alarm_rate']:.0f}%"
    tiles = [("Alerts", s["alerts"]), ("Falls", s["falls"]), ("Bed exits", s["bed_exits"]),
             ("False alarms", f"{s['false_alarms']} ({rate})"), ("Median response", _fmt_s(s["response"]["median"])),
             ("Slowest response", _fmt_s(s["response"]["max"])), ("Escalated", s["escalated"]),
             ("Notices", s["notices"])]
    rows = "".join(
        f"<tr><td>{e(r['room'])}</td><td>{r['alerts']}</td><td>{r['falls']}</td><td>{r['bed_exits']}</td>"
        f"<td>{r['false_alarms']}</td><td>{_fmt_s(r['response']['median'])}</td><td>{r['escalated']}</td></tr>"
        for r in rep["rooms"])
    inc_rows = "".join(
        f"<tr><td>#{i['incident']}</td><td>{e(str(i.get('time') or '')[-8:])}</td><td>{e(i['room'])}</td>"
        f"<td>{e(i.get('type', '').replace('_', ' '))}</td><td>{'' if i.get('severity') is None else i['severity']}"
        f" {e(str(i.get('band') or ''))}</td><td>{e(str(i.get('state', '')).replace('_', ' '))}</td>"
        f"<td>{e(str(i.get('responder_name') or i.get('responder') or '-'))}</td><td>{_fmt_s(i.get('response_s'))}</td>"
        f"<td>{e(str(i.get('reason') or ''))}</td></tr>"
        for i in rep["incidents"])
    resp = "".join(f"<tr><td>{e(r.get('name') or r['contact'])}</td><td>{r['n']}</td><td>{_fmt_s(r['median'])}</td><td>{_fmt_s(r['max'])}</td></tr>"
                   for r in rep["responders"])
    peak = max(rep["by_hour"]) or 1
    hours = "".join(f"<div class='h' title='{h:02d}:00 - {c} alert(s)'><div style='height:{60 * c / peak:.0f}px'></div>"
                    f"<span>{h:02d}</span></div>" for h, c in enumerate(rep["by_hour"]))
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Daily report {e(rep['day'])}</title><style>
body{{font-family:system-ui,sans-serif;color:#191919;max-width:60rem;margin:1.5rem auto;padding:0 1rem}}
h1{{font-size:1.4rem}} h2{{font-size:1.05rem;margin-top:1.6rem}}
.tiles{{display:grid;grid-template-columns:repeat(4,1fr);gap:.6rem}}
.tile{{border:1px solid #e7e7e7;border-radius:.5rem;padding:.6rem}} .tile b{{display:block;font-size:1.4rem}}
.tile span{{color:#666;font-size:.85rem}}
table{{border-collapse:collapse;width:100%;font-size:.88rem}} th,td{{border-bottom:1px solid #e7e7e7;padding:.3rem .4rem;text-align:left}}
th{{color:#666;font-weight:600}} .hours{{display:flex;align-items:flex-end;gap:2px;height:80px}}
.h{{flex:1;display:flex;flex-direction:column;justify-content:flex-end;align-items:center}}
.h div{{width:100%;background:#257de0;border-radius:3px 3px 0 0}} .h span{{font-size:.6rem;color:#666}}
@media print{{button{{display:none}}}}</style></head><body>
<h1>Fall alerts: daily report, {e(rep['day'])}</h1><button onclick="print()">Print</button>
<div class="tiles">{''.join(f"<div class='tile'><b>{e(str(v))}</b><span>{e(k)}</span></div>" for k, v in tiles)}</div>
<h2>Alerts by hour</h2><div class="hours">{hours}</div>
<h2>By room</h2><table><tr><th>Room</th><th>Alerts</th><th>Falls</th><th>Bed exits</th><th>False alarms</th>
<th>Median response</th><th>Escalated</th></tr>{rows or "<tr><td colspan=7>No alerts</td></tr>"}</table>
<h2>Who responded</h2><table><tr><th>Staff</th><th>Accepted</th><th>Median response</th><th>Slowest</th></tr>
{resp or "<tr><td colspan=4>-</td></tr>"}</table>
<h2>All incidents</h2><table><tr><th>#</th><th>Time</th><th>Room</th><th>Type</th><th>Severity</th><th>Outcome</th>
<th>Responder</th><th>Response</th><th>Reason</th></tr>{inc_rows or "<tr><td colspan=9>None</td></tr>"}</table>
<p style="color:#666;font-size:.8rem">Response = time from the alert to "I'm going". False-alarm rate = false alarms /
(resolved + false alarms). Generated by falldet.</p></body></html>"""
