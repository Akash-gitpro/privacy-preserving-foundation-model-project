#!/usr/bin/env python
"""Step 8: daily handover report from runs/alerts (works without the alert service running).

    python scripts/daily_report.py                        # today, printed + runs/reports/<day>.html
    python scripts/daily_report.py --day 2026-12-11
    python scripts/daily_report.py --days 14 --json results/alerts_14d.json   # trend for the evaluation chapter

Response = time from the alert to "I'm going"; false-alarm rate = false alarms / (resolved + false alarms).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from falldet.alerts.settings import load_alert_config
from falldet.dashboard import daily_report, history, load_incidents, render_report, summarize


def fmt(x) -> str:
    return "-" if x is None else f"{x:.0f} s" if x < 120 else f"{x / 60:.1f} min"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alerts-dir", type=Path, default=Path("runs/alerts"))
    ap.add_argument("--config", default="configs/alerts.yaml", help="for the room names")
    ap.add_argument("--day", default=dt.date.today().isoformat())
    ap.add_argument("--days", type=int, default=14, help="length of the trend table")
    ap.add_argument("--out", type=Path, default=Path("runs/reports"), help="the HTML report goes here")
    ap.add_argument("--json", type=Path, help="also write report + trend as JSON")
    args = ap.parse_args()

    incs = load_incidents(args.alerts_dir, load_alert_config(args.config).get("rooms"))
    rep = daily_report(incs, args.day)
    s = rep["summary"]
    rate = "-" if s["false_alarm_rate"] is None else f"{100 * s['false_alarm_rate']:.0f}%"
    print(f"== {args.day}: {s['alerts']} alerts ({s['falls']} falls, {s['bed_exits']} bed exits), {s['notices']} notices")
    print(f"   false alarms {s['false_alarms']} ({rate}) | escalated {s['escalated']} | reminders {s['reminders']}")
    r = s["response"]
    print(f"   time to \"I'm going\": median {fmt(r['median'])}, 90% within {fmt(r['p90'])}, slowest {fmt(r['max'])} (n={r['n']})")
    for room in rep["rooms"]:
        print(f"   {room['room']:24s} alerts {room['alerts']:3d}  false {room['false_alarms']:3d}  median {fmt(room['response']['median'])}")
    print(f"\n   last {args.days} days:")
    trend = history(incs, args.days, args.day)
    for d in trend:
        print(f"   {d['day']}  alerts {d['alerts']:3d}  real {d['genuine']:3d}  false {d['false_alarms']:3d}  "
              f"median response {fmt(d['median_response_s'])}")
    args.out.mkdir(parents=True, exist_ok=True)
    html_path = args.out / f"{args.day}.html"
    html_path.write_text(render_report(rep), encoding="utf-8")
    print(f"\n   report: {html_path}  (open in a browser, Print -> Save as PDF)")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        start = trend[0]["day"]
        period = summarize([i for i in incs if start <= i["day"] <= args.day])
        args.json.write_text(json.dumps({"day": rep | {"incidents": len(rep["incidents"])}, "trend": trend,
                                         "period": period}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
