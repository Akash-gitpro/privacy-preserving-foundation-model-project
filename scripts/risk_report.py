#!/usr/bin/env python
"""Fall-risk report for each camera / room from the measurements the live demo collected.

    python scripts/risk_report.py                         # every runs/risk/*.jsonl, last 7 days
    python scripts/risk_report.py --camera room1 --days 14
    python scripts/risk_report.py --json results/risk.json

Shows the score 0-100, its band and reason, what it rests on (walks, chair rises),
the measured values and one score per day (is the resident getting worse?).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from falldet.risk import RiskStore


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=Path("runs/risk"))
    ap.add_argument("--camera", help="only this camera (file name without .jsonl)")
    ap.add_argument("--days", type=float, help="period (default: days in configs/risk.yaml, else 7)")
    ap.add_argument("--config", default="configs/risk.yaml")
    ap.add_argument("--json", type=Path, help="also write the report here")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8")) if Path(args.config).exists() else {}
    days = args.days or cfg.get("days", 7)
    files = [args.dir / f"{args.camera}.jsonl"] if args.camera else sorted(args.dir.glob("*.jsonl"))
    report = {}
    for f in files:
        if not f.exists():
            print(f"{f}: no measurements yet (run scripts/demo_live.py with this camera first)")
            continue
        store = RiskStore(f)
        r = store.score(days, cfg.get("weights"))
        r["daily"] = store.daily(max(days, 14), cfg.get("weights"))
        report[f.stem] = r
        band = (r["band"] or "-").upper()
        print(f"\n== {f.stem}: fall risk {r['score'] if r['score'] is not None else '-'} {band} | {r['reason']}")
        print(f"   based on {r['n_walks']} walks and {r['n_rises']} chair rises over {r['days']} day(s)")
        for k, v in r["values"].items():
            print(f"   {k:16s} {v}")
        for d in r["daily"]:
            print(f"   {d['day']}  {d['score'] if d['score'] is not None else '-':>4}  {d['band'] or ''}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
