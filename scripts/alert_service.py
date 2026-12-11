#!/usr/bin/env python
"""Step 7: send alerts and run the "I'm going" escalation ladder for everything in runs/events.jsonl.

    # 1) try it with no accounts at all: everything is printed (dry run), a fake fall is injected
    python scripts/alert_service.py --dry-run --test fall

    # 2) real alerts: fill in .env and configs/contacts.yaml (see docs/alerts.md), then in a second terminal
    #    next to scripts/demo_live.py (or use demo_live.py --alerts to run both in one window)
    python scripts/alert_service.py

    # find the Telegram chat ids of everyone who sent /start to your bot
    python scripts/alert_service.py --telegram-ids

Console commands while it runs: go N [name] | pass N [name] | done N [name] | false N [name]
                                rate N green|amber|red | list
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import _bootstrap  # noqa: F401

from falldet.alerts import TelegramChannel, load_dotenv
from falldet.alerts.app import create_service

TEST_EVENTS = {
    "fall": {"kind": "alert", "case_id": 1, "key": 3, "priority": "high", "reason": "confident fall, no answer",
             "zone": "floor", "severity": 82, "band": "red", "severity_reason": "lying still, no answer for 40 s"},
    "fall_amber": {"kind": "alert", "case_id": 1, "key": 3, "priority": "medium", "reason": "says okay, still on the floor",
                   "zone": "floor", "severity": 48, "band": "amber", "severity_reason": "down 30 s, talking"},
    "bed_exit": {"kind": "warning", "type": "bed_exit", "key": -1, "bed": "bed1", "priority": "high",
                 "reason": "left bed1 at night"},
    "unsteady": {"kind": "warning", "type": "unsteady", "key": 2, "priority": "medium", "reason": "leaning, may fall"},
}


def telegram_ids() -> None:
    load_dotenv()
    tg = TelegramChannel()
    if tg.dry_run:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set (put it in .env)")
    seen = {}
    for u in tg.poll(timeout=1):
        seen[u["chat_id"]] = u["name"]
    if not seen:
        print("No messages yet. Open your bot in Telegram, press Start (or send /start), then run this again.")
    for chat, name in seen.items():
        print(f"{name}: telegram: \"{chat}\"")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/alerts.yaml")
    ap.add_argument("--contacts", default="configs/contacts.yaml")
    ap.add_argument("--events", type=Path, default=Path("runs/events.jsonl"))
    ap.add_argument("--dry-run", action="store_true", help="print every message instead of sending")
    ap.add_argument("--from-start", action="store_true", help="also handle events already in the file (default: only new ones)")
    ap.add_argument("--test", choices=sorted(TEST_EVENTS), help="append one fake event to the events file after start")
    ap.add_argument("--no-web", action="store_true", help="no web server for the WhatsApp / e-mail links")
    ap.add_argument("--no-alarm", action="store_true", help="no alarm sound")
    ap.add_argument("--telegram-ids", action="store_true", help="list chat ids of people who messaged the bot, then exit")
    args = ap.parse_args()
    if args.telegram_ids:
        return telegram_ids()

    service, web = create_service(args.config, args.contacts, args.events, args.dry_run, args.from_start,
                                  web=not args.no_web, alarm=not args.no_alarm)
    if web:
        web.start()
    if args.test:
        args.events.parent.mkdir(parents=True, exist_ok=True)
        ev = TEST_EVENTS[args.test] | {"camera": "room1", "run": f"test-{int(time.time())}", "t": 0.0,
                                       "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(args.events, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")
    logging.getLogger(__name__).info("watching %s | type 'list' or 'go N name' | Ctrl+C to stop", args.events)
    try:
        service.run()
    except KeyboardInterrupt:
        pass
    finally:
        if web:
            web.stop()


if __name__ == "__main__":
    main()
