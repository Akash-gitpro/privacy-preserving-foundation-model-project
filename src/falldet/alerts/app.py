"""Build the whole alert service from configs/alerts.yaml, configs/contacts.yaml and .env (used by both scripts)."""

from __future__ import annotations

import logging
import os
import socket
from pathlib import Path

from .alarm import RoomAlarm
from .channels import build_channels
from .service import AlertService
from .settings import Contacts, load_alert_config, load_dotenv
from .web import WebServer

log = logging.getLogger(__name__)
EXAMPLE_CONTACTS = "configs/contacts.example.yaml"


def create_service(config: str | Path = "configs/alerts.yaml", contacts: str | Path = "configs/contacts.yaml",
                   events: str | Path = "runs/events.jsonl", dry_run: bool = False, from_start: bool = False,
                   web: bool = True, alarm: bool = True, env_file: str | Path = ".env") -> tuple[AlertService, WebServer | None]:
    load_dotenv(env_file)
    cfg = load_alert_config(config)
    if not Path(contacts).exists():
        log.warning("%s not found: using %s in dry-run mode (copy it and fill in real people)", contacts, EXAMPLE_CONTACTS)
        contacts, dry_run = EXAMPLE_CONTACTS, True
    people = Contacts.load(contacts)
    channels = build_channels(cfg, dry_run)
    for ch in channels[1:]:
        reach = [c.name for c in people.people.values() if ch.can_reach(c)]
        log.info("%-8s %s -> %s", ch.name, "DRY RUN (printed only)" if ch.dry_run else "LIVE", ", ".join(reach) or "nobody")
    service = AlertService(cfg, people, channels, events, from_start=from_start,
                           alarm=RoomAlarm(cfg.get("alarm")) if alarm else None)
    server = None
    if web:
        wcfg = cfg.get("web") or {}
        port = int(wcfg.get("port", 8000))
        server = WebServer(service, wcfg.get("host", "0.0.0.0"), port, os.environ.get("DASHBOARD_PASSWORD", ""))
        if wcfg.get("dashboard", True):
            from ..dashboard import Dashboard

            Dashboard(service, Path(events).parent).attach(server)
            log.info("dashboard: http://%s:%d/  (phones on the same Wi-Fi)%s", lan_ip(), port,
                     "" if server.password else "  -- no DASHBOARD_PASSWORD set, anyone on the Wi-Fi can open it")
    return service, server


def lan_ip() -> str:
    """This computer's Wi-Fi / LAN address (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
