"""What a staff member reads: one short, scannable message per alert, reminder or update."""

from __future__ import annotations

import time

GO, PASS, DONE, FALSE = "go", "pass", "done", "false"
RATE_GREEN, RATE_AMBER, RATE_RED = "rate_green", "rate_amber", "rate_red"
BUTTON_TEXT = {
    GO: "✅ I'm going", PASS: "↪️ Can't, pass on", DONE: "🏁 Resolved", FALSE: "🚫 False alarm",
    RATE_GREEN: "🟢 Minor", RATE_AMBER: "🟠 Moderate", RATE_RED: "🔴 Serious",
}
ACTIONS = tuple(BUTTON_TEXT)

TITLES = {
    "fall": "🚨 FALL",
    "bed_exit": "🛏️ BED EXIT",
    "bed_sit_up": "🛏️ Sitting up in bed",
    "unsteady": "⚠️ Unsteady, may fall",
}
BAND_ICON = {"red": "🔴", "amber": "🟠", "green": "🟢"}


def event_type(event: dict) -> str:
    """fall | bed_exit | bed_sit_up | unsteady (from an events.jsonl record)."""
    return event.get("type", "warning") if event.get("kind") == "warning" else "fall"


def event_room(event: dict, rooms: dict | None = None) -> str:
    cam = event.get("camera") or ""
    return event.get("room") or (rooms or {}).get(cam) or cam or "unknown room"


def event_time(event: dict) -> str:
    stamp = event.get("time") or time.strftime("%Y-%m-%d %H:%M:%S")
    return stamp[-8:]


def render(incident, kind: str, note: str = "", rooms: dict | None = None) -> str:
    """Text for one message. ``kind``: alert | reminder | escalation | update | info."""
    e = incident.event
    title = TITLES.get(incident.type, incident.type.upper())
    head = {"reminder": "⏰ STILL WAITING: ", "escalation": "⏫ ESCALATED: ", "update": "ℹ️ UPDATE: ",
            "info": ""}.get(kind, "")
    lines = [f"{head}{title} - {event_room(e, rooms)} at {event_time(e)}  (#{incident.id})"]
    if kind == "info":
        return f"{lines[0]}\n{note}".strip()
    if "severity" in e:
        lines.append(f"{BAND_ICON.get(e.get('band'), '')} Severity {e['severity']}/100 {str(e.get('band', '')).upper()}: "
                     f"{e.get('severity_reason', '')}")
    who = e.get("bed") or (f"person {e['key']}" if isinstance(e.get("key"), int) and e["key"] >= 0 else "")
    where = e.get("zone") if e.get("zone") not in (None, "none") else ""
    detail = ", ".join(x for x in (who, f"zone {where}" if where else "", e.get("reason", "")) if x)
    if detail:
        lines.append(detail)
    if e.get("answers"):
        lines.append("Voice check: " + ", ".join(a.split(":")[0] for a in e["answers"]))
    if note:
        lines.append(note)
    if kind in ("alert", "reminder", "escalation") and incident.route == "ladder":
        lines.append("Tap \"I'm going\" if you will attend, or pass it on.")
    return "\n".join(lines)
