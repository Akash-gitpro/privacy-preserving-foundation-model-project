"""Step 7: the acknowledged escalation ladder (pure logic, no network; time is passed in).

An alert becomes an *incident*. For a ``ladder`` route (falls, bed exits)::

    level 0 (ward nurses) get the alert with buttons  I'm going | Can't, pass on | False alarm
      every repeat_s      -> reminder to everyone notified who has not passed it on
      after level wait_s  -> the next level is added (charge nurse, then doctor / family)
      "Can't, pass on"    -> that person stops getting reminders; if nobody on the
                             current level is left, the next level is added at once
      "I'm going"         -> reminders stop, everyone else is told who is going,
                             the room alarm stops; the responder gets Resolved | False alarm
      not resolved after going_timeout_s -> the ladder starts again one level up
      "Resolved"          -> closed; the responder may rate how serious it was
      "False alarm"       -> closed and logged for learning (runs/alerts/feedback.jsonl)

A RED severity starts at ``red_start_level`` (several levels at once), and a
case that turns RED while nobody has accepted jumps there too. If every level
has been reached and everyone passed, reminders keep going to everyone: a fall
is never left without someone. A ``notify`` route (sit-up in bed, unsteady)
sends one message with the same buttons but no reminders.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from .message import DONE, FALSE, GO, PASS, RATE_AMBER, RATE_GREEN, RATE_RED, event_type, render

OPEN, ACCEPTED, RESOLVED, FALSE_ALARM, CANCELLED, EXPIRED = "open", "accepted", "resolved", "false_alarm", "cancelled", "expired"
CLOSED = {RESOLVED, FALSE_ALARM, CANCELLED, EXPIRED}
LADDER, NOTIFY, IGNORE = "ladder", "notify", "ignore"
RATINGS = {RATE_GREEN: "green", RATE_AMBER: "amber", RATE_RED: "red"}

DEFAULTS = {
    "repeat_s": 60.0,
    "going_timeout_s": 600.0,
    "red_start_level": 1,
    "notify_expire_s": 1800.0,
    "levels": [],
    "routes": {"fall": LADDER, "bed_exit": LADDER, "bed_sit_up": NOTIFY, "unsteady": NOTIFY},
}


@dataclass
class Outgoing:
    contact: str
    incident: int
    kind: str  # alert | reminder | escalation | update | info
    text: str
    buttons: list[str] = field(default_factory=list)
    image: str | None = None


@dataclass
class Incident:
    id: int
    source: str
    type: str
    route: str
    event: dict
    opened: float
    state: str = OPEN
    level: int = 0
    notified: list[str] = field(default_factory=list)
    declined: set[str] = field(default_factory=set)
    responder: str | None = None
    accepted_at: float | None = None
    closed_at: float | None = None
    closed_by: str | None = None
    next_repeat: float = 0.0
    level_deadline: float | None = None
    reminders: int = 0
    rating: str | None = None
    updates: list[dict] = field(default_factory=list)

    @property
    def active(self) -> list[str]:
        """Notified people who did not pass it on."""
        return [c for c in self.notified if c not in self.declined]

    @property
    def waiting(self) -> bool:
        """Open ladder incident nobody has accepted yet (the room alarm sounds for these)."""
        return self.state == OPEN and self.route == LADDER

    def summary(self) -> dict:
        return {"incident": self.id, "type": self.type, "route": self.route, "state": self.state, "level": self.level,
                "notified": list(self.notified), "declined": sorted(self.declined), "responder": self.responder,
                "opened": self.opened, "accepted_at": self.accepted_at, "closed_at": self.closed_at,
                "closed_by": self.closed_by, "reminders": self.reminders, "rating": self.rating,
                "room": self.event.get("room") or self.event.get("camera"), "time": self.event.get("time"),
                "severity": self.event.get("severity"), "band": self.event.get("band"),
                "reason": self.event.get("reason"), "image": self.event.get("image"),
                "source": self.source, "event": self.event}


class EscalationLadder:
    def __init__(self, cfg: dict | None = None, rooms: dict | None = None, names: dict | None = None,
                 start_id: int = 1) -> None:
        cfg = cfg or {}
        self.cfg = DEFAULTS | {k: v for k, v in cfg.items() if v is not None}
        self.cfg["routes"] = DEFAULTS["routes"] | (cfg.get("routes") or {})
        self.levels: list[dict] = self.cfg["levels"]
        if not self.levels or not self.levels[0].get("contacts"):
            raise ValueError("escalation.levels needs at least one level with contacts")
        self.rooms = rooms or {}
        self.names = names or {}  # contact key -> display name
        self.incidents: dict[int, Incident] = {}
        self.by_source: dict[str, int] = {}
        self._ids = itertools.count(start_id)
        self.log: list[dict] = []  # drained by the service into runs/alerts/log.jsonl

    # ------------------------------------------------------------------ helpers
    def _rec(self, inc: Incident, what: str, t: float, **kw) -> None:
        self.log.append({"t": round(t, 3), "incident": inc.id, "event": what, "type": inc.type, "state": inc.state} | kw)

    def _msg(self, inc: Incident, contact: str, kind: str, note: str = "", buttons: list[str] | None = None) -> Outgoing:
        if buttons is None:
            buttons = [GO, PASS, FALSE] if inc.state == OPEN else []
        return Outgoing(contact, inc.id, kind, render(inc, kind, note, self.rooms), buttons,
                        inc.event.get("image") if kind in ("alert", "escalation") else None)

    def _level_contacts(self, level: int) -> list[str]:
        return list(self.levels[level].get("contacts") or [])

    def _wait(self, level: int) -> float | None:
        if level >= len(self.levels) - 1:
            return None
        return float(self.levels[level].get("wait_s", 120.0))

    def _add_levels(self, inc: Incident, upto: int, t: float, kind: str, note: str = "") -> list[Outgoing]:
        out = []
        upto = min(upto, len(self.levels) - 1)
        for lv in range(inc.level + (1 if inc.notified else 0), upto + 1):
            for c in self._level_contacts(lv):
                if c not in inc.notified:
                    inc.notified.append(c)
                    out.append(self._msg(inc, c, kind, note))
            self._rec(inc, "level", t, level=lv, name=self.levels[lv].get("name", f"level {lv}"))
        inc.level = max(inc.level, upto)
        wait = self._wait(inc.level)
        inc.level_deadline = t + wait if wait is not None else None
        inc.next_repeat = t + float(self.cfg["repeat_s"])
        for o in out:
            self._rec(inc, "sent", t, contact=o.contact, kind=o.kind)
        return out

    def find(self, event: dict) -> Incident | None:
        iid = self.by_source.get(source_key(event))
        return self.incidents.get(iid) if iid else None

    def restore(self, saved: dict, t: float) -> Incident | None:
        """Take back an open / accepted incident from incidents.json after the service restarted.

        Reminders restart at once: an alert must not be lost because the laptop or the service restarted.
        """
        if saved.get("state") not in (OPEN, ACCEPTED) or "event" not in saved:
            return None
        inc = Incident(int(saved["incident"]), saved.get("source", f"restored|{saved['incident']}"), saved["type"],
                       saved["route"], dict(saved["event"]), saved.get("opened") or t, saved["state"],
                       int(saved.get("level") or 0), list(saved.get("notified") or []), set(saved.get("declined") or []),
                       saved.get("responder"), saved.get("accepted_at"), reminders=int(saved.get("reminders") or 0))
        if inc.state == ACCEPTED and inc.accepted_at is None:
            inc.state = OPEN
        wait = self._wait(inc.level)
        inc.level_deadline = t + wait if (wait is not None and inc.route == LADDER) else None
        inc.next_repeat = t if inc.route == LADDER else float("inf")
        self.incidents[inc.id] = inc
        self.by_source[inc.source] = inc.id
        self._rec(inc, "restored", t)
        return inc

    @property
    def waiting(self) -> list[Incident]:
        return [i for i in self.incidents.values() if i.waiting]

    # ------------------------------------------------------------------ events in
    def on_event(self, event: dict, t: float) -> list[Outgoing]:
        """Feed one events.jsonl record. Returns the messages to send."""
        kind = event.get("kind")
        if kind in ("alert", "warning"):
            existing = self.find(event) if kind == "alert" else None
            return self._update(existing, event, t) if existing else self._open(event, t)
        if kind == "update":
            inc = self.find(event)
            return self._update(inc, event, t) if inc else []
        if kind == "cancelled":
            inc = self.find(event)
            return self._cancel(inc, event, t) if inc else []
        return []

    def _open(self, event: dict, t: float) -> list[Outgoing]:
        typ = event_type(event)
        route = self.cfg["routes"].get(typ, NOTIFY)
        if route == IGNORE:
            return []
        inc = Incident(next(self._ids), source_key(event), typ, route, dict(event), t)
        self.incidents[inc.id] = inc
        self.by_source[inc.source] = inc.id
        self._rec(inc, "opened", t, priority=event.get("priority"), band=event.get("band"), severity=event.get("severity"))
        start = int(self.cfg["red_start_level"]) if event.get("band") == "red" and route == LADDER else 0
        out = self._add_levels(inc, start, t, "alert")
        if route == NOTIFY:
            inc.level_deadline, inc.next_repeat = None, float("inf")
        return out

    def _update(self, inc: Incident, event: dict, t: float) -> list[Outgoing]:
        for k in ("severity", "band", "severity_reason", "severity_features", "priority", "answers"):
            if k in event:
                inc.event[k] = event[k]
        inc.updates.append({"t": t, "reason": event.get("reason"), "band": event.get("band")})
        self._rec(inc, "updated", t, reason=event.get("reason"), band=event.get("band"))
        if inc.state in CLOSED:
            return []
        note = event.get("reason", "")
        out = []
        if inc.state == ACCEPTED:
            out.append(self._msg(inc, inc.responder, "update", note, [DONE, FALSE]))
        else:
            out += [self._msg(inc, c, "update", note) for c in inc.active]
            red = int(self.cfg["red_start_level"])
            if inc.route == LADDER and event.get("band") == "red" and inc.level < red:
                out += self._add_levels(inc, red, t, "escalation", "Severity is now RED.")
        return out

    def _cancel(self, inc: Incident, event: dict, t: float) -> list[Outgoing]:
        if inc.state in CLOSED:
            return []
        self._close(inc, CANCELLED, t, None)
        note = f"Cancelled: {event.get('reason', 'the person is okay')}. No need to go."
        return [self._msg(inc, c, "info", note, []) for c in inc.notified if c not in inc.declined]

    # ------------------------------------------------------------------ time passes
    def tick(self, t: float) -> list[Outgoing]:
        out: list[Outgoing] = []
        for inc in list(self.incidents.values()):
            if inc.state == OPEN and inc.route == NOTIFY and t - inc.opened >= float(self.cfg["notify_expire_s"]):
                self._close(inc, EXPIRED, t, None)
            elif inc.state == ACCEPTED and t - inc.accepted_at >= float(self.cfg["going_timeout_s"]) and inc.route == LADDER:
                who = inc.responder
                inc.state, inc.responder, inc.accepted_at = OPEN, None, None
                self._rec(inc, "reopened", t, previous=who)
                note = f"{self._name(who)} accepted but has not marked it resolved."
                out += [self._msg(inc, c, "reminder", note) for c in inc.active]
                out += self._add_levels(inc, inc.level + 1, t, "escalation", note)
            elif inc.waiting:
                if inc.level_deadline is not None and t >= inc.level_deadline:
                    out += self._add_levels(inc, inc.level + 1, t, "escalation", "Nobody has accepted yet.")
                elif t >= inc.next_repeat:
                    inc.reminders += 1
                    inc.next_repeat = t + float(self.cfg["repeat_s"])
                    targets = inc.active or inc.notified  # everyone passed: keep asking everyone
                    note = f"Reminder {inc.reminders}: nobody has said \"I'm going\" yet."
                    out += [self._msg(inc, c, "reminder", note) for c in targets]
                    self._rec(inc, "reminder", t, n=inc.reminders, to=targets)
        return out

    # ------------------------------------------------------------------ staff answers
    def _name(self, contact: str | None) -> str:
        return self.names.get(contact, contact or "someone")

    def _close(self, inc: Incident, state: str, t: float, by: str | None) -> None:
        inc.state, inc.closed_at, inc.closed_by = state, t, by
        self._rec(inc, state, t, by=by, open_s=round(t - inc.opened, 1))

    def act(self, incident_id: int, contact: str, action: str, t: float) -> tuple[list[Outgoing], str]:
        """A button press / link / console command. Returns (messages, short reply for the presser)."""
        inc = self.incidents.get(int(incident_id))
        if inc is None:
            return [], f"Incident #{incident_id} not found."
        name = self._name(contact)
        if action in RATINGS:
            inc.rating = RATINGS[action]
            self._rec(inc, "rated", t, by=contact, rating=inc.rating)
            return [], f"Thanks, rated {inc.rating}."
        if inc.state in CLOSED:
            return [], f"#{inc.id} is already closed ({inc.state.replace('_', ' ')})."
        others = [c for c in inc.notified if c != contact and c not in inc.declined]
        if action == GO:
            if inc.state == ACCEPTED:
                return [], f"{self._name(inc.responder)} is already going to #{inc.id}."
            inc.state, inc.responder, inc.accepted_at = ACCEPTED, contact, t
            if contact not in inc.notified:
                inc.notified.append(contact)
            inc.declined.discard(contact)
            self._rec(inc, "accepted", t, by=contact, response_s=round(t - inc.opened, 1))
            out = [self._msg(inc, c, "info", f"✅ {name} is going (after {t - inc.opened:.0f} s). No need to go.", [])
                   for c in others]
            out.append(self._msg(inc, contact, "info", "You accepted. Tap Resolved when done.", [DONE, FALSE]))
            return out, f"Thanks {name}, you're going to #{inc.id}."
        if action == PASS:
            if inc.state == ACCEPTED and inc.responder == contact:
                inc.state, inc.responder, inc.accepted_at = OPEN, None, None
                inc.next_repeat = t
            inc.declined.add(contact)
            self._rec(inc, "declined", t, by=contact)
            out: list[Outgoing] = []
            if inc.route == LADDER and inc.state == OPEN:
                current = set(self._level_contacts(inc.level)) | set(inc.notified)
                if not (current - inc.declined):
                    out = self._add_levels(inc, inc.level + 1, t, "escalation", f"{name} can't go.")
            return out, f"Okay {name}, passed on #{inc.id}."
        if action in (DONE, FALSE):
            state = RESOLVED if action == DONE else FALSE_ALARM
            self._close(inc, state, t, contact)
            word = "resolved" if action == DONE else "marked a false alarm"
            out = [self._msg(inc, c, "info", f"{name} {word} it. Closed.", []) for c in others]
            if action == DONE:
                out.append(self._msg(inc, contact, "info", "How serious was it? (helps the severity score learn)",
                                     [RATE_GREEN, RATE_AMBER, RATE_RED]))
            return out, f"#{inc.id} {word}. Thank you."
        return [], f"Unknown action {action!r}."


def source_key(event: dict) -> str:
    """Links an alert to its later update / cancelled records (case ids restart with every demo run)."""
    base = f"{event.get('camera', '')}|{event.get('run', '')}"
    if event.get("kind") == "warning":
        return f"{base}|w|{event.get('type')}|{event.get('key')}|{event.get('t')}"
    return f"{base}|case|{event.get('case_id')}"
