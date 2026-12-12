"""The alert service: follows ``runs/events.jsonl``, runs the escalation ladder, sends, listens for answers.

It is a separate process from the camera demo (``scripts/alert_service.py``),
or a background thread of it (``scripts/demo_live.py --alerts``). Answers come
from Telegram buttons, the signed links in WhatsApp / e-mail (served by
:mod:`falldet.alerts.web`), or commands typed in its console.

Files it writes (``runs/alerts/``):

``log.jsonl``        every step: opened, sent, reminder, level, accepted, declined, resolved, false_alarm, ...
``incidents.json``   the current state of every incident (the step 8 dashboard reads it)
``feedback.jsonl``   false alarms and nurse severity ratings, with the original event, for later learning:
                     ``scripts/train_severity.py --feedback runs/alerts/feedback.jsonl``
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import queue
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .alarm import RoomAlarm
from .channels import Channel, TelegramChannel
from .ladder import FALSE_ALARM, EscalationLadder, Outgoing
from .message import ACTIONS, DONE, FALSE, GO, PASS
from .settings import Contacts

log = logging.getLogger(__name__)


class EventTail:
    """New JSON lines appended to a file since the last :meth:`poll` (survives the file being created later or truncated)."""

    def __init__(self, path: str | Path, from_start: bool = False) -> None:
        self.path = Path(path)
        self.pos = 0 if from_start or not self.path.exists() else self.path.stat().st_size
        self._partial = ""

    def poll(self) -> list[dict]:
        if not self.path.exists():
            return []
        size = self.path.stat().st_size
        if size < self.pos:  # truncated / replaced
            self.pos, self._partial = 0, ""
        if size == self.pos:
            return []
        with open(self.path, encoding="utf-8") as f:
            f.seek(self.pos)
            chunk = f.read()
            self.pos = f.tell()
        lines = (self._partial + chunk).split("\n")
        self._partial = lines.pop()  # an unfinished last line waits for the next poll
        out = []
        for line in lines:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    log.warning("skipping bad events line: %s", line[:80])
        return out


def load_secret(out_dir: Path, env_value: str = "") -> bytes:
    """Key that signs the ack links (FALLDET_SECRET, else made once and kept in runs/alerts/secret.txt)."""
    if env_value:
        return env_value.encode()
    p = out_dir / "secret.txt"
    if not p.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        p.write_text(secrets.token_hex(16), encoding="utf-8")
    return p.read_text(encoding="utf-8").strip().encode()


class AlertService:
    def __init__(self, cfg: dict, contacts: Contacts, channels: list[Channel], events: str | Path = "runs/events.jsonl",
                 out_dir: str | Path = "runs/alerts", from_start: bool = False, clock=time.time,
                 alarm: RoomAlarm | None = None, secret: str = "", workers: int = 4) -> None:
        self.cfg, self.contacts, self.channels, self.clock = cfg, contacts, channels, clock
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        esc = cfg.get("escalation") or {}
        for lv in esc.get("levels") or []:
            unknown = [c for c in lv.get("contacts") or [] if c not in contacts]
            if unknown:
                raise ValueError(f"escalation level {lv.get('name')!r}: unknown contacts {unknown} (see configs/contacts.yaml)")
        self.ladder = EscalationLadder(esc | {"routes": cfg.get("routes")}, cfg.get("rooms"),
                                       {k: c.name for k, c in contacts.people.items()}, start_id=self._next_id())
        self.tail = EventTail(events, from_start)
        self.alarm = alarm
        self.base_url = ((cfg.get("web") or {}).get("base_url") or "").rstrip("/")
        self.secret = load_secret(self.out, secret)
        self.lock = threading.RLock()
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="alert-send") if workers else None
        self.inbox: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self.sent: list[tuple[str, str, Outgoing]] = []  # (channel, contact, message), for tests and the console
        self._restore()

    def _restore(self) -> None:
        try:
            saved = json.loads((self.out / "incidents.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return
        back = [i for s in saved.values() if (i := self.ladder.restore(s, self.clock()))]
        if back:
            log.warning("restored %d open incident(s) from before the restart: %s", len(back), [i.id for i in back])
            self._flush_log()

    # ------------------------------------------------------------------ files
    def _next_id(self) -> int:
        p = self.out / "incidents.json"
        try:
            return max((int(k) for k in json.loads(p.read_text(encoding="utf-8"))), default=0) + 1
        except (FileNotFoundError, ValueError):
            return 1

    def _append(self, name: str, rec: dict) -> None:
        with open(self.out / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _flush_log(self) -> None:
        if not self.ladder.log:
            return
        for rec in self.ladder.log:
            self._append("log.jsonl", rec | {"time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(rec["t"]))})
            inc = self.ladder.incidents.get(rec["incident"])
            if inc and rec["event"] in (FALSE_ALARM, "rated"):
                self._feedback(inc, rec)
        self.ladder.log.clear()
        self._save_incidents()

    def _save_incidents(self) -> None:
        p = self.out / "incidents.json"
        old = {}
        if p.exists():
            try:
                old = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                old = {}
        old |= {str(i): inc.summary() for i, inc in self.ladder.incidents.items()}
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(old, indent=1), encoding="utf-8")
        tmp.replace(p)

    def _feedback(self, inc, rec: dict) -> None:
        fb = dict(inc.event) | {"incident": inc.id, "by": rec.get("by"), "feedback_time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "false_alarm": inc.state == FALSE_ALARM}
        if rec["event"] == "rated":
            fb["nurse_severity"] = rec["rating"]
        self._append("feedback.jsonl", fb)

    # ------------------------------------------------------------------ links
    def sign(self, incident: int, contact: str, action: str) -> str:
        return hmac.new(self.secret, f"{incident}:{contact}:{action}".encode(), hashlib.sha256).hexdigest()[:20]

    def verify(self, incident: int, contact: str, action: str, sig: str) -> bool:
        return hmac.compare_digest(self.sign(incident, contact, action), sig)

    def links(self, msg: Outgoing) -> dict[str, str]:
        if not self.base_url:
            return {}
        return {a: f"{self.base_url}/a/{msg.incident}/{msg.contact}/{a}/{self.sign(msg.incident, msg.contact, a)}"
                for a in msg.buttons}

    # ------------------------------------------------------------------ sending
    def dispatch(self, msgs: list[Outgoing]) -> None:
        for m in msgs:
            c = self.contacts.people.get(m.contact)
            if c is None:
                continue
            links = self.links(m)
            for ch in self.channels:
                if ch.can_reach(c):
                    self.sent.append((ch.name, m.contact, m))
                    if self.pool:
                        self.pool.submit(self._send_one, ch, c, m, links)
                    else:
                        self._send_one(ch, c, m, links)

    def _send_one(self, ch: Channel, c, m: Outgoing, links: dict) -> None:
        try:
            ch.send(c, m, links)
        except Exception as e:  # one failed channel must not stop the others
            log.error("%s -> %s failed: %s", ch.name, c.name, e)
            with self.lock:
                self._append("log.jsonl", {"t": round(self.clock(), 3), "incident": m.incident, "event": "send_failed",
                                           "channel": ch.name, "contact": m.contact, "error": str(e)[:200]})

    # ------------------------------------------------------------------ main steps
    def handle_event(self, event: dict) -> None:
        with self.lock:
            msgs = self.ladder.on_event(event, self.clock())
            self._after(msgs)

    def act(self, incident: int | str, contact: str, action: str, via: str = "console") -> str:
        """Apply a staff answer (thread-safe). Returns a short reply for the person."""
        if action not in ACTIONS:
            return f"Unknown action {action!r}."
        with self.lock:
            try:
                iid = int(incident)
            except (TypeError, ValueError):
                return f"Bad incident number {incident!r}."
            n = len(self.ladder.log)
            msgs, reply = self.ladder.act(iid, contact, action, self.clock())
            for rec in self.ladder.log[n:]:
                rec.setdefault("via", via)
            self._after(msgs)
        log.info("%s by %s via %s on #%s: %s", action, contact, via, incident, reply)
        return reply

    def step(self) -> None:
        """One pass: new events, timers, queued answers, alarm."""
        for e in self.tail.poll():
            self.handle_event(e)
        with self.lock:
            self._after(self.ladder.tick(self.clock()))
        while True:
            try:
                incident, contact, action, via = self.inbox.get_nowait()
            except queue.Empty:
                break
            self.act(incident, contact, action, via)

    def _after(self, msgs: list[Outgoing]) -> None:
        self.dispatch(msgs)
        self._flush_log()
        if self.alarm:
            self.alarm.set(bool(self.ladder.waiting))

    # ------------------------------------------------------------------ inputs
    def handle_telegram(self, tg: TelegramChannel, update: dict) -> None:
        contact = self.contacts.by_telegram(update["chat_id"]) or self.contacts.by_telegram(update["from_id"])
        if not update["action"]:
            text = (update.get("text") or "").strip()
            hello = f"Hello {update['name']}. Your chat id is {update['chat_id']}."
            hint = "" if contact else " Put it under telegram: in configs/contacts.yaml to receive alerts."
            tg.answer(update, hello + hint if text.startswith("/") or not contact else "Use the buttons on an alert.", False)
            return
        if contact is None:
            tg.answer(update, "You are not in the contact list, so this was ignored.", False)
            log.warning("telegram button from unknown chat %s ignored", update["chat_id"])
            return
        reply = self.act(update["incident"], contact, update["action"], via="telegram")
        tg.answer(update, reply, clear_buttons=True)

    def _telegram_loop(self, tg: TelegramChannel) -> None:
        while not self._stop.is_set():
            try:
                for u in tg.poll(timeout=20):
                    self.handle_telegram(tg, u)
            except Exception as e:
                log.warning("telegram polling: %s (retrying in 5 s)", e)
                self._stop.wait(5)

    def console_command(self, line: str) -> str:
        """``go 3 asha`` | ``pass 3 asha`` | ``done 3 asha`` | ``false 3 asha`` | ``rate 3 red`` | ``list``."""
        words = line.split()
        if not words:
            return ""
        cmd = words[0].lower()
        if cmd in ("list", "ls"):
            with self.lock:
                rows = [f"#{i.id} {i.type} {i.state} level {i.level} responder={i.responder or '-'}"
                        for i in self.ladder.incidents.values()]
            return "\n".join(rows) or "no incidents yet"
        if cmd == "rate" and len(words) >= 3:
            inc = self.ladder.incidents.get(int(words[1])) if words[1].isdigit() else None
            who = (inc and (inc.closed_by or inc.responder)) or next(iter(self.contacts.people))
            return self.act(words[1], who, f"rate_{words[2].lower()}")
        if cmd in (GO, PASS, DONE, FALSE) and len(words) >= 2:
            who = self.contacts.find(words[2]) if len(words) >= 3 else next(iter(self.contacts.people))
            if who is None:
                return f"unknown contact {words[2]!r}"
            return self.act(words[1], who, cmd)
        return "commands: go N [name] | pass N [name] | done N [name] | false N [name] | rate N green|amber|red | list"

    def _console_loop(self) -> None:
        import sys

        for line in sys.stdin:
            out = self.console_command(line)
            if out:
                print(out, flush=True)
            if self._stop.is_set():
                break

    # ------------------------------------------------------------------ run
    def start_threads(self, console: bool = True) -> None:
        for ch in self.channels:
            if isinstance(ch, TelegramChannel) and not ch.dry_run:
                threading.Thread(target=self._telegram_loop, args=(ch,), name="telegram-poll", daemon=True).start()
        if console:
            threading.Thread(target=self._console_loop, name="alert-console", daemon=True).start()

    def run(self, poll_s: float = 0.5, console: bool = True) -> None:
        self.start_threads(console)
        try:
            while not self._stop.is_set():
                self.step()
                self._stop.wait(poll_s)
        finally:
            self.close()

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        self._stop.set()
        if self.alarm:
            self.alarm.close()
        if self.pool:
            self.pool.shutdown(wait=True)
