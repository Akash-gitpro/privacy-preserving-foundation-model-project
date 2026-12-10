"""Step 4: decide what to do with a fall alarm, using model uncertainty and a voice check.

Every new alarm from :class:`falldet.detect.live.LiveFallDetector` becomes a
*case*. What happens next depends on the triage tag of the alarm:

``confident``  staff are alerted **at once** (seconds matter after a real fall).
               The voice check still runs and its result is sent as an update
               ("answered: needs help", "no answer: may be unconscious").
               A confident fall is never cancelled: even if the person gets up,
               an elderly fall needs a check for injuries.

``uncertain``  the person is asked first: "Are you okay?"

    help (or "not okay", "no")          -> alert, high priority
    okay   + camera agrees (upright and the
           fall score low for upright_s)  -> cancelled, logged as a false alarm
    okay   but still down after confirm_s -> alert, medium ("says okay, still on the floor")
    silence / not understood            -> asked again (max_asks), then alert:
                                           high if still down, low if they got up

    The model becoming confident during the check -> alert at once.

So "I'm okay" alone never cancels an alarm: **the camera must agree**. One
microphone serves the room, so one question covers every open case; each case
is then decided by its own track's camera evidence.

Without a voice agent (``voice=None``) uncertain alarms alert immediately,
exactly like before step 4.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

from ..voice.intent import HELP, OKAY, SILENCE

ALERT, CANCELLED, UPDATE = "alert", "cancelled", "update"
HIGH, MEDIUM, LOW = "high", "medium", "low"

DEFAULTS = {
    "ask_delay_s": 1.5,      # let the person settle before speaking
    "max_asks": 2,           # questions before giving up on an answer
    "confirm_s": 20.0,       # after "okay": time allowed to get up
    "upright_s": 3.0,        # camera must show the person up (and the fall score low) this long
    "prompt": "Are you okay? Say okay, or say help.",
    "reprompt": "I could not hear you. Are you okay? Say okay, or say help.",
}


@dataclass
class VerifierEvent:
    kind: str  # alert | cancelled | update
    case_id: int
    key: int  # track id (or SCENE = -1)
    priority: str | None
    reason: str
    t: float
    t_detect: float
    p: float
    uncertainty: float
    triage: str
    zone: str
    answers: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["delay_s"] = round(self.t - self.t_detect, 2)
        return d


@dataclass
class _Case:
    id: int
    key: int
    t_detect: float
    p: float
    u: float
    triage: str
    zone: str
    state: str = "wait_ask"  # wait_ask | asking | confirming | closed
    next_ask: float = 0.0
    asks: int = 0
    alerted: bool = False
    deadline: float = 0.0
    ok_since: float | None = None
    answers: list[str] = field(default_factory=list)


class FallVerifier:
    def __init__(self, voice=None, cfg: dict | None = None) -> None:
        self.voice = voice
        self.cfg = DEFAULTS | (cfg or {})
        self.cases: dict[int, _Case] = {}
        self._ids = itertools.count(1)
        self._events: list[VerifierEvent] = []

    # ------------------------------------------------------------------ helpers
    @property
    def open_keys(self) -> set[int]:
        return {c.key for c in self.cases.values() if c.state != "closed"}

    @property
    def alerted_open_keys(self) -> set[int]:
        """Open cases whose staff alert has already gone out (voice check still running)."""
        return {c.key for c in self.cases.values() if c.state != "closed" and c.alerted}

    def latest_answers(self) -> dict[int, str]:
        """``key -> intent`` of the latest voice answer per person (newest case wins; closed cases included)."""
        return {c.key: c.answers[-1].split(":")[0] for c in sorted(self.cases.values(), key=lambda c: c.id) if c.answers}

    def _emit(self, c: _Case, kind: str, t: float, reason: str, priority: str | None = None) -> None:
        if kind == ALERT:
            if c.alerted:
                kind = UPDATE
            c.alerted = True
        self._events.append(VerifierEvent(kind, c.id, c.key, priority, reason, t, c.t_detect, round(c.p, 4), round(c.u, 4),
                                          c.triage, c.zone, list(c.answers)))

    def _close(self, c: _Case, kind: str, t: float, reason: str, priority: str | None = None) -> None:
        self._emit(c, kind, t, reason, priority)
        c.state = "closed"

    # ------------------------------------------------------------------ input
    def open(self, key: int, t: float, p: float, u: float, triage: str, zone: str = "none") -> int | None:
        """Register a new alarm; returns the case id (None if this person already has an open case)."""
        if key in self.open_keys:
            return None
        c = _Case(next(self._ids), key, t, p, u, triage, zone, next_ask=t + self.cfg["ask_delay_s"])
        self.cases[c.id] = c
        if triage == "confident":
            self._emit(c, ALERT, t, "fall detected with high confidence", HIGH)
        if self.voice is None:
            if not c.alerted:
                self._emit(c, ALERT, t, "possible fall (no voice check available)", MEDIUM)
            c.state = "closed"
        return c.id

    def escalate(self, key: int, t: float, reason: str, priority: str = HIGH) -> VerifierEvent | None:
        """Alert now for this person's open case if it has not been alerted yet (e.g. severity turned red
        while the voice check was still running). The check itself carries on."""
        for c in self.cases.values():
            if c.key == key and c.state != "closed" and not c.alerted:
                self._emit(c, ALERT, t, reason, priority)
                return self._events.pop()
        return None

    def case_id(self, key: int) -> int | None:
        """Id of this person's newest case."""
        ids = [c.id for c in self.cases.values() if c.key == key]
        return max(ids) if ids else None

    def step(self, t: float, camera_ok: dict[int, bool], confident_now: set[int] | None = None) -> list[VerifierEvent]:
        """Advance every open case to time ``t``.

        ``camera_ok[key]``: the camera currently sees this person up and the fall
        score below the alarm threshold (missing key = not seen = not ok).
        ``confident_now``: keys the model is now confident about.
        """
        cfg, confident_now = self.cfg, confident_now or set()
        live = [c for c in self.cases.values() if c.state != "closed"]

        for c in live:
            if not c.alerted and c.key in confident_now:
                c.triage = "confident"
                self._emit(c, ALERT, t, "model became confident during the voice check", HIGH)

        ans = self.voice.poll() if self.voice else None
        if ans is not None:
            for c in [c for c in live if c.state == "asking"]:
                c.answers.append(ans.intent if not ans.text else f"{ans.intent}: {ans.text}")
                if ans.intent == HELP:
                    self._close(c, ALERT, t, "person asked for help", HIGH)
                elif ans.intent == OKAY:
                    c.state, c.deadline, c.ok_since = "confirming", t + cfg["confirm_s"], None
                elif c.asks < cfg["max_asks"]:
                    c.state, c.next_ask = "wait_ask", t
                else:
                    self._close_unanswered(c, t, ans.intent, camera_ok.get(c.key, False))

        for c in [c for c in live if c.state == "confirming"]:
            if camera_ok.get(c.key, False):
                c.ok_since = c.ok_since if c.ok_since is not None else t
                if t - c.ok_since >= cfg["upright_s"]:
                    if c.alerted:
                        self._close(c, UPDATE, t, "said okay and is back up", LOW)
                    else:
                        self._close(c, CANCELLED, t, "said okay and the camera agrees (false alarm)")
            else:
                c.ok_since = None
                if t >= c.deadline:
                    self._close(c, ALERT, t, "said okay but is still down", MEDIUM)

        waiting = [c for c in live if c.state == "wait_ask" and t >= c.next_ask]
        if waiting and self.voice is not None and not self.voice.busy:
            first = all(c.asks == 0 for c in waiting)
            if self.voice.ask(cfg["prompt"] if first else cfg["reprompt"]):
                for c in waiting:
                    c.state, c.asks = "asking", c.asks + 1

        out, self._events = self._events, []
        return out

    def _close_unanswered(self, c: _Case, t: float, intent: str, up: bool) -> None:
        what = "no answer" if intent == SILENCE else "answer not understood"
        if up:
            self._close(c, ALERT, t, f"{what}, but the person is back up", LOW)
        else:
            self._close(c, ALERT, t, f"{what} and still down: may be unconscious" if intent == SILENCE else f"{what}, still down",
                        HIGH if intent == SILENCE else MEDIUM)


def camera_ok_map(keys, scores: dict[int, float], persons, threshold: float, scene_key: int = -1) -> dict[int, bool]:
    """``key -> camera agrees the person is fine``: fall score below ``threshold`` and the person upright.

    For the whole-scene model (``scene_key``) the person is the largest one in view.
    """
    from ..vision.posture import is_upright

    by_id = {p.track_id: p for p in persons}
    out = {}
    for k in keys:
        if k == scene_key:
            person = max(persons, key=lambda p: (p.box[2] - p.box[0]) * (p.box[3] - p.box[1]), default=None)
        else:
            person = by_id.get(k)
        out[k] = person is not None and scores.get(k, 1.0) < threshold and is_upright(person)
    return out
