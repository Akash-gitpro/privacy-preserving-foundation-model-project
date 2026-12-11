"""Step 7: escalation ladder, alert service, channels and ack links (no network)."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

import cv2
import numpy as np
import pytest

from falldet.alerts import (
    ACCEPTED,
    CANCELLED,
    FALSE_ALARM,
    OPEN,
    RESOLVED,
    AlertService,
    ConsoleChannel,
    Contact,
    Contacts,
    EmailChannel,
    EscalationLadder,
    EventTail,
    TelegramChannel,
    WebServer,
    WhatsAppChannel,
    load_dotenv,
)
from falldet.alerts.ladder import EXPIRED
from falldet.alerts.message import DONE, FALSE, GO, PASS, RATE_RED, render

LEVELS = [{"name": "nurses", "contacts": ["a", "b"], "wait_s": 120},
          {"name": "charge", "contacts": ["c"], "wait_s": 180},
          {"name": "doctor", "contacts": ["d"]}]
CFG = {"repeat_s": 60, "going_timeout_s": 600, "red_start_level": 1, "notify_expire_s": 1800, "levels": LEVELS}


def fall(case=1, band="amber", **kw):
    return {"kind": "alert", "case_id": case, "key": 3, "priority": "high", "reason": "fall", "camera": "room1",
            "run": "r1", "severity": 60 if band == "amber" else 85, "band": band, "severity_reason": "down",
            "time": "2026-12-11 10:00:00"} | kw


def to(msgs):
    return sorted(m.contact for m in msgs)


@pytest.fixture
def ladder():
    return EscalationLadder(CFG, {"room1": "Room 1"}, {"a": "Asha", "b": "Ravi", "c": "Meena", "d": "Dr Rao"})


# ---------------------------------------------------------------------------- ladder
def test_alert_goes_to_level_zero_with_buttons(ladder):
    msgs = ladder.on_event(fall(), 0.0)
    assert to(msgs) == ["a", "b"]
    assert msgs[0].buttons == [GO, PASS, FALSE]
    assert "Room 1" in msgs[0].text and "Severity 60/100 AMBER" in msgs[0].text
    assert ladder.waiting


def test_reminders_then_escalation_until_someone_goes(ladder):
    ladder.on_event(fall(), 0.0)
    assert ladder.tick(30) == []
    rem = ladder.tick(60)
    assert to(rem) == ["a", "b"] and rem[0].kind == "reminder"
    esc = ladder.tick(120)
    assert to(esc) == ["c"] and esc[0].kind == "escalation"
    assert to(ladder.tick(180)) == ["a", "b", "c"]  # reminder to everyone notified
    assert to(ladder.tick(300)) == ["d"]  # charge level waited 180 s
    inc = ladder.incidents[1]
    assert inc.level == 2 and inc.level_deadline is None  # last level: reminders forever
    assert len(ladder.tick(360)) == 4


def test_im_going_stops_everything_and_tells_the_others(ladder):
    ladder.on_event(fall(), 0.0)
    msgs, reply = ladder.act(1, "b", GO, 42.0)
    inc = ladder.incidents[1]
    assert inc.state == ACCEPTED and inc.responder == "b" and "Ravi" in reply
    assert "Ravi is going" in next(m for m in msgs if m.contact == "a").text
    assert next(m for m in msgs if m.contact == "b").buttons == [DONE, FALSE]
    assert not ladder.waiting
    assert ladder.tick(100) == [] and ladder.tick(500) == []
    _, reply2 = ladder.act(1, "a", GO, 50.0)
    assert "already going" in reply2
    msgs, _ = ladder.act(1, "b", DONE, 200.0)
    assert inc.state == RESOLVED and next(m for m in msgs if m.contact == "b").buttons[-1] == RATE_RED
    ladder.act(1, "b", RATE_RED, 210.0)
    assert inc.rating == "red"
    assert [r["event"] for r in ladder.log if r["event"] in ("accepted", "resolved", "rated")] == ["accepted", "resolved", "rated"]
    assert next(r for r in ladder.log if r["event"] == "accepted")["response_s"] == 42.0


def test_pass_on_by_whole_level_escalates_at_once(ladder):
    ladder.on_event(fall(), 0.0)
    msgs, _ = ladder.act(1, "a", PASS, 5.0)
    assert msgs == []
    msgs, _ = ladder.act(1, "b", PASS, 6.0)
    assert to(msgs) == ["c"]
    assert to(ladder.tick(66)) == ["c"]  # declined people get no reminders


def test_everyone_passed_keeps_asking_everyone(ladder):
    ladder.on_event(fall(), 0.0)
    for c in "abcd":
        ladder.act(1, c, PASS, 1.0)
    assert ladder.incidents[1].level == 2
    assert to(ladder.tick(61)) == ["a", "b", "c", "d"]


def test_red_severity_starts_higher_and_red_update_escalates(ladder):
    assert to(ladder.on_event(fall(1, "red"), 0.0)) == ["a", "b", "c"]
    ladder.on_event(fall(2), 0.0)
    msgs = ladder.on_event({"kind": "update", "case_id": 2, "camera": "room1", "run": "r1", "band": "red",
                            "severity": 90, "reason": "severity rose to RED"}, 10.0)
    assert sorted(m.contact for m in msgs if m.kind == "escalation") == ["c"]
    assert ladder.incidents[2].event["severity"] == 90


def test_update_after_accept_goes_to_responder_only(ladder):
    ladder.on_event(fall(), 0.0)
    ladder.act(1, "a", GO, 1.0)
    msgs = ladder.on_event({"kind": "update", "case_id": 1, "camera": "room1", "run": "r1", "reason": "no answer"}, 5.0)
    assert to(msgs) == ["a"]


def test_same_case_from_another_run_is_a_new_incident(ladder):
    ladder.on_event(fall(1), 0.0)
    ladder.on_event(fall(1, run="r2"), 1.0)
    assert len(ladder.incidents) == 2


def test_cancel_and_going_timeout(ladder):
    ladder.on_event(fall(1), 0.0)
    msgs = ladder.on_event({"kind": "cancelled", "case_id": 1, "camera": "room1", "run": "r1", "reason": "person is up"}, 3.0)
    assert ladder.incidents[1].state == CANCELLED and "No need to go" in msgs[0].text
    ladder.on_event(fall(2), 0.0)
    ladder.act(2, "a", GO, 10.0)
    msgs = ladder.tick(611.0)
    inc = ladder.incidents[2]
    assert inc.state == OPEN and inc.responder is None and "c" in to(msgs)


def test_false_alarm_closes(ladder):
    ladder.on_event(fall(), 0.0)
    ladder.act(1, "a", FALSE, 9.0)
    assert ladder.incidents[1].state == FALSE_ALARM
    _, reply = ladder.act(1, "b", GO, 10.0)
    assert "already closed" in reply


def test_warning_routes(ladder):
    sit = {"kind": "warning", "type": "bed_sit_up", "key": -1, "t": 5.0, "bed": "bed1", "reason": "sitting up",
           "camera": "room1", "run": "r1"}
    msgs = ladder.on_event(sit, 0.0)
    assert to(msgs) == ["a", "b"] and "Sitting up" in msgs[0].text
    assert ladder.tick(500) == []  # notify: no reminders
    ladder.tick(1800)
    assert ladder.incidents[1].state == EXPIRED
    ex = sit | {"type": "bed_exit", "t": 9.0, "reason": "left bed1 at night"}
    ladder.on_event(ex, 0.0)
    assert ladder.incidents[2].route == "ladder" and ladder.waiting


def test_ladder_needs_contacts():
    with pytest.raises(ValueError):
        EscalationLadder({"levels": []})


def test_render_info_and_voice_answers(ladder):
    ladder.on_event(fall(answers=["help:help me"]), 0.0)
    text = render(ladder.incidents[1], "alert")
    assert "Voice check: help" in text and "#1" in text


# ---------------------------------------------------------------------------- tail / settings
def test_event_tail(tmp_path):
    p = tmp_path / "events.jsonl"
    p.write_text(json.dumps({"old": 1}) + "\n")
    tail = EventTail(p)
    assert tail.poll() == []
    with open(p, "a") as f:
        f.write(json.dumps({"a": 1}) + "\n" + '{"b": ')
    assert tail.poll() == [{"a": 1}]
    with open(p, "a") as f:
        f.write("2}\n")
    assert tail.poll() == [{"b": 2}]
    p.write_text(json.dumps({"c": 3}) + "\n")  # truncated / new file
    assert tail.poll() == [{"c": 3}]
    assert EventTail(tmp_path / "missing.jsonl").poll() == []


def test_contacts_env_expansion(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nASHA_CHAT=12345\nexport CMB_KEY='k9'\n")
    monkeypatch.delenv("ASHA_CHAT", raising=False)
    monkeypatch.delenv("CMB_KEY", raising=False)
    assert load_dotenv(env) == {"ASHA_CHAT": "12345", "CMB_KEY": "k9"}
    y = tmp_path / "contacts.yaml"
    y.write_text("contacts:\n  asha:\n    name: Asha\n    telegram: ${ASHA_CHAT}\n    callmebot_key: ${CMB_KEY}\n"
                 "    whatsapp: 919800000000\n  ravi:\n    role: nurse\n")
    c = Contacts.load(y)
    assert c["asha"].telegram == "12345" and c["asha"].callmebot_key == "k9" and c["asha"].whatsapp == "919800000000"
    assert c.by_telegram(12345) == "asha" and c.find("as") == "asha" and c["ravi"].label == "ravi (nurse)"


# ---------------------------------------------------------------------------- service
class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make_service(tmp_path, channels=None, base_url=""):
    contacts = Contacts({k: Contact(k.upper(), telegram=str(i + 1), email=f"{k}@x.org") for i, k in enumerate("abcd")})
    clock = FakeClock()
    cfg = {"escalation": CFG, "rooms": {"room1": "Room 1"}, "web": {"base_url": base_url}}
    svc = AlertService(cfg, contacts, channels or [ConsoleChannel()], tmp_path / "events.jsonl", tmp_path / "alerts",
                       clock=clock, workers=0)
    return svc, clock


def append(path, ev):
    with open(path, "a") as f:
        f.write(json.dumps(ev) + "\n")


def test_service_end_to_end(tmp_path, capsys):
    svc, clock = make_service(tmp_path, [ConsoleChannel(), TelegramChannel(token="", dry_run=True)])
    append(tmp_path / "events.jsonl", fall(severity_features={"stillness": 0.9}))
    svc.step()
    assert sorted({(ch, c) for ch, c, _ in svc.sent}) == [("console", "a"), ("console", "b"), ("telegram", "a"), ("telegram", "b")]
    out = capsys.readouterr().out
    assert "FALL - Room 1" in out and "[dry-run telegram -> A]" in out
    clock.t += 61
    svc.step()
    assert svc.ladder.incidents[1].reminders == 1
    svc.inbox.put((1, "b", GO, "test"))
    svc.step()
    assert svc.ladder.incidents[1].state == ACCEPTED
    assert "already going" in svc.console_command("go 1 a")
    assert "resolved" in svc.console_command("done 1 b")
    assert "rated red" in svc.console_command("rate 1 red")
    log = [json.loads(x) for x in (tmp_path / "alerts" / "log.jsonl").read_text().splitlines()]
    assert {"opened", "sent", "reminder", "accepted", "resolved", "rated"} <= {r["event"] for r in log}
    inc = json.loads((tmp_path / "alerts" / "incidents.json").read_text())["1"]
    assert inc["state"] == RESOLVED and inc["responder"] == "b" and inc["rating"] == "red"
    fb = [json.loads(x) for x in (tmp_path / "alerts" / "feedback.jsonl").read_text().splitlines()]
    assert fb[-1]["nurse_severity"] == "red" and fb[-1]["severity_features"] == {"stillness": 0.9}
    # the severity model can learn from it directly
    from falldet.severity.teacher import load_feedback

    X, y = load_feedback(tmp_path / "alerts" / "feedback.jsonl")
    assert len(y) == 1 and y[0] == pytest.approx(0.85)
    # ids continue after a restart
    svc2, _ = make_service(tmp_path)
    assert svc2.ladder.on_event(fall(case=5), 0.0)[0].incident == 2


def test_false_alarm_feedback_and_failed_channel(tmp_path):
    class Broken(ConsoleChannel):
        name = "broken"

        def send(self, c, msg, links):
            raise RuntimeError("no network")

    svc, _ = make_service(tmp_path, [ConsoleChannel(), Broken()])
    svc.handle_event(fall())
    assert svc.act(1, "a", FALSE, via="test").endswith("Thank you.")
    fb = json.loads((tmp_path / "alerts" / "feedback.jsonl").read_text().splitlines()[0])
    assert fb["false_alarm"] is True and fb["by"] == "a" and fb["incident"] == 1
    log = (tmp_path / "alerts" / "log.jsonl").read_text()
    assert "send_failed" in log and '"via": "test"' in log
    assert "Unknown action" in svc.act(1, "a", "explode")


def test_unknown_contact_in_levels_is_an_error(tmp_path):
    contacts = Contacts({"a": Contact("A")})
    with pytest.raises(ValueError, match="unknown contacts"):
        AlertService({"escalation": CFG}, contacts, [ConsoleChannel()], tmp_path / "e.jsonl", tmp_path / "al", workers=0)


def test_telegram_buttons_and_poll(tmp_path, monkeypatch):
    svc, _ = make_service(tmp_path)
    svc.handle_event(fall())
    tg = TelegramChannel(token="TEST")
    calls = []

    def fake_call(method, http_timeout=15, files=None, **params):
        calls.append((method, params))
        if method == "getUpdates":
            return [{"update_id": 7, "callback_query": {"id": "cb1", "data": "go:1", "from": {"id": 2, "first_name": "B"},
                                                         "message": {"message_id": 55, "chat": {"id": 2}}}},
                    {"update_id": 8, "callback_query": {"id": "cb2", "data": "go:1", "from": {"id": 99, "first_name": "X"},
                                                         "message": {"message_id": 56, "chat": {"id": 99}}}},
                    {"update_id": 9, "message": {"message_id": 57, "chat": {"id": 99}, "from": {"id": 99, "first_name": "X"},
                                                 "text": "/start"}}]
        return {}

    monkeypatch.setattr(tg, "_call", fake_call)
    updates = tg.poll(timeout=0)
    assert tg.offset == 10 and updates[0]["action"] == GO and updates[0]["incident"] == "1"
    for u in updates:
        svc.handle_telegram(tg, u)
    assert svc.ladder.incidents[1].responder == "b"  # chat 2 = contact b; chat 99 is not a contact
    answers = [p.get("text", "") for m, p in calls if m in ("answerCallbackQuery", "sendMessage")]
    assert any("you're going" in a for a in answers) and any("not in the contact list" in a for a in answers)
    assert any("Your chat id is 99" in a for a in answers)
    assert any(m == "editMessageReplyMarkup" for m, _ in calls)
    msg = svc.sent[0][2]
    kb = json.loads(TelegramChannel.keyboard(msg))
    assert kb["inline_keyboard"][0][0]["callback_data"] == "go:1"


def test_channels_send_without_network(tmp_path, monkeypatch):
    img = tmp_path / "snap.jpg"
    cv2.imwrite(str(img), np.zeros((20, 20, 3), np.uint8))
    svc, _ = make_service(tmp_path, base_url="http://192.168.1.10:8000")
    svc.handle_event(fall(image=str(img)))
    msg = next(m for _, c, m in svc.sent if c == "a")
    links = svc.links(msg)
    assert set(links) == {GO, PASS, FALSE} and links[GO].startswith("http://192.168.1.10:8000/a/1/a/go/")

    for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD"):
        monkeypatch.setenv(k, "x")
    em = EmailChannel()
    assert not em.dry_run
    built = em.build(Contact("A", email="a@x.org"), msg, links)
    assert built["To"] == "a@x.org" and "FALL" in built["Subject"]
    assert any(p.get_filename() == "snap.jpg" for p in built.iter_attachments())
    assert links[GO] in built.get_body(("plain",)).get_content()
    assert not list(em.build(Contact("F", email="f@x.org", image=False), msg, links).iter_attachments())

    got = {}

    class R:
        status_code = 200

    class FakeRequests:
        @staticmethod
        def get(url, params, timeout):
            got.update(params)
            return R()

    monkeypatch.setattr("falldet.alerts.channels._requests", lambda: FakeRequests)
    wa = WhatsAppChannel("callmebot")
    fam = Contact("Fam", whatsapp="+919800000000", callmebot_key="k")
    assert wa.can_reach(fam) and not wa.can_reach(Contact("N", whatsapp="+91"))
    wa.send(fam, msg, links)
    assert got["apikey"] == "k" and links[FALSE] in got["text"]
    monkeypatch.delenv("WHATSAPP_TOKEN", raising=False)
    assert WhatsAppChannel("cloud").dry_run  # no token: printed only


def test_signed_ack_link_needs_a_post(tmp_path):
    svc, _ = make_service(tmp_path)
    svc.handle_event(fall())
    web = WebServer(svc, "127.0.0.1", 0)
    httpd = web.start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        url = f"{base}/a/1/a/go/{svc.sign(1, 'a', GO)}"
        page = urllib.request.urlopen(url).read().decode()
        assert "I&#x27;m going" in page or "I'm going" in page
        assert svc.ladder.incidents[1].state == OPEN  # a link preview (GET) must not accept
        done = urllib.request.urlopen(urllib.request.Request(url, data=b"", method="POST")).read().decode()
        assert "you&#x27;re going" in done or "you're going" in done
        assert svc.ladder.incidents[1].responder == "a"
        bad = f"{base}/a/1/b/go/{svc.sign(1, 'a', GO)}"  # a's signature used for b
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(urllib.request.Request(bad, data=b"", method="POST"))
        assert e.value.code == 403
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/" + urllib.parse.quote("nothing"))
    finally:
        web.stop()
