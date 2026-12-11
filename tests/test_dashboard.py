"""Step 8: dashboard numbers, live status files, web routes and password."""

from __future__ import annotations

import base64
import datetime as dt
import json
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from falldet.alerts import ConsoleChannel, Contact, Contacts, WebServer
from falldet.alerts.message import FALSE, GO
from falldet.alerts.service import AlertService
from falldet.dashboard import (
    Dashboard,
    StatusWriter,
    daily_report,
    history,
    load_incidents,
    render_report,
    summarize,
)
from falldet.dashboard.data import live_status, to_csv

LEVELS = [{"name": "nurses", "contacts": ["a", "b"], "wait_s": 120}, {"name": "charge", "contacts": ["c"]}]


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def fall(case, **kw):
    return {"kind": "alert", "case_id": case, "key": 1, "reason": "fall", "camera": "room1", "run": "r",
            "severity": 70, "band": "amber"} | kw


@pytest.fixture
def svc(tmp_path):
    contacts = Contacts({k: Contact(k.upper()) for k in "abc"})
    noon = time.mktime(dt.date.today().timetuple()) + 12 * 3600
    clock = Clock(noon - 86400)  # yesterday noon
    s = AlertService({"escalation": {"levels": LEVELS}, "rooms": {"room1": "Room 1"}}, contacts, [ConsoleChannel()],
                     tmp_path / "events.jsonl", tmp_path / "alerts", clock=clock, workers=0)
    s.handle_event(fall(1))                      # yesterday: accepted after 30 s, resolved
    clock.t += 30
    s.act(1, "a", GO)
    clock.t += 300
    s.act(1, "a", "done")
    clock.t = noon - 3600                        # today 11:00: false alarm
    s.handle_event(fall(2, camera="room2"))
    clock.t += 10
    s.act(2, "b", FALSE)
    clock.t = noon                               # today 12:00: bed exit accepted after 90 s, still open
    s.handle_event({"kind": "warning", "type": "bed_exit", "key": -1, "t": 1.0, "reason": "left bed", "camera": "room1", "run": "r"})
    clock.t += 90
    s.act(3, "c", GO)
    s.handle_event({"kind": "warning", "type": "unsteady", "key": 1, "t": 2.0, "reason": "leaning", "camera": "room1", "run": "r"})
    return s


def test_numbers(svc, tmp_path):
    incs = load_incidents(tmp_path / "alerts", {"room1": "Room 1"})
    assert [i["incident"] for i in incs] == [1, 2, 3, 4]
    assert incs[0]["response_s"] == 30.0 and incs[0]["resolve_s"] == 330.0 and incs[0]["room"] == "Room 1"
    today = dt.date.today().isoformat()
    rep = daily_report(incs, today)
    s = rep["summary"]
    assert (s["alerts"], s["falls"], s["bed_exits"], s["notices"], s["false_alarms"]) == (2, 1, 1, 1, 1)
    assert s["false_alarm_rate"] == 1.0  # one judged alert today, and it was false
    assert s["response"]["median"] == 90.0 and s["states"]["accepted"] == 1
    assert rep["by_hour"][11] == 1 and rep["by_hour"][12] == 1
    assert {r["room"] for r in rep["rooms"]} == {"Room 1", "room2"}
    assert rep["responders"] == [{"contact": "c", "n": 1, "median": 90.0, "p90": 90.0, "max": 90.0, "mean": 90.0}]
    h = history(incs, 3, today)
    assert [d["alerts"] for d in h] == [0, 1, 2] and h[1]["median_response_s"] == 30.0 and h[2]["false_alarms"] == 1
    assert summarize([])["false_alarm_rate"] is None
    assert to_csv(incs).splitlines()[0].startswith("incident,day,time,room,type,state")
    page = render_report(rep)
    assert "Room 1" in page and "False alarms" in page and "<script" not in page.lower()


def test_status_writer_and_live(tmp_path):
    w = StatusWriter("room1", out_dir=tmp_path, every_s=1.0)
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert w.update(frame, 15.0, 2, "skeleton", "fall alert sent", wall=100.0)
    assert not w.update(frame, 15.0, 2, "skeleton", wall=100.5)  # too soon
    assert (tmp_path / "room1.jpg").exists()
    live = live_status(tmp_path, stale_s=10, now=105.0)
    assert live[0]["people"] == 2 and live[0]["online"] and live[0]["alarm"] == "fall alert sent"
    assert not live_status(tmp_path, stale_s=10, now=200.0)[0]["online"]


def _get(url, auth=None, data=None):
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    if auth:
        req.add_header("Authorization", "Basic " + base64.b64encode(f"nurse:{auth}".encode()).decode())
    with urllib.request.urlopen(req) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def test_dashboard_routes(svc, tmp_path):
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots" / "room1_x_001.jpg").write_bytes(b"\xff\xd8jpeg")
    StatusWriter("room1", out_dir=tmp_path / "status").update(np.zeros((48, 64, 3), np.uint8), 12.0, 1, "blur_face", force=True)
    web = WebServer(svc, "127.0.0.1", 0, password="secret")
    Dashboard(svc, tmp_path).attach(web)
    base = f"http://127.0.0.1:{web.start().server_address[1]}"
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(base + "/api/live")
        assert e.value.code == 401 and "Basic" in e.value.headers["WWW-Authenticate"]
        with pytest.raises(urllib.error.HTTPError):
            _get(base + "/api/live", auth="wrong")
        st, ct, body = _get(base + "/", auth="secret")
        assert "Fall alerts" in body.decode() and ct.startswith("text/html")
        live = json.loads(_get(base + "/api/live", auth="secret")[2])
        assert [i["incident"] for i in live["open"]] == [3, 4] and live["open"][0]["responder_name"] == "C"
        assert live["cameras"][0]["camera"] == "room1" and live["cameras"][0]["room_name"] == "Room 1"
        assert {c["key"] for c in live["contacts"]} == {"a", "b", "c"} and live["can_act"]
        hist = json.loads(_get(base + "/api/history?days=7", auth="secret")[2])
        assert len(hist["days"]) == 7 and hist["summary"]["alerts"] == 3
        rep = json.loads(_get(base + "/api/report?day=" + dt.date.today().isoformat(), auth="secret")[2])
        assert rep["summary"]["alerts"] == 2 and rep["responders"][0]["name"] == "C"
        fa = json.loads(_get(base + "/api/incidents?days=7&state=false_alarm", auth="secret")[2])
        assert [i["incident"] for i in fa] == [2] and fa[0]["closed_by_name"] == "B"
        assert b"incident,day" in _get(base + "/incidents.csv", auth="secret")[2]
        assert b"daily report" in _get(base + "/report/" + dt.date.today().isoformat(), auth="secret")[2]
        assert _get(base + "/img/snap/room1_x_001.jpg", auth="secret")[1] == "image/jpeg"
        assert _get(base + "/img/live/room1.jpg", auth="secret")[0] == 200
        with pytest.raises(urllib.error.HTTPError):
            _get(base + "/img/snap/..%2F..%2Fsecret.txt", auth="secret")
        r = json.loads(_get(base + "/api/act", auth="secret", data=b"incident=3&contact=c&action=done")[2])
        assert r["ok"] and "resolved" in r["reply"] and svc.ladder.incidents[3].state == "resolved"
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(base + "/api/act", auth="secret", data=b"incident=4&contact=nobody&action=go")
        assert e.value.code == 400
        # the signed ack links still work without the dashboard password
        url = f"{base}/a/4/a/go/{svc.sign(4, 'a', GO)}"
        assert _get(url, data=b"")[0] == 200 and svc.ladder.incidents[4].responder == "a"
    finally:
        web.stop()


def test_restart_restores_open_incidents(svc, tmp_path):
    clock = Clock(svc.clock() + 5)
    svc2 = AlertService(svc.cfg, svc.contacts, [ConsoleChannel()], tmp_path / "events.jsonl", tmp_path / "alerts",
                        clock=clock, workers=0)
    inc = svc2.ladder.incidents[3]
    assert inc.state == "accepted" and inc.responder == "c" and 1 not in svc2.ladder.incidents
    assert svc2.ladder.incidents[4].route == "notify"
    svc2.handle_event(fall(9))  # ids continue
    assert max(svc2.ladder.incidents) == 5
