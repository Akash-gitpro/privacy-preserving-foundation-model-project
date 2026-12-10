"""Step 6: pre-fall warning, bed-exit alert, passive gait / chair-rise measurements and the fall-risk score."""

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from falldet.risk import (
    BED_EXIT,
    BED_SIT_UP,
    UNSTEADY,
    BedExitMonitor,
    GaitAnalyzer,
    InstabilityDetector,
    RiskStore,
    RiskSuite,
    fall_risk,
)
from falldet.risk.bed_exit import in_hours
from falldet.severity.features import PoseState
from falldet.vision.pose import Person
from falldet.vision.zones import Zone, ZoneMap

from .conftest import make_person

ROOT = Path(__file__).resolve().parents[1]
NIGHT, DAY = dt.datetime(2026, 12, 10, 23, 30), dt.datetime(2026, 12, 10, 14, 0)


def _shift(p: Person, dx: float = 0.0, dy: float = 0.0, upper_only: bool = False) -> Person:
    """Move the whole person, or only the body above the knees (hips, trunk, arms, head)."""
    k = p.keypoints.copy()
    idx = list(range(13)) if upper_only else list(range(17))
    k[idx, 0] += dx
    k[idx, 1] += dy
    box = p.box + np.array([0 if upper_only else dx, dy, 0 if upper_only else dx, 0 if upper_only else dy], np.float32)
    return Person(p.track_id, box, p.conf, k)


def _walker(t: float, speed_px: float = 80.0, step_hz: float = 0.9, track: int = 1) -> Person:
    p = _shift(make_person(track, (20, 10, 60, 110)), dx=speed_px * t)
    a = 8 * np.sin(2 * np.pi * step_hz * t)
    cx = (p.box[0] + p.box[2]) / 2
    p.keypoints[15, 0], p.keypoints[16, 0] = cx + a, cx - a
    return p


def _states(persons, t):
    return {p.track_id: PoseState.from_person(p, t) for p in persons}


# ---------------------------------------------------------------- pre-fall warning
def test_unsteady_lean_and_buckle_but_not_normal_walking():
    det = InstabilityDetector()
    stand = make_person(1, (20, 10, 60, 110))
    warns = []
    for i in range(90):  # 3 s at 30 fps: stand 1 s, then lean 0.3 bh sideways over the feet
        t = i / 30
        p = stand if t < 1 else _shift(stand, dx=30, upper_only=True)
        warns += det.update(t, _states([p], t))
    assert len(warns) == 1 and warns[0].type == UNSTEADY and "leaning" in warns[0].reason  # cooldown: only once
    assert 1.25 <= warns[0].t <= 1.4 and warns[0].to_dict()["kind"] == "warning"

    det, warns = InstabilityDetector(), []
    for i in range(60):  # knees buckle: hips drop 0.4 bh in 0.3 s while still upright
        t = i / 30
        p = stand if t < 1 else _shift(stand, dy=min(40.0, 40 * (t - 1) / 0.3), upper_only=True)
        warns += det.update(t, _states([p], t))
    assert warns and "buckling" in warns[0].reason

    det = InstabilityDetector()
    assert sum((det.update(i / 30, _states([_walker(i / 30)], i / 30)) for i in range(150)), []) == []


# ---------------------------------------------------------------- bed exit
def _bed_map():
    return ZoneMap("room1", [Zone("bed_1", "bed", [[0.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]])])


def _lying_in_bed():
    return Person(1, np.array([10, 140, 150, 180], np.float32), 0.9, None)  # wide box, anchor (80, 180) in the bed


def _run_bed(mon, timeline, now, fps=10):
    ev = []
    for i in range(int(timeline[-1][0] * fps)):
        t = i / fps
        persons = next(f for end, f in timeline if t < end)()
        ev += mon.update(t, persons, 400, 200, now)
    return ev


def test_bed_exit_at_night_with_sit_up_warning():
    standing_in_bed = lambda: [make_person(1, (60, 80, 100, 180), with_kpts=False)]  # noqa: E731
    walked_away = lambda: [make_person(1, (300, 20, 340, 120), with_kpts=False)]  # noqa: E731
    timeline = [(5, lambda: [_lying_in_bed()]), (10, standing_in_bed), (20, walked_away)]
    ev = _run_bed(BedExitMonitor(_bed_map()), timeline, NIGHT)
    assert [(e.type, e.priority) for e in ev] == [(BED_SIT_UP, "low"), (BED_EXIT, "high")]
    assert ev[1].extra["bed"] == "bed_1" and "night" in ev[1].reason
    assert _run_bed(BedExitMonitor(_bed_map()), timeline, DAY) == []  # daytime: followed but silent
    ev = _run_bed(BedExitMonitor(_bed_map(), {"active_hours": "always"}), timeline, DAY)
    assert [(e.type, e.priority) for e in ev] == [(BED_SIT_UP, "low"), (BED_EXIT, "medium")]


def test_bed_exit_ignores_short_gaps_and_visitors():
    gone = lambda: []  # noqa: E731  detector loses the sleeper under a blanket, nobody walks away
    ev = _run_bed(BedExitMonitor(_bed_map()), [(5, lambda: [_lying_in_bed()]), (30, gone), (35, lambda: [_lying_in_bed()])], NIGHT)
    assert ev == []
    ev = _run_bed(BedExitMonitor(_bed_map(), {"empty_s": 20}), [(5, lambda: [_lying_in_bed()]), (40, gone)], NIGHT)
    assert [e.type for e in ev] == [BED_EXIT]
    nurse = lambda: [make_person(2, (60, 80, 100, 180), with_kpts=False)]  # noqa: E731  someone upright at an empty bed
    assert _run_bed(BedExitMonitor(_bed_map()), [(10, nurse), (20, lambda: [])], NIGHT) == []
    assert in_hours("21:00-07:00", NIGHT) and not in_hours("21:00-07:00", DAY) and in_hours("09:00-17:00", DAY)


# ---------------------------------------------------------------- gait and sit-to-stand
def test_walk_bout_speed_cadence_and_variability():
    g, out = GaitAnalyzer(), []
    for i in range(int(6 * 30)):  # walk 5 s, then stand still
        t = i / 30
        p = _walker(min(t, 5.0))
        out += g.update(t, _states([p], t))
    walks = [m for m in out if m.kind == "walk"]
    assert len(walks) == 1
    v = walks[0].values
    assert v["speed_mps"] == pytest.approx(0.8 * 1.65, rel=0.1)
    assert v["cadence"] == pytest.approx(108, rel=0.05) and v["step_cv"] < 0.05


def _seated(ratio: float) -> Person:
    """Standing person whose hips (and everything above) are lowered so hip-ankle height = ratio of standing."""
    stand = make_person(1, (20, 10, 60, 110))
    leg = stand.keypoints[15, 1] - stand.keypoints[11, 1]
    return _shift(stand, dy=(1 - ratio) * leg, upper_only=True)


def test_sit_to_stand_rise_time():
    g, out = GaitAnalyzer(), []
    for i in range(int(8 * 30)):  # seated 3 s, rise over 2.5 s, then stand
        t = i / 30
        r = 0.5 + 0.5 * np.clip((t - 3.0) / 2.5, 0, 1)
        out += g.update(t, _states([_seated(r)], t))
    rises = [m for m in out if m.kind == "sit_to_stand"]
    assert len(rises) == 1 and rises[0].values["rise_s"] == pytest.approx(2.5 * 0.8, abs=0.15)  # 0.55 -> 0.95 of standing


# ---------------------------------------------------------------- score and store
def test_fall_risk_score_bands():
    fit = [{"kind": "walk", "speed_mps": 1.2, "step_cv": 0.03, "cadence": 110, "sway_deg": 2.0}] * 5 + \
          [{"kind": "sit_to_stand", "rise_s": 1.2}] * 3
    frail = [{"kind": "walk", "speed_mps": 0.45, "step_cv": 0.09, "cadence": 80, "sway_deg": 8.0}] * 5 + \
            [{"kind": "sit_to_stand", "rise_s": 3.8}] * 3 + [{"kind": "warning", "type": "unsteady"}] * 4 + [{"kind": "fall"}]
    a, b = fall_risk(fit, 2.0), fall_risk(frail, 2.0)
    assert a["band"] == "low" and a["score"] < 10 and a["reason"] == "no warning signs"
    assert b["band"] == "high" and b["score"] > 80 and "walks slowly" in b["reason"] and b["n_walks"] == 5
    only_rises = fall_risk([{"kind": "sit_to_stand", "rise_s": 4.5}], 1.0)
    # no walks seen: the score rests on chair rises, near-falls and falls (none of the latter two)
    assert only_rises["score"] == 40 and "slow to stand up" in only_rises["reason"] and "slow_gait" not in only_rises["values"]
    none = fall_risk([{"kind": "warning", "type": "unsteady"}], 1.0)
    assert none["score"] is None and "not enough" in none["reason"]


def test_risk_store_period_and_daily_trend(tmp_path):
    store = RiskStore(tmp_path / "room1.jsonl")
    day0 = dt.datetime(2026, 12, 1, 12).timestamp()
    for d in range(5):  # gait slows down day by day
        store.add({"kind": "walk", "speed_mps": 1.1 - 0.15 * d, "step_cv": 0.03}, wall=day0 + d * 86400)
    now = day0 + 4 * 86400 + 60
    assert len(store.records(2.5, now)) == 3
    daily = store.daily(14, now=now)
    assert [d["score"] for d in daily] == sorted(d["score"] for d in daily) and len(daily) == 5
    assert store.score(7, now=now)["n_walks"] == 5


def test_suite_gates_gait_on_one_person_and_records_falls(tmp_path):
    suite = RiskSuite({}, _bed_map(), store_dir=tmp_path)
    assert suite.bed is not None and suite.store.path.name == "room1.jsonl"
    for i in range(int(6 * 30)):
        t = i / 30
        persons = [_walker(min(t, 5.0)), make_person(2, (300, 10, 340, 110))]  # a second person: nothing measured
        assert suite.update(t, persons, 400, 200, DAY)[1] == []
    out = []
    for i in range(int(6 * 30)):
        t = 10 + i / 30
        out += suite.update(t, [_walker(min(i / 30, 5.0))], 400, 200, DAY)[1]
    assert [m.kind for m in out] == ["walk"]
    suite.record_fall({"kind": "alert", "t": 1.0, "priority": "high"})
    kinds = [json.loads(line)["kind"] for line in suite.store.path.read_text().splitlines()]
    assert kinds == ["walk", "fall"] and suite.score()["values"]["falls"] == 1.0
    assert RiskSuite({}, None, store_dir=tmp_path).bed is None


def test_risk_report_script(tmp_path):
    store = RiskStore(tmp_path / "room1.jsonl")
    store.add({"kind": "walk", "speed_mps": 0.5, "step_cv": 0.08, "cadence": 85, "sway_deg": 6})
    store.add({"kind": "sit_to_stand", "rise_s": 3.5})
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "risk_report.py"), "--dir", str(tmp_path), "--json",
                          str(tmp_path / "r.json")], check=True, cwd=ROOT, capture_output=True, text=True).stdout
    assert "room1: fall risk" in out and "MODERATE" in out
    assert json.loads((tmp_path / "r.json").read_text())["room1"]["n_rises"] == 1
