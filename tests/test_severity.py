"""Step 5: severity features, the monotone model, its training labels and the live monitor."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from falldet.data.records import VideoRecord
from falldet.detect.verify import ALERT, FallVerifier
from falldet.severity import (
    AMBER,
    FEATURES,
    GREEN,
    RED,
    SeverityModel,
    SeverityMonitor,
    change_event,
    normalize,
)
from falldet.severity.features import fall_kinematics
from falldet.severity.model import evaluate
from falldet.severity.monitor import SCENE
from falldet.severity.teacher import dataset_kinematics, expert_severity, load_feedback, sample_situations
from falldet.vision.pose import Person

from .conftest import make_person

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "configs" / "severity_model.json"


@pytest.fixture(scope="module")
def model() -> SeverityModel:
    return SeverityModel.load(SHIPPED)


# ---------------------------------------------------------------- features
def _drop(fps: float, fall_s: float, drop_px: float = 50.0, body_h: float = 100.0):
    t = np.arange(0, 3, 1 / fps)
    hip = 60 + drop_px * np.clip((t - 1.0) / fall_s, 0, 1)
    return fall_kinematics(t, hip, hip - 50, body_h)


def test_kinematics_separate_falls_from_sitting_and_ignore_fps():
    fall30, fall12, sit = _drop(30, 0.3), _drop(12, 0.3), _drop(30, 1.5)
    assert fall30["drop_speed"] == pytest.approx(50 / 0.3 / 100, rel=0.05)
    assert fall12["drop_speed"] == pytest.approx(fall30["drop_speed"], rel=0.1)
    assert sit["drop_speed"] < fall30["drop_speed"] / 3
    assert fall30["drop_height"] == pytest.approx(0.5, abs=0.02)
    assert fall_kinematics([0, 1], [0, 1], [0, 1], 100)["drop_speed"] == 0.0  # too short


def test_normalize_is_bounded_and_oriented():
    lo = normalize({"motion": 2.0, "voice": "okay", "zone": "bed"})
    hi = normalize({"drop_speed": 9, "drop_height": 2, "head_speed": 9, "lying": 1, "motion": 0, "time_down_s": 3600,
                    "failed_getups": 5, "zone": "bathroom", "voice": "silence"})
    assert set(lo) == set(FEATURES) and all(0 <= v <= 1 for v in lo.values())
    assert all(hi[k] >= lo[k] for k in FEATURES) and all(hi[k] == 1.0 for k in FEATURES if k != "voice_distress")
    assert normalize({"time_down_s": 60})["time_down"] == pytest.approx(0.47, abs=0.01)


# ---------------------------------------------------------------- model
def test_shipped_model_is_monotone_and_sensible(model):
    assert set(model.weights) == set(FEATURES) and all(w >= 0 for w in model.weights.values())
    calm = model.predict({"drop_speed": 1.0, "drop_height": 0.2, "lying": 0.1, "motion": 0.5, "time_down_s": 8,
                          "zone": "bed", "voice": "okay"})
    out = {"drop_speed": 2.5, "drop_height": 0.5, "head_speed": 2.0, "lying": 1.0, "motion": 0.01, "time_down_s": 90,
           "zone": "bathroom", "voice": "silence"}
    unconscious = model.predict(out)
    assert calm.band == GREEN and unconscious.band == RED
    assert "unconscious" in unconscious.reason or "no answer" in unconscious.reason
    scores = [model.predict({"lying": 1, "motion": 0.1, "time_down_s": s, "voice": "help"}).score for s in (10, 60, 300, 900)]
    assert scores == sorted(scores) and scores[-1] > scores[0] + 15  # staying down raises the score
    assert model.predict({"voice": "help"}).score > model.predict({"voice": "okay"}).score
    d = unconscious.to_dict()
    assert d["band"] == RED and 0 <= d["severity"] <= 100 and d["severity_features"]["zone"] == "bathroom"


def test_fit_distils_the_expert_rules_and_roundtrips(tmp_path):
    X, y, _ = sample_situations(4000, seed=0)
    Xt, yt, _ = sample_situations(1000, seed=1)
    m = SeverityModel.fit(X, y, np.where(y >= 0.7, 3.0, 1.0), steps=1500)
    rep = evaluate(m, Xt, yt)
    assert rep["spearman"] > 0.9 and rep["band_agreement"] > 0.8 and rep["red_recall"] > 0.85
    m2 = SeverityModel.load(m.save(tmp_path / "m.json"))
    assert np.allclose(m2.predict_array(Xt), m.predict_array(Xt))
    assert m.band(39) == GREEN and m.band(40) == AMBER and m.band(70) == RED
    assert evaluate(m, Xt[:0], yt[:0]) == {"n": 0}


def test_expert_rules_overrides():
    base = {"drop_speed": 1.0, "drop_height": 0.4, "head_speed": 1.0, "lying": 1.0, "motion": 0.0, "time_down_s": 20,
            "failed_getups": 0, "zone": "floor"}
    assert expert_severity(normalize(base | {"voice": "silence"})) >= 0.8  # silent, still, lying
    assert expert_severity(normalize(base | {"voice": "help", "motion": 0.3, "time_down_s": 600})) >= 0.75  # long lie
    up_ok = base | {"lying": 0.1, "motion": 0.5, "time_down_s": 5, "voice": "okay", "head_speed": 5, "drop_speed": 5}
    assert expert_severity(normalize(up_ok)) <= 0.3


def test_feedback_fine_tuning_moves_towards_nurses(tmp_path, model):
    raw = {"drop_speed": 1.5, "drop_height": 0.4, "lying": 1.0, "motion": 0.2, "time_down_s": 30, "zone": "floor",
           "voice": "okay"}
    before = model.predict(raw).score
    events = tmp_path / "events.jsonl"
    with open(events, "w") as f:
        for _ in range(30):
            f.write(json.dumps({"kind": "alert", "severity_features": raw, "nurse_severity": "red"}) + "\n")
        f.write(json.dumps({"kind": "alert", "severity_features": raw}) + "\n")  # not rated: ignored
        f.write(json.dumps({"kind": "alert", "severity_features": raw, "nurse_severity": 10}) + "\n")
    Xf, yf = load_feedback(events)
    assert Xf.shape == (31, len(FEATURES)) and yf[0] == 0.85 and yf[-1] == pytest.approx(0.1)
    X, y, _ = sample_situations(3000, seed=0)
    tuned = SeverityModel.fit(np.r_[X, Xf], np.r_[y, yf], np.r_[np.ones(len(y)), np.full(len(yf), 20.0)], init=model, steps=800)
    assert tuned.predict(raw).score > before + 10


def test_dataset_kinematics_from_keypoint_cache(tmp_path):
    fps, T = 30, 90
    k = np.zeros((T, 17, 3), np.float32)
    k[..., 2] = 0.9
    t = np.arange(T) / fps
    shift = 0.3 * np.clip((t - 1.5) / 0.3, 0, 1)  # hips drop 0.3 image heights in 0.3 s at 1.5 s
    k[:, :, 1] = np.linspace(0.2, 0.8, 17)[None] * (1 - shift[:, None]) + shift[:, None] * 0.85
    k[:, (11, 12), 1] = (0.55 + shift)[:, None]
    k[:, :5, 1] = (0.2 + 1.9 * shift)[:, None]
    path = tmp_path / "urfall" / "fall-01.npy"
    path.parent.mkdir(parents=True)
    np.save(path, k)
    recs = [VideoRecord("urfall", "fall-01", "s1", "x", 30, True, [[1.5, 3.0]]),
            VideoRecord("urfall", "adl-01", "s1", "x", 30, False),
            VideoRecord("urfall", "fall-02", "s1", "x", 30, True, [[1.0, 2.0]])]  # no cache file: skipped
    kin = dataset_kinematics(recs, tmp_path, fps)
    assert len(kin) == 1 and kin[0]["drop_speed"] > 1.0 and kin[0]["head_speed"] > kin[0]["drop_speed"]
    X, y, _ = sample_situations(50, kin, seed=0)
    assert X.shape == (50, len(FEATURES)) and ((0 < y) & (y < 1)).all()


def test_train_script(tmp_path):
    out, rep = tmp_path / "m.json", tmp_path / "r.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train_severity.py"), "--n", "1500", "--out", str(out),
                    "--report", str(rep), "--config", str(ROOT / "configs" / "severity.yaml")],
                   check=True, cwd=ROOT, capture_output=True)
    r = json.loads(rep.read_text())
    assert r["kinematics"] == "parametric" and r["expert_agreement_test"]["spearman"] > 0.9
    assert SeverityModel.load(out).bands == {"amber": 40, "red": 70}


# ---------------------------------------------------------------- live monitor
def _lerp_person(a: Person, b: Person, w: float, track: int) -> Person:
    return Person(track, (1 - w) * a.box + w * b.box, 0.9, (1 - w) * a.keypoints + w * b.keypoints)


def _lying(track: int, jitter: float = 0.0) -> Person:
    """Horizontal body on the floor: head left, feet right."""
    p = make_person(track, (20, 10, 60, 110))
    k = p.keypoints.copy()
    x, y = k[:, 0].copy(), k[:, 1].copy()
    k[:, 0], k[:, 1] = 20 + (y - 10) * 1.2 + jitter, 190 + (x - 40) * 0.3
    return Person(track, np.array([15, 175, 155, 205], np.float32), 0.9, k)


def _scenario(mon: SeverityMonitor, fps=15, fall_at=3.0, end=30.0, after=None, track=1):
    """Stand, fall in 0.4 s, then whatever ``after(t)`` returns (default: lie still). Alarm 1 s after the fall."""
    stand = make_person(track, (20, 10, 60, 110))
    changes, started = [], False
    for i in range(int(end * fps)):
        t = i / fps
        if t < fall_at:
            persons = [stand]
        elif t < fall_at + 0.4:
            persons = [_lerp_person(stand, _lying(track), (t - fall_at) / 0.4, track)]
        else:
            persons = after(t) if after else [_lying(track)]
        mon.observe(t, persons)
        if not started and t >= fall_at + 1.0:
            started = mon.start(SCENE if track == SCENE else track, t, "floor")
            assert started
        if started:
            changes += mon.step(t)
    return changes


def test_monitor_scores_rise_while_lying_still(model):
    mon = SeverityMonitor(model)
    changes = _scenario(mon, end=200.0)
    r = mon.result(1)
    assert r.raw["drop_speed"] > 1.5 and r.raw["drop_height"] > 0.5 and r.raw["lying"] == 1.0
    assert r.raw["time_down_s"] == pytest.approx(200 - 3.2, abs=1.0) and r.raw["motion"] < 0.05
    bands = [c.result.band for c in changes]
    assert bands[0] in (GREEN, AMBER) and bands[-1] == RED and changes[0].previous_band is None
    assert len(bands) == len(set(bands))  # only rises are reported
    mon.set_voice(1, "silence")
    assert mon.step(201.0) == [] and mon.result(1).score >= r.score
    assert 1 in mon.open_keys and 1 in mon.by_track()
    ev = change_event(changes[-1], 200.0, 7)
    assert ev["kind"] == "update" and ev["priority"] == "high" and ev["case_id"] == 7 and ev["band"] == RED


def test_monitor_recovery_and_failed_getups(model):
    stand = make_person(1, (20, 10, 60, 110))

    def tries_then_gets_up(t):  # two short attempts (1 s up), then up for good at 20 s
        return [stand] if (8 <= t < 9) or (12 <= t < 13) or t >= 20 else [_lying(1)]

    mon = SeverityMonitor(model)
    _scenario(mon, end=30.0, after=tries_then_gets_up)
    r = mon.result(1)
    assert r.raw["failed_getups"] == 2 and 1 not in mon.open_keys  # closed 5 s after standing up
    assert r.raw["time_down_s"] == pytest.approx(20 - 3.2 - 2.0, abs=1.0)  # standing time does not count


def test_monitor_follows_new_track_id_and_scene_key(model):
    mon = SeverityMonitor(model)
    _scenario(mon, end=20.0, after=lambda t: [_lying(1 if t < 8 else 5)])  # tracker renames the person at 8 s
    assert mon.cases[1].track == 5 and mon.result(1).raw["time_down_s"] > 15
    mon = SeverityMonitor(model)
    _scenario(mon, end=10.0, track=7, after=lambda t: [_lying(7), make_person(8, (300, 10, 310, 40))])
    assert mon.start(SCENE, 10.0) and mon.cases[SCENE].track == 7  # largest person
    assert not mon.start(SCENE, 10.1)  # already open
    mon.close(SCENE)
    assert SCENE not in mon.open_keys


def test_verifier_helpers_for_severity():
    class Voice:
        busy = False

        def ask(self, prompt):
            return True

        def poll(self):
            return None

    fv = FallVerifier(Voice())
    cid = fv.open(3, 0.0, 0.6, 0.1, "uncertain")
    assert fv.case_id(3) == cid and fv.case_id(9) is None
    fv.cases[cid].answers.append("help: I can't get up")
    assert fv.latest_answers() == {3: "help"}
    ev = fv.escalate(3, 5.0, "severity turned RED")
    assert ev.kind == ALERT and ev.priority == "high" and fv.escalate(3, 6.0, "again") is None
    assert fv.step(6.0, {}) == []  # the escalation was not emitted twice
