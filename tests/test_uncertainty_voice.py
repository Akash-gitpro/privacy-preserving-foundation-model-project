"""Step 4: calibration, MC dropout, triage policy, intent, voice agent and the fall verifier."""

import numpy as np
import pytest
import torch
from torch import nn

from falldet.detect.live import SCENE, LiveFallDetector
from falldet.detect.verify import ALERT, CANCELLED, HIGH, LOW, MEDIUM, UPDATE, FallVerifier, camera_ok_map
from falldet.models.checkpoint import load_checkpoint, save_checkpoint, update_checkpoint_meta
from falldet.models.student import build_student
from falldet.uncertainty import (
    TriagePolicy,
    expected_calibration_error,
    fit_policy,
    fit_temperature,
    mc_probs,
)
from falldet.uncertainty.mc import dropout_active, has_dropout, mc_logits
from falldet.vision.pipeline import FrameResult
from falldet.vision.posture import is_upright
from falldet.voice import HELP, OKAY, SILENCE, UNCLEAR, Answer, KeyboardVoice, VoiceAgent, classify
from falldet.voice.audio import speech_present

from .conftest import make_person


# ---------------------------------------------------------------- calibration / MC dropout / policy
def _overconfident(n=4000, scale=3.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    z = rng.normal(0, 1.5, n) + (2 * y - 1) * 1.0  # true log-odds
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)  # labels drawn from the true probabilities
    logits = np.stack([np.zeros(n), z * scale], 1)  # model 3x too confident
    return logits, y


def test_temperature_recovers_overconfidence_and_lowers_ece():
    logits, y = _overconfident()
    T = fit_temperature(logits, y)
    assert 2.5 < T < 3.5
    p_raw = torch.as_tensor(logits).softmax(-1)[:, 1].numpy()
    p_cal = torch.as_tensor(logits / T).softmax(-1)[:, 1].numpy()
    assert expected_calibration_error(p_cal, y) < expected_calibration_error(p_raw, y) / 2
    assert fit_temperature(logits[:5], np.ones(5, int)) == 1.0  # one class only: no fit


def test_mc_dropout_spread_and_batchnorm_stays_frozen():
    torch.manual_seed(0)
    model = build_student("tiny3d").eval()
    assert has_dropout(model)
    x = torch.randn(3, 8, 3, 32, 32)  # (B, T, C, H, W)
    with dropout_active(model):
        assert not any(m.training for m in model.modules() if isinstance(m, nn.BatchNorm3d))
    lg = mc_logits(model, x, n=8)
    assert lg.shape == (8, 3, 2) and not model.training
    mean, std = mc_probs(lg)
    assert mean.shape == (3,) and (std > 0).all()
    plain = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 32 * 32, 2))
    assert not has_dropout(plain) and mc_logits(plain, x, n=8).shape == (1, 3, 2)
    assert (mc_probs(mc_logits(plain, x, 8))[1] == 0).all()


def test_policy_fit_keeps_recall_and_precision():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(200, int), np.zeros(800, int)]
    p = np.clip(np.r_[rng.beta(6, 2, 200), rng.beta(2, 6, 800)], 0, 1)
    u = rng.uniform(0, 0.1, 1000)
    pol = fit_policy(p, u, y, target_recall=0.97, target_precision=0.95)
    assert (p[y == 1] >= pol.t_low).mean() >= 0.97
    sel = (p >= pol.t_high) & (u <= pol.u_max)
    assert y[sel].mean() >= 0.95 and pol.t_low <= pol.t_high
    assert pol.decide(0.01) == "no_fall" and pol.decide(0.999, 0.0) == "confident" and pol.decide(0.999, 0.9) == "uncertain"
    assert TriagePolicy.from_dict(pol.to_dict() | {"temperature": 2.0}).t_high == pytest.approx(pol.t_high, abs=1e-4)


# ---------------------------------------------------------------- voice
@pytest.mark.parametrize("text,intent", [
    ("I'm okay", OKAY), ("yes, I'm fine", OKAY), ("Haan, theek hoon", OKAY), ("no problem", OKAY), ("ठीक हूँ", OKAY),
    ("help me", HELP), ("I'm not okay", HELP), ("it hurts, I can't get up", HELP), ("no", HELP),
    ("theek nahi hai", HELP), ("madad karo", HELP), ("मदद", HELP), ("I'm not fine", HELP),
    ("the weather is nice", UNCLEAR), ("", UNCLEAR), (None, UNCLEAR),
])
def test_intent(text, intent):
    assert classify(text) == intent


def test_speech_energy_gate():
    sr = 16000
    rng = np.random.default_rng(0)
    room = rng.normal(0, 0.002, sr * 3).astype(np.float32)
    assert not speech_present(room)
    talk = room.copy()
    talk[sr: sr * 2] += 0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    assert speech_present(talk)
    assert speech_present(0.2 * np.sin(np.arange(sr * 3) / 5))  # talking through the whole recording


class _Quiet:
    def say(self, text):
        self.last = text


def _wait(agent):
    agent._thread.join(5)
    return agent.poll()


def test_voice_agent_rounds():
    sr = 16000
    loud = (0.2 * np.sin(np.arange(sr * 2) / 5)).astype(np.float32)
    agent = VoiceAgent(_Quiet(), transcriber=lambda a: "please help", record_fn=lambda s: loud)
    assert agent.ask("Are you okay?") and _wait(agent).intent == HELP
    agent = VoiceAgent(_Quiet(), transcriber=lambda a: "should not run", record_fn=lambda s: np.zeros(sr, np.float32))
    agent.ask("Are you okay?")
    assert _wait(agent).intent == SILENCE

    def broken(s):
        raise OSError("no microphone")

    agent = VoiceAgent(_Quiet(), record_fn=broken)
    agent.ask("Are you okay?")
    assert _wait(agent).intent == SILENCE  # a broken mic never blocks the alarm


def test_keyboard_voice():
    v = KeyboardVoice(listen_s=5)
    v.tick(0.0)
    assert v.ask("?") and v.busy and not v.ask("?")
    v.tick(2.0, ord("o"))
    assert v.poll().intent == OKAY and not v.busy
    v.ask("?")
    v.tick(10.0)
    assert v.poll().intent == SILENCE


# ---------------------------------------------------------------- verifier
class ScriptedVoice:
    """Answers each question with the next scripted intent, ``delay`` seconds later (caller's clock)."""

    def __init__(self, answers, delay=3.0):
        self.answers, self.delay, self.asked, self._due = list(answers), delay, [], None
        self.now = 0.0

    @property
    def busy(self):
        return self._due is not None

    def ask(self, prompt):
        if self.busy:
            return False
        self.asked.append(prompt)
        self._due = self.now + self.delay
        return True

    def poll(self):
        if self._due is not None and self.now >= self._due:
            self._due = None
            return Answer(self.answers.pop(0), "", self.now)
        return None


def _run(verifier, voice, until, camera_ok=lambda t: False, start=0.0, confident_at=None):
    events = []
    for i in range(int((until - start) * 10) + 1):
        t = start + i / 10
        voice.now = t if voice else 0
        conf = {1} if confident_at is not None and t >= confident_at else set()
        events += verifier.step(t, {1: camera_ok(t)}, conf)
    return events


def test_uncertain_alarm_help_alerts_high():
    v = ScriptedVoice([HELP])
    fv = FallVerifier(v)
    fv.open(1, 0.0, 0.7, 0.05, "uncertain", "floor")
    ev = _run(fv, v, 10)
    assert [(e.kind, e.priority) for e in ev] == [(ALERT, HIGH)] and "help" in ev[0].reason
    assert not fv.open_keys


def test_okay_needs_camera_agreement():
    v = ScriptedVoice([OKAY])
    fv = FallVerifier(v, {"upright_s": 2.0})
    fv.open(1, 0.0, 0.6, 0.1, "uncertain")
    ev = _run(fv, v, 15, camera_ok=lambda t: t > 6)  # answers "okay" at ~4.5 s, stands up at 6 s
    assert [e.kind for e in ev] == [CANCELLED] and 8 <= ev[0].t <= 8.5

    v = ScriptedVoice([OKAY])
    fv = FallVerifier(v, {"confirm_s": 10.0})
    fv.open(1, 0.0, 0.6, 0.1, "uncertain")
    ev = _run(fv, v, 30)  # says okay but never gets up
    assert [(e.kind, e.priority) for e in ev] == [(ALERT, MEDIUM)] and "still down" in ev[0].reason


def test_silence_reasks_then_escalates():
    v = ScriptedVoice([SILENCE, SILENCE])
    fv = FallVerifier(v)
    fv.open(1, 0.0, 0.6, 0.1, "uncertain")
    ev = _run(fv, v, 20)
    assert len(v.asked) == 2 and v.asked[1].startswith("I could not hear")
    assert [(e.kind, e.priority) for e in ev] == [(ALERT, HIGH)] and "unconscious" in ev[0].reason

    v = ScriptedVoice([UNCLEAR, SILENCE])
    fv = FallVerifier(v)
    fv.open(1, 0.0, 0.6, 0.1, "uncertain")
    ev = _run(fv, v, 20, camera_ok=lambda t: True)
    assert [(e.kind, e.priority) for e in ev] == [(ALERT, LOW)]


def test_confident_alerts_at_once_and_voice_adds_update():
    v = ScriptedVoice([OKAY])
    fv = FallVerifier(v, {"upright_s": 1.0})
    fv.open(1, 0.0, 0.98, 0.01, "confident")
    ev = _run(fv, v, 15, camera_ok=lambda t: t > 5)
    assert ev[0].kind == ALERT and ev[0].t == 0.0 and ev[0].priority == HIGH
    assert [e.kind for e in ev[1:]] == [UPDATE]  # never cancelled
    assert fv.open(1, 20.0, 0.9, 0.0, "confident") is not None  # closed case: a new fall opens a new case


def test_becoming_confident_during_check_and_no_voice():
    v = ScriptedVoice([OKAY], delay=8.0)
    fv = FallVerifier(v)
    fv.open(1, 0.0, 0.6, 0.1, "uncertain")
    ev = _run(fv, v, 4, confident_at=2.0)
    assert [(e.kind, e.priority) for e in ev] == [(ALERT, HIGH)] and 2.0 <= ev[0].t < 2.2

    fv = FallVerifier(None)
    fv.open(1, 0.0, 0.6, 0.1, "uncertain")
    assert fv.open(1, 0.5, 0.6, 0.1, "uncertain") is not None  # closed at once, so a new case can open
    ev = fv.step(1.0, {})
    assert [(e.kind, e.priority) for e in ev] == [(ALERT, MEDIUM), (ALERT, MEDIUM)]


def test_one_question_for_two_people():
    v = ScriptedVoice([OKAY])
    fv = FallVerifier(v, {"upright_s": 1.0, "confirm_s": 8.0})
    fv.open(1, 0.0, 0.6, 0.1, "uncertain")
    fv.open(2, 0.0, 0.6, 0.1, "uncertain")
    events = []
    for i in range(200):
        t = i / 10
        v.now = t
        events += fv.step(t, {1: t > 6, 2: False})  # person 1 gets up, person 2 stays down
    assert len(v.asked) == 1
    assert {(e.key, e.kind) for e in events} == {(1, CANCELLED), (2, ALERT)}


def test_posture_and_camera_map():
    standing = make_person(1, (20, 10, 60, 110))
    lying = make_person(2, (10, 60, 130, 100), with_kpts=False)
    assert is_upright(standing) and not is_upright(lying)
    ok = camera_ok_map([1, 2, 3], {1: 0.1, 2: 0.1, 3: 0.1}, [standing, lying], threshold=0.5)
    assert ok == {1: True, 2: False, 3: False}  # 3: not in view -> not ok
    assert camera_ok_map([1], {1: 0.9}, [standing], 0.5) == {1: False}  # model still says fall
    assert camera_ok_map([SCENE], {SCENE: 0.2}, [standing, lying], 0.5) == {SCENE: False}  # largest person is lying


# ---------------------------------------------------------------- live detector with a calibrated checkpoint
def test_live_detector_uses_calibration(tmp_path):
    meta = {"window": 16, "num_frames": 8, "fps": 30, "threshold": 0.5, "min_consecutive": 1, "input": "scene", "size": 32}
    path = save_checkpoint(tmp_path / "s.pt", build_student("tiny3d"), "video", "tiny3d", meta)
    update_checkpoint_meta(path, calibration={"temperature": 2.0, "mc_samples": 6, "t_low": 0.0, "t_high": 1.01, "u_max": 0.1})
    assert load_checkpoint(path)[1]["meta"]["calibration"]["mc_samples"] == 6
    fd = LiveFallDetector.from_checkpoint(path, "cpu")
    assert fd.calibrated and fd.mc_samples == 6 and fd.threshold == 0.0
    frame = np.random.default_rng(0).integers(0, 255, (48, 64, 3), np.uint8)
    outs = [fd.update(FrameResult([make_person(1)], frame), t / 30) for t in range(40)]
    new = [o for o in outs if o.new_alarms]
    assert new and new[0].triage[SCENE] == "uncertain"  # t_high unreachable -> always ask first
    assert outs[-1].uncertainty[SCENE] >= 0.0
    assert LiveFallDetector.from_checkpoint(path, "cpu", mc_samples=1, threshold=0.7).threshold == 0.7
