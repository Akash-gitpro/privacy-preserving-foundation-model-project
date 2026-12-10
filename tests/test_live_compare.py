"""Live fall detector (buffers, alarms, model wiring), benchmark and comparison table."""

import json

import numpy as np
import torch

from falldet.detect.live import SCENE, LiveFallDetector, StreamingAlarm, TimedBuffer
from falldet.eval.benchmark import benchmark_model, build_for_benchmark, example_input
from falldet.eval.compare import build_table, to_markdown, write_csv
from falldet.models.checkpoint import save_checkpoint
from falldet.models.student import build_student
from falldet.skeleton.models import build_pose_model
from falldet.vision.pipeline import FrameResult

from .conftest import make_person


def test_timed_buffer_samples_evenly_over_time():
    b = TimedBuffer(max_seconds=2.0)
    for i in range(30):  # 15 FPS for 2 s
        b.push(i / 15, i)
    s = b.sample(duration=1.0, n=5)
    assert len(s) == 5 and s[-1] == 29 and s == sorted(s)
    assert abs((s[-1] - s[0]) / 15 - 0.8) < 0.1  # covers ~the last second
    short = TimedBuffer(2.0)
    short.push(0.0, 0)
    short.push(0.1, 1)
    assert short.sample(1.0, 4) is None


def test_streaming_alarm_needs_consecutive_and_fires_once():
    a = StreamingAlarm(0.5, 2)
    assert [a.update(p) for p in (0.9, 0.2, 0.9, 0.9, 0.9, 0.1, 0.8, 0.8)] == [False, False, False, True, False, False, False, True]


class AlwaysFall(torch.nn.Module):
    def forward(self, x):
        return torch.tensor([[-5.0, 5.0]]).repeat(len(x), 1)


def _frame(persons):
    return FrameResult(persons, np.zeros((120, 160, 3), np.uint8))


def test_live_pose_detector_alarms_per_track():
    info = {"kind": "pose", "meta": {"window": 30, "fps": 30, "num_frames": 8, "min_consecutive": 2}}
    fd = LiveFallDetector(AlwaysFall(), info, every_s=0.1)
    outs = [fd.update(_frame([make_person(7), make_person(9, (80, 10, 120, 110))]), t / 30) for t in range(60)]
    assert any(o.ran for o in outs)
    assert outs[-1].alarms == {7, 9}
    assert sum(len(o.new_alarms) for o in outs) == 2  # one alarm per person, not one per run
    # people who leave are forgotten
    later = fd.update(_frame([]), 10.0)
    assert later.scores == {} and later.alarms == set()


def test_live_video_detector_scene_with_real_student(tmp_path):
    meta = {"window": 16, "num_frames": 8, "fps": 30, "threshold": 0.5, "min_consecutive": 2, "input": "scene", "size": 32}
    save_checkpoint(tmp_path / "s.pt", build_student("tiny3d"), "video", "tiny3d", meta)
    fd = LiveFallDetector.from_checkpoint(tmp_path / "s.pt", "cpu")
    out = [fd.update(_frame([make_person(1)]), t / 30) for t in range(40)][-1]
    assert set(out.scores) == {SCENE} and 0.0 <= out.scores[SCENE] <= 1.0


def test_live_pose_checkpoint(tmp_path):
    meta = {"window": 16, "num_frames": 16, "fps": 30, "threshold": 0.5, "min_consecutive": 2, "arch_kwargs": {}}
    save_checkpoint(tmp_path / "p.pt", build_pose_model("gru"), "pose", "gru", meta)
    fd = LiveFallDetector.from_checkpoint(tmp_path / "p.pt", "cpu")
    out = [fd.update(_frame([make_person(3)]), t / 30) for t in range(40)][-1]
    assert set(out.scores) == {3}


def test_benchmark_model_reports_speed_and_params():
    model, kind = build_for_benchmark("stgcn")
    r = benchmark_model(model, example_input(kind, 2), "cpu", warmup=1, iters=2)
    assert r["latency_ms"] > 0 and r["params"] > 0 and r["batch"] == 2 and r["precision"] == "fp32"


def _result(arch, privacy, f1, params=None):
    block = {
        "arch": arch, "test": {"f1": f1, "precision": f1, "recall": f1, "auc": 0.9},
        "test_video": {"video_recall": 1.0, "false_alarm_rate": 0.1},
        "test_alarms": {"false_alarms_per_hour": 2.0}, "test_hard_negatives": {"hard_neg_alarm_rate": 0.25},
    }
    if params:
        block["params"] = params
    return block


def test_comparison_table(tmp_path):
    meta = {"datasets": ["urfall"], "protocol": "within", "privacy": "rgb"}
    (tmp_path / "teacher").mkdir()
    (tmp_path / "teacher" / "results.json").write_text(json.dumps({"meta": meta, "lora": _result("videomae_base_lora", "rgb", 0.9, 86_000_000), "chosen_on_val": "lora"}))
    (tmp_path / "student").mkdir()
    (tmp_path / "student" / "results.json").write_text(json.dumps({
        "meta": meta, "teacher": _result("videomae_base_lora", "rgb", 0.9), "student": _result("x3d_s", "rgb", 0.85, 3_000_000)}))
    bench = tmp_path / "bench.json"
    bench.write_text(json.dumps({"environment": {"device": "cpu"}, "results": [
        {"model": "videomae_base", "kind": "video", "latency_ms": 900.0, "clips_per_s": 1.1, "params": 86_000_000},
        {"model": "x3d_s", "kind": "video", "latency_ms": 90.0, "clips_per_s": 11.0, "params": 3_000_000},
        {"model": "yolo11n-pose @640", "kind": "detector", "latency_ms": 40.0, "fps": 25.0, "params": 2_900_000},
    ]}))
    rows, yolo, env = build_table([tmp_path / "teacher", tmp_path / "student"], bench)
    assert [r["arch"] for r in rows] == ["videomae_base_lora", "x3d_s"]  # teacher repeated in the student run is dropped
    assert rows[1]["latency_ms"] == 90.0 and rows[1]["hard_neg_alarm_rate"] == 0.25
    md = to_markdown(rows, yolo, env)
    assert "x3d_s" in md and "yolo11n-pose" in md and md.count("\n|") >= 3
    write_csv(rows, tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text().count("\n") == 3


def test_comparison_keeps_pose_with_and_without_kd(tmp_path):
    meta = {"datasets": ["urfall"], "protocol": "within", "privacy": "keypoints"}
    for name, kd in (("pose", False), ("pose_kd", True)):
        (tmp_path / name).mkdir()
        block = _result("stgcn", "keypoints", 0.8, 290_000) | {"cross_modal_kd": kd}
        (tmp_path / name / "results.json").write_text(json.dumps({"meta": meta, "pose_stgcn": block}))
    bench = tmp_path / "bench.json"
    bench.write_text(json.dumps({"results": [{"model": "stgcn", "kind": "pose", "latency_ms": 2.0, "clips_per_s": 500.0, "params": 290_000}]}))
    rows, _, _ = build_table([tmp_path / "pose", tmp_path / "pose_kd"], bench)
    assert [r["model"] for r in rows] == ["pose_stgcn", "pose_stgcn+kd"]
    assert all(r["latency_ms"] == 2.0 for r in rows)
