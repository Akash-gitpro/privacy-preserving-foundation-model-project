import math

from falldet.data.windows import Window
from falldet.detect.events import find_events
from falldet.eval.metrics import false_alarms_per_hour, hard_negative_metrics, video_level, window_metrics


def test_find_events_requires_consecutive():
    assert find_events([0.9, 0.1, 0.9, 0.1]) == []
    assert find_events([0.1, 0.9, 0.8, 0.2, 0.7, 0.7, 0.7]) == [(1, 2), (4, 6)]
    assert find_events([0.9], min_consecutive=1) == [(0, 0)]


def test_window_metrics_perfect_and_single_class():
    m = window_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["f1"] == 1.0 and m["auc"] == 1.0 and m["n_fall"] == 2
    assert math.isnan(window_metrics([0, 0], [0.1, 0.9])["auc"])


def test_video_level_counts_false_alarms():
    ws = [Window("f", s, 1) for s in range(4)] + [Window("a", s, 0) for s in range(4)] + [Window("b", s, 0) for s in range(4)]
    probs = [0.9, 0.9, 0.1, 0.1] + [0.8, 0.8, 0.1, 0.1] + [0.1] * 4
    v = video_level(ws, probs, {"f": True, "a": False, "b": False})
    assert v["falls_detected"] == 1 and v["false_alarm_videos"] == 1 and v["false_alarm_rate"] == 0.5


def test_false_alarms_per_hour_counts_events_in_nonfall_videos_only():
    # stride 30 frames at 30 fps: clip starts 0, 30, ... -> each ADL video lasts (90 + 30) / 30 = 4 s
    ws = [Window("f", s, 1) for s in (0, 30, 60, 90)] + [Window("a", s, 0) for s in (0, 30, 60, 90)]
    probs = [0.9] * 4 + [0.9, 0.9, 0.1, 0.1]
    r = false_alarms_per_hour(ws, probs, {"f": True, "a": False}, fps=30, window=30)
    assert r["false_alarm_events"] == 1
    assert math.isclose(r["nonfall_hours"], 4 / 3600, rel_tol=1e-2)
    assert math.isclose(r["false_alarms_per_hour"], 900, rel_tol=1e-2)


def test_hard_negative_metrics():
    ws = [Window("yoga", s, 0) for s in range(3)] + [Window("walk", s, 0) for s in range(3)]
    probs = [0.9, 0.9, 0.2] + [0.9, 0.9, 0.9]
    r = hard_negative_metrics(ws, probs, {"yoga": True, "walk": False})
    assert r["hard_neg_clips"] == 3 and r["hard_neg_videos"] == 1
    assert math.isclose(r["hard_neg_clip_fpr"], 0.6667, abs_tol=1e-3) and r["hard_neg_alarm_rate"] == 1.0
    assert math.isnan(hard_negative_metrics(ws, probs, {})["hard_neg_alarm_rate"])
