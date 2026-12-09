import math

from falldet.data.windows import Window
from falldet.detect.events import find_events
from falldet.eval.metrics import video_level, window_metrics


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
