"""Runs the real YOLO-pose model on an image bundled with Ultralytics.

Marked ``slow``: downloads ``yolo11n-pose.pt`` (~6 MB) on first run; skipped offline.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from falldet.vision.privacy import apply_privacy


@pytest.mark.slow
def test_yolo_pose_tracks_people_on_bus_image(tmp_path):
    ultralytics = pytest.importorskip("ultralytics")
    from falldet.vision.pose import PoseTracker

    img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    try:
        tracker = PoseTracker("yolo11n-pose.pt", imgsz=640)
    except Exception as e:  # no network for the weights
        pytest.skip(f"weights unavailable: {e}")
    ids = []
    for shift in range(3):
        frame = np.roll(img, shift * 3, axis=1)
        persons = tracker(frame)
        ids.append(sorted(p.track_id for p in persons))
    assert len(ids[-1]) >= 3, ids
    assert ids[1] == ids[2], "track ids should stay stable on a near-static scene"
    p = persons[0]
    assert p.keypoints is not None and p.keypoints.shape == (17, 3)
    sk = apply_privacy(frame, persons, "skeleton")
    assert sk.mean() < frame.mean() / 4
