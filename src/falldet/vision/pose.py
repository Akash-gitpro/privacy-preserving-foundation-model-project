"""Person detection + 17-keypoint pose + multi-person tracking with Ultralytics YOLO-pose.

``PoseTracker`` wraps ``YOLO(...).track(persist=True)`` (ByteTrack by default)
and returns plain :class:`Person` objects so the rest of the code never depends
on Ultralytics types. Anything with a ``__call__(frame) -> list[Person]`` can
replace it (tests use a fake detector).

Weights (``yolo11n-pose.pt`` ~6 MB) are downloaded by Ultralytics on first use
and are git-ignored. On the RTX 3050 Ti use ``yolo11n-pose`` or
``yolo11s-pose`` at ``imgsz=640``; on CPU use ``imgsz=480`` or lower.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

# COCO-17 keypoint order used by YOLO-pose.
KEYPOINT_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)
FACE_KPTS = (0, 1, 2, 3, 4)
SKELETON_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
)


@dataclass
class Person:
    """One detected person in one frame.

    Attributes:
        track_id: stable id across frames (``-1`` if tracking lost / not run).
        box: ``[x1, y1, x2, y2]`` in pixels.
        conf: detection confidence.
        keypoints: ``(17, 3)`` array of ``x, y, confidence`` (pixels), or ``None``.
    """

    track_id: int
    box: np.ndarray
    conf: float
    keypoints: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def kpt(self, i: int, min_conf: float = 0.3) -> np.ndarray | None:
        """``(x, y)`` of keypoint ``i`` if confident enough."""
        if self.keypoints is None or self.keypoints[i, 2] < min_conf:
            return None
        return self.keypoints[i, :2]

    @property
    def anchor(self) -> np.ndarray:
        """Point used to decide which zone a person is in: mid-hip, else box bottom-centre (feet)."""
        hips = [p for p in (self.kpt(11), self.kpt(12)) if p is not None]
        if hips:
            return np.mean(hips, axis=0)
        x1, _, x2, y2 = self.box
        return np.array([(x1 + x2) / 2, y2])

    @property
    def aspect_ratio(self) -> float:
        """Box width / height. > 1 means the body is more horizontal than vertical."""
        x1, y1, x2, y2 = self.box
        return float((x2 - x1) / max(1.0, y2 - y1))


class PersonDetector(Protocol):
    def __call__(self, frame_bgr: np.ndarray) -> list[Person]: ...


class PoseTracker:
    """YOLO-pose + tracker. Call it on consecutive BGR frames of **one** camera."""

    def __init__(
        self,
        weights: str = "yolo11n-pose.pt",
        tracker: str = "bytetrack.yaml",
        conf: float = 0.35,
        imgsz: int = 640,
        device: str | None = None,
        track: bool = True,
    ) -> None:
        from ultralytics import YOLO  # imported lazily: heavy

        self.model = YOLO(weights)
        self.tracker, self.conf, self.imgsz, self.device, self.track = tracker, conf, imgsz, device, track

    def __call__(self, frame_bgr: np.ndarray) -> list[Person]:
        kw = dict(conf=self.conf, imgsz=self.imgsz, classes=[0], verbose=False)
        if self.device:
            kw["device"] = self.device
        if self.track:
            res = self.model.track(frame_bgr, persist=True, tracker=self.tracker, **kw)[0]
        else:
            res = self.model.predict(frame_bgr, **kw)[0]
        return results_to_persons(res)

    def reset(self) -> None:
        """Forget all tracks (call when switching to a different camera/video)."""
        predictor = getattr(self.model, "predictor", None)
        for t in getattr(predictor, "trackers", []) or []:
            t.reset()


def results_to_persons(res) -> list[Person]:
    """Convert one Ultralytics ``Results`` object into ``Person`` objects."""
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.full(len(xyxy), -1)
    kpts = None
    if getattr(res, "keypoints", None) is not None and res.keypoints.data is not None and len(res.keypoints.data):
        kpts = res.keypoints.data.cpu().numpy()  # (N, 17, 3)
        if kpts.shape[-1] == 2:  # no confidence channel
            kpts = np.concatenate([kpts, np.ones(kpts.shape[:-1] + (1,))], -1)
    return [
        Person(int(ids[i]), xyxy[i].astype(np.float32), float(confs[i]), None if kpts is None else kpts[i].astype(np.float32))
        for i in range(len(xyxy))
    ]
