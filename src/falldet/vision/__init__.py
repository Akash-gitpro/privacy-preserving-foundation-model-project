"""Vision front end: camera input, YOLO-pose person tracking, privacy filters, room zones.

Typical use::

    from falldet.vision import VisionPipeline, PoseTracker, open_source, ZoneMap
    pipe = VisionPipeline(PoseTracker("yolo11n-pose.pt"), privacy="skeleton",
                          zones=ZoneMap.load("configs/zones/room1.json"))
    with open_source("http://192.168.1.5:8080/video") as cam:
        for frame in cam:
            result = pipe.process(frame)   # raw frame never leaves the pipeline
"""

from .pipeline import FrameResult, VisionPipeline
from .pose import Person, PoseTracker
from .privacy import PRIVACY_MODES, apply_privacy
from .sources import open_source
from .zones import Zone, ZoneMap

__all__ = [
    "PRIVACY_MODES",
    "FrameResult",
    "Person",
    "PoseTracker",
    "VisionPipeline",
    "Zone",
    "ZoneMap",
    "apply_privacy",
    "open_source",
]
