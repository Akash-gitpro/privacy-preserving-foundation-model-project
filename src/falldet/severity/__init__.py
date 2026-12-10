"""Step 5: learned fall severity score 0-100, with a green / amber / red band and a one-line reason.

* :mod:`.features` drop speed, drop height, head speed, lying, stillness, time down, failed
                   get-ups, zone and voice answer, in body heights and seconds, scaled to 0..1
* :mod:`.model`    monotone logistic model (non-negative weights): score, band, reason; JSON file
* :mod:`.teacher`  training labels: expert rules on real fall kinematics + sampled outcomes,
                   then fine-tuning on nurses' ratings of past events
* :mod:`.monitor`  live: follows each fallen person, updates the score every frame and reports
                   when it moves to a higher band (escalation)

Train / refit: ``python scripts/train_severity.py`` (see docs/severity.md).
"""

from .features import FEATURES, normalize
from .model import AMBER, GREEN, RED, SeverityModel, SeverityResult
from .monitor import SeverityChange, SeverityMonitor, change_event

__all__ = [
    "AMBER", "FEATURES", "GREEN", "RED", "SeverityChange", "SeverityModel", "SeverityMonitor", "SeverityResult", "change_event",
    "normalize",
]
