"""Step 6: fall prevention.

* :mod:`.instability` pre-fall warning: leaning out over the feet, trunk tipping, knees buckling
* :mod:`.bed_exit`    sitting up / leaving the bed (per bed zone, night hours)
* :mod:`.gait`        passive gait speed, cadence, step variability, sway and sit-to-stand time
* :mod:`.score`       slow fall-risk score 0-100 per room over days, with a daily trend
* :mod:`.suite`       all of it behind one call per frame (``scripts/demo_live.py``)

Report: ``python scripts/risk_report.py`` (see docs/fall_prevention.md).
"""

from .bed_exit import BedExitMonitor
from .events import BED_EXIT, BED_SIT_UP, UNSTEADY, RiskEvent
from .gait import GaitAnalyzer, Measurement
from .instability import InstabilityDetector
from .score import RiskStore, fall_risk
from .suite import RiskSuite

__all__ = [
    "BED_EXIT", "BED_SIT_UP", "UNSTEADY", "BedExitMonitor", "GaitAnalyzer", "InstabilityDetector", "Measurement",
    "RiskEvent", "RiskStore", "RiskSuite", "fall_risk",
]
