"""Step 4: how sure is the fall model? Calibration, MC-dropout uncertainty and a triage policy.

* :mod:`.calibration`  temperature scaling (fitted on validation clips) and ECE
* :mod:`.mc`           MC dropout: several stochastic passes in one batch -> mean probability and spread
* :mod:`.policy`       triage: no fall / uncertain (ask the person first) / confident (alert at once)
* :mod:`.evaluate`     fit all of the above on validation clips, report on test clips
"""

from .calibration import expected_calibration_error, fit_temperature
from .mc import has_dropout, mc_probs
from .policy import TriagePolicy, fit_policy, triage_report

__all__ = [
    "TriagePolicy", "expected_calibration_error", "fit_policy", "fit_temperature", "has_dropout", "mc_probs", "triage_report",
]
