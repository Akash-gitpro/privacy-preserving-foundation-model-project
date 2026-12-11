"""Step 8: nurse dashboard (live status, open alerts, history, daily report, false alarms, response times).

Served by the step 7 alert service at http://<laptop-ip>:8000/ . See docs/dashboard.md.
"""

from .data import daily_report, history, load_incidents, summarize
from .server import Dashboard, render_report
from .status import StatusWriter

__all__ = ["Dashboard", "StatusWriter", "daily_report", "history", "load_incidents", "render_report", "summarize"]
