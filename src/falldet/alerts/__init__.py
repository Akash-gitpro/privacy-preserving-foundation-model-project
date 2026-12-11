"""Step 7: alerts (room alarm, Telegram, WhatsApp, e-mail) with an acknowledged escalation ladder.

See docs/alerts.md. Entry points: ``scripts/alert_service.py`` and ``scripts/demo_live.py --alerts``.
"""

from .alarm import RoomAlarm
from .channels import ConsoleChannel, EmailChannel, TelegramChannel, WhatsAppChannel, build_channels
from .ladder import ACCEPTED, CANCELLED, FALSE_ALARM, OPEN, RESOLVED, EscalationLadder, Incident, Outgoing
from .service import AlertService, EventTail
from .settings import Contact, Contacts, load_alert_config, load_dotenv
from .web import WebServer

__all__ = [
    "ACCEPTED", "CANCELLED", "FALSE_ALARM", "OPEN", "RESOLVED", "AlertService", "ConsoleChannel", "Contact", "Contacts",
    "EmailChannel", "EscalationLadder", "EventTail", "Incident", "Outgoing", "RoomAlarm", "TelegramChannel",
    "WebServer", "WhatsAppChannel", "build_channels", "load_alert_config", "load_dotenv",
]
