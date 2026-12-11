"""Where messages go: console (dry run), Telegram, WhatsApp, e-mail.

Each channel runs in **dry-run** mode (prints what it would send) when its
credentials are not set, so the whole ladder can be tried with no accounts.

=========  =======================================  =========================================
channel    needs (in .env)                          buttons
=========  =======================================  =========================================
telegram   TELEGRAM_BOT_TOKEN                       real inline buttons (works without a
                                                    public URL: the bot polls getUpdates)
whatsapp   CallMeBot: per-person key in contacts    text + links (I'm going / pass / false)
           Meta Cloud: WHATSAPP_TOKEN,              that open the ack page (web.base_url)
           WHATSAPP_PHONE_ID
email      SMTP_HOST, SMTP_PORT, SMTP_USER,         same links, snapshot attached
           SMTP_PASSWORD, (ALERT_EMAIL_FROM)
=========  =======================================  =========================================
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path

from .ladder import Outgoing
from .message import BUTTON_TEXT
from .settings import Contact

log = logging.getLogger(__name__)
TIMEOUT = 15


def _requests():
    import requests  # imported lazily: tests and dry runs never touch the network

    return requests


def with_links(text: str, links: dict[str, str]) -> str:
    """Text for channels without buttons: one link per action."""
    if not links:
        return text
    return text + "\n\n" + "\n".join(f"{BUTTON_TEXT[a]}: {url}" for a, url in links.items())


class Channel:
    name = "channel"

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run

    def can_reach(self, c: Contact) -> bool:
        raise NotImplementedError

    def send(self, c: Contact, msg: Outgoing, links: dict[str, str]) -> None:
        if self.dry_run:
            self.print(c, msg, links)
        else:
            self._send(c, msg, links)

    def print(self, c: Contact, msg: Outgoing, links: dict[str, str]) -> None:
        """One line per message (the full text is already printed by the console channel)."""
        img = " + image" if msg.image and c.image else ""
        extra = f" + {len(links)} links" if links else f" + {len(msg.buttons)} buttons" if msg.buttons else ""
        print(f"    [dry-run {self.name} -> {c.name}] {msg.kind} #{msg.incident}{img}{extra}", flush=True)

    def _send(self, c: Contact, msg: Outgoing, links: dict[str, str]) -> None:
        raise NotImplementedError


class ConsoleChannel(Channel):
    """Always on: everything is printed in the alert service window."""

    name = "console"

    def __init__(self) -> None:
        super().__init__(dry_run=True)

    def can_reach(self, c: Contact) -> bool:
        return True

    def print(self, c: Contact, msg: Outgoing, links: dict[str, str]) -> None:
        buttons = "  [" + " | ".join(f"{b}" for b in msg.buttons) + "]" if msg.buttons else ""
        print(f"--> {c.label}: " + msg.text.replace("\n", "\n    ") + buttons, flush=True)


# ---------------------------------------------------------------------------- telegram
class TelegramChannel(Channel):
    name = "telegram"

    def __init__(self, token: str | None = None, dry_run: bool = False) -> None:
        self.token = token or os.environ.get("TELEGRAM_BOT_TOKEN", "")
        super().__init__(dry_run or not self.token)
        self.offset = 0

    def can_reach(self, c: Contact) -> bool:
        return bool(c.telegram)

    def _call(self, method: str, http_timeout: float = TIMEOUT, files=None, **params) -> dict:
        url = f"https://api.telegram.org/bot{self.token}/{method}"
        r = _requests().post(url, data=params, files=files, timeout=http_timeout)
        data = r.json()
        if not data.get("ok"):
            raise RuntimeError(f"telegram {method}: {data.get('description', r.status_code)}")
        return data["result"]

    @staticmethod
    def keyboard(msg: Outgoing) -> str:
        rows = [[{"text": BUTTON_TEXT[b], "callback_data": f"{b}:{msg.incident}"}] for b in msg.buttons]
        return json.dumps({"inline_keyboard": rows})

    def _send(self, c: Contact, msg: Outgoing, links: dict[str, str]) -> None:
        params = {"chat_id": c.telegram}
        if msg.buttons:
            params["reply_markup"] = self.keyboard(msg)
        if msg.image and c.image and Path(msg.image).exists():
            with open(msg.image, "rb") as f:
                self._call("sendPhoto", files={"photo": f}, caption=msg.text[:1024], **params)
        else:
            self._call("sendMessage", text=msg.text, **params)

    def poll(self, timeout: int = 20) -> list[dict]:
        """Button presses and messages since the last call (long polling, no public URL needed).

        Returns ``[{"chat_id", "from_id", "name", "action", "incident", "callback_id", "message_id", "text"}]``.
        """
        if self.dry_run:
            return []
        updates = self._call("getUpdates", http_timeout=timeout + 10, offset=self.offset, timeout=timeout,
                             allowed_updates=json.dumps(["message", "callback_query"]))
        out = []
        for u in updates:
            self.offset = max(self.offset, u["update_id"] + 1)
            if "callback_query" in u:
                q = u["callback_query"]
                action, _, inc = (q.get("data") or "").partition(":")
                out.append({"chat_id": q["message"]["chat"]["id"], "from_id": q["from"]["id"],
                            "name": q["from"].get("first_name", ""), "action": action, "incident": inc,
                            "callback_id": q["id"], "message_id": q["message"]["message_id"], "text": ""})
            elif "message" in u:
                m = u["message"]
                out.append({"chat_id": m["chat"]["id"], "from_id": m.get("from", {}).get("id"),
                            "name": m.get("from", {}).get("first_name", ""), "action": "", "incident": "",
                            "callback_id": None, "message_id": m["message_id"], "text": m.get("text", "")})
        return out

    def answer(self, update: dict, reply: str, clear_buttons: bool) -> None:
        """Pop-up reply to a button press; removes the buttons from the pressed message."""
        if self.dry_run:
            return
        try:
            if update.get("callback_id"):
                self._call("answerCallbackQuery", callback_query_id=update["callback_id"], text=reply[:190])
                if clear_buttons:
                    self._call("editMessageReplyMarkup", chat_id=update["chat_id"], message_id=update["message_id"],
                               reply_markup=json.dumps({"inline_keyboard": []}))
            elif update.get("text"):
                self._call("sendMessage", chat_id=update["chat_id"], text=reply)
        except Exception as e:  # a failed pop-up must never stop the service
            log.warning("telegram reply failed: %s", e)


# ---------------------------------------------------------------------------- whatsapp
class WhatsAppChannel(Channel):
    """``backend: callmebot`` (free, text only, one key per person) or ``cloud`` (Meta WhatsApp Cloud API, with image).

    Meta Cloud API note: outside a 24 h window after the recipient last wrote to
    your number, Meta only delivers approved *template* messages. For a demo,
    have every recipient send "hi" to the business number first.
    """

    name = "whatsapp"

    def __init__(self, backend: str = "callmebot", api_version: str = "v21.0", dry_run: bool = False) -> None:
        self.backend = backend
        self.api_version = api_version
        self.token = os.environ.get("WHATSAPP_TOKEN", "")
        self.phone_id = os.environ.get("WHATSAPP_PHONE_ID", "")
        missing = backend == "cloud" and not (self.token and self.phone_id)
        super().__init__(dry_run or missing)

    def can_reach(self, c: Contact) -> bool:
        if not c.whatsapp:
            return False
        if self.backend == "callmebot":
            return bool(c.callmebot_key) or self.dry_run
        return True

    def _send(self, c: Contact, msg: Outgoing, links: dict[str, str]) -> None:
        text = with_links(msg.text, links)
        rq = _requests()
        if self.backend == "callmebot":
            r = rq.get("https://api.callmebot.com/whatsapp.php",
                       params={"phone": c.whatsapp, "text": text, "apikey": c.callmebot_key}, timeout=TIMEOUT)
            if r.status_code != 200:
                raise RuntimeError(f"callmebot: HTTP {r.status_code}")
            return
        base = f"https://graph.facebook.com/{self.api_version}/{self.phone_id}"
        headers = {"Authorization": f"Bearer {self.token}"}
        to = c.whatsapp.lstrip("+")
        body: dict = {"messaging_product": "whatsapp", "to": to}
        if msg.image and c.image and Path(msg.image).exists():
            with open(msg.image, "rb") as f:
                up = rq.post(f"{base}/media", headers=headers, timeout=TIMEOUT, data={"messaging_product": "whatsapp"},
                             files={"file": (Path(msg.image).name, f, mimetypes.guess_type(msg.image)[0] or "image/jpeg")})
            up.raise_for_status()
            body |= {"type": "image", "image": {"id": up.json()["id"], "caption": text[:1024]}}
        else:
            body |= {"type": "text", "text": {"body": text[:4096]}}
        r = rq.post(f"{base}/messages", headers=headers, json=body, timeout=TIMEOUT)
        if r.status_code >= 300:
            raise RuntimeError(f"whatsapp cloud: HTTP {r.status_code} {r.text[:200]}")


# ---------------------------------------------------------------------------- email
class EmailChannel(Channel):
    """Plain SMTP. Gmail: SMTP_HOST=smtp.gmail.com, SMTP_PORT=465, an App Password (not your normal password)."""

    name = "email"

    def __init__(self, dry_run: bool = False) -> None:
        self.host = os.environ.get("SMTP_HOST", "")
        self.port = int(os.environ.get("SMTP_PORT", "465") or 465)
        self.user = os.environ.get("SMTP_USER", "")
        self.password = os.environ.get("SMTP_PASSWORD", "")
        self.sender = os.environ.get("ALERT_EMAIL_FROM", "") or self.user
        super().__init__(dry_run or not (self.host and self.user and self.password))

    def can_reach(self, c: Contact) -> bool:
        return bool(c.email)

    def build(self, c: Contact, msg: Outgoing, links: dict[str, str]) -> EmailMessage:
        em = EmailMessage()
        em["Subject"] = msg.text.splitlines()[0]
        em["From"] = self.sender or "falldet@localhost"
        em["To"] = c.email
        em.set_content(with_links(msg.text, links) + ("" if links else "\n\nAcknowledge in Telegram or on the dashboard."))
        if msg.image and c.image and Path(msg.image).exists():
            em.add_attachment(Path(msg.image).read_bytes(), maintype="image", subtype="jpeg", filename=Path(msg.image).name)
        return em

    def _send(self, c: Contact, msg: Outgoing, links: dict[str, str]) -> None:
        em = self.build(c, msg, links)
        ctx = ssl.create_default_context()
        if self.port == 465:
            with smtplib.SMTP_SSL(self.host, self.port, context=ctx, timeout=TIMEOUT) as s:
                s.login(self.user, self.password)
                s.send_message(em)
        else:
            with smtplib.SMTP(self.host, self.port, timeout=TIMEOUT) as s:
                s.starttls(context=ctx)
                s.login(self.user, self.password)
                s.send_message(em)


def build_channels(cfg: dict, dry_run: bool = False) -> list[Channel]:
    """Channels named in ``channels:`` of configs/alerts.yaml (console is always added)."""
    names = cfg.get("channels") or ["telegram", "whatsapp", "email"]
    out: list[Channel] = [ConsoleChannel()]
    for n in names:
        if n == "telegram":
            out.append(TelegramChannel(dry_run=dry_run))
        elif n == "whatsapp":
            w = cfg.get("whatsapp") or {}
            out.append(WhatsAppChannel(w.get("backend", "callmebot"), w.get("api_version", "v21.0"), dry_run=dry_run))
        elif n == "email":
            out.append(EmailChannel(dry_run=dry_run))
        elif n != "console":
            raise ValueError(f"unknown channel {n!r} (telegram | whatsapp | email)")
    return out
