"""Secrets, contacts and the alert config.

Secrets (bot tokens, passwords, API keys) only ever come from environment
variables or a git-ignored ``.env`` file in the repo root. Contacts (names,
chat ids, phone numbers, e-mail addresses) live in the git-ignored
``configs/contacts.yaml``; ``configs/contacts.example.yaml`` is the committed
template. Values written as ``${NAME}`` are filled from the environment.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def load_dotenv(path: str | Path = ".env") -> dict[str, str]:
    """Read ``KEY=value`` lines into ``os.environ`` (variables already set win). Returns what was read."""
    path = Path(path)
    if not path.exists():
        return {}
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        found[k] = v
        os.environ.setdefault(k, v)
    return found


def expand(value):
    """Replace ``${VAR}`` with the environment variable (empty if unset), recursively."""
    if isinstance(value, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    return value


@dataclass
class Contact:
    name: str
    role: str = ""
    telegram: str = ""          # chat id (a number; scripts/alert_service.py --telegram-ids shows it)
    email: str = ""
    whatsapp: str = ""          # phone with country code, e.g. +919812345678
    callmebot_key: str = ""     # only for the free CallMeBot WhatsApp backend
    image: bool = True          # send the privacy-filtered snapshot (set false for family outside the hospital)

    @property
    def label(self) -> str:
        return f"{self.name} ({self.role})" if self.role else self.name


@dataclass
class Contacts:
    people: dict[str, Contact] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> Contacts:
        raw = expand(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
        people = {}
        for key, d in (raw.get("contacts") or {}).items():
            d = {k: ("" if v is None else v) for k, v in (d or {}).items()}
            d = {k: (str(v) if k in ("telegram", "whatsapp") else v) for k, v in d.items()}
            people[key] = Contact(name=d.pop("name", key), **d)
        return cls(people)

    def __getitem__(self, key: str) -> Contact:
        return self.people[key]

    def __contains__(self, key: str) -> bool:
        return key in self.people

    def by_telegram(self, chat_id: str | int) -> str | None:
        return next((k for k, c in self.people.items() if c.telegram and c.telegram == str(chat_id)), None)

    def find(self, text: str) -> str | None:
        """Contact key from a key or a (case-insensitive) name prefix, as typed in the console."""
        text = text.lower()
        if text in self.people:
            return text
        return next((k for k, c in self.people.items() if c.name.lower().startswith(text)), None)


def load_alert_config(path: str | Path) -> dict:
    path = Path(path)
    return expand(yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
