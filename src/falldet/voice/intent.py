"""What did the person answer to "Are you okay?"

Rules, in order (a wrong "okay" is worse than a wrong "help"):

1. any **help** phrase ("help", "pain", "can't get up", "madad", "dard", ...) -> ``help``
2. an okay word that is **negated** ("not okay", "not fine", "theek nahi") -> ``help``
3. an **okay** phrase ("I'm okay", "fine", "yes", "theek hoon", "haan") -> ``okay``
4. a bare "no" / "nahi" (= "no, I'm not okay") -> ``help``
5. anything else (speech we could not understand) -> ``unclear``

Silence (nobody spoke) is decided before this, from the audio level.
"""

from __future__ import annotations

import re

OKAY, HELP, UNCLEAR, SILENCE = "okay", "help", "unclear", "silence"

HELP_PHRASES = (
    "help", "pain", "hurt", "hurts", "injured", "bleeding", "ambulance", "doctor", "nurse", "emergency",
    "can't get up", "cannot get up", "can't stand", "cannot stand", "can't move", "cannot move", "fell", "i fell",
    "dizzy", "chest", "come here", "save me",
    # Hindi (romanised, as Whisper often writes it) and Devanagari
    "madad", "bachao", "bachaao", "dard", "chot", "utha nahi", "uth nahi", "doctor bulao",
    "मदद", "बचाओ", "दर्द", "चोट", "उठ नहीं", "डॉक्टर",
)
OKAY_PHRASES = (
    "okay", "ok", "o.k", "fine", "alright", "all right", "i'm good", "i am good", "i'm fine", "no problem",
    "yes", "yeah", "yep", "i'm all right", "nothing happened", "don't worry", "do not worry",
    "theek", "thik", "tik hai", "haan", "ha ji", "haanji", "sab theek", "koi baat nahi",
    "ठीक", "हाँ", "हां", "कोई बात नहीं",
)
NO_WORDS = ("no", "nope", "nahi", "nahin", "नहीं")


def _norm(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w\s'ऀ-ॿ.]", " ", text)
    return " " + re.sub(r"\s+", " ", text).strip() + " "


def _has(text: str, phrase: str) -> bool:
    return f" {phrase} " in text or (len(phrase) > 4 and phrase in text)


def _negated_okay(text: str) -> bool:
    words = text.split()
    for i, w in enumerate(words):
        if any(w.startswith(o) for o in ("okay", "ok", "fine", "alright", "good", "theek", "thik", "ठीक")):
            before, after = words[max(0, i - 2): i], words[i + 1: i + 3]
            if any(n in before for n in ("not", "nahi", "nahin", "नहीं")) or any(b.endswith("n't") for b in before):
                return True
            if any(n in after for n in ("nahi", "nahin", "नहीं", "nai")):  # Hindi puts the negation after: "theek nahi"
                return True
    return False


def classify(text: str | None) -> str:
    """``okay`` / ``help`` / ``unclear`` for one transcript (``unclear`` for empty text)."""
    t = _norm(text or "")
    if not t.strip():
        return UNCLEAR
    if any(_has(t, p) for p in HELP_PHRASES) or _negated_okay(t):
        return HELP
    if any(_has(t, p) for p in OKAY_PHRASES):
        return OKAY
    if any(f" {w} " in t for w in NO_WORDS):
        return HELP
    return UNCLEAR
