"""Offline text-to-speech. pyttsx3 uses Windows SAPI5 voices (no internet, no account)."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)


class Speaker:
    """``say(text)`` blocks until spoken. Backend ``pyttsx3`` or ``print`` (no audio, for tests / no speakers)."""

    def __init__(self, backend: str = "pyttsx3", rate: int = 150, volume: float = 1.0, voice: str | None = None) -> None:
        self.backend, self.rate, self.volume, self.voice = backend, rate, volume, voice

    def say(self, text: str) -> None:
        print(f"[voice] {text}", flush=True)
        if self.backend != "pyttsx3":
            return
        try:
            import pyttsx3

            # A fresh engine per call: pyttsx3 engines are not reusable across threads on Windows.
            eng = pyttsx3.init()
            eng.setProperty("rate", self.rate)
            eng.setProperty("volume", self.volume)
            if self.voice:
                match = next((v for v in eng.getProperty("voices") if self.voice.lower() in (v.name or "").lower()), None)
                if match:
                    eng.setProperty("voice", match.id)
            eng.say(text)
            eng.runAndWait()
            eng.stop()
        except Exception as e:  # no audio device / driver: keep the system running, the question was printed
            log.warning("text-to-speech failed (%s); continuing without audio", e)
