"""Audible alarm at the nurse station (the laptop running the service) while an alert waits for "I'm going"."""

from __future__ import annotations

import sys
import threading
from pathlib import Path


class RoomAlarm:
    """Beeps every ``repeat_s`` seconds while :attr:`active` is true; stops at once when it is cleared.

    Windows: ``winsound`` beeps (or a ``.wav`` file). Elsewhere: the terminal bell.
    ``sound: none`` in configs/alerts.yaml switches it off.
    """

    def __init__(self, cfg: dict | None = None) -> None:
        cfg = cfg or {}
        self.sound = cfg.get("sound", "beep")  # beep | none | path/to/alarm.wav
        self.repeat_s = float(cfg.get("repeat_s", 4.0))
        self.freq, self.beep_ms, self.beeps = int(cfg.get("freq", 1800)), int(cfg.get("beep_ms", 250)), int(cfg.get("beeps", 3))
        self._on = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def active(self) -> bool:
        return self._on.is_set()

    def set(self, on: bool) -> None:
        if self.sound == "none":
            return
        if on and not self._on.is_set():
            self._on.set()
            if self._thread is None:
                self._thread = threading.Thread(target=self._loop, name="room-alarm", daemon=True)
                self._thread.start()
        elif not on:
            self._on.clear()

    def close(self) -> None:
        self._stop.set()
        self._on.set()  # wake the loop so it can exit

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._on.wait()
            if self._stop.is_set():
                break
            self.play()
            self._stop.wait(self.repeat_s)

    def play(self) -> None:
        try:
            import winsound  # Windows only

            if self.sound not in ("beep", "none") and Path(self.sound).exists():
                winsound.PlaySound(self.sound, winsound.SND_FILENAME)
            else:
                for _ in range(self.beeps):
                    if not self._on.is_set():
                        return
                    winsound.Beep(self.freq, self.beep_ms)
        except ImportError:
            sys.stdout.write("\a")
            sys.stdout.flush()
