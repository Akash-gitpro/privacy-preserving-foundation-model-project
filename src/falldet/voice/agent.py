"""Ask and listen in the background, so the camera loop never waits for the voice check.

Both classes have the same small interface used by :class:`falldet.detect.verify.FallVerifier`::

    agent.busy            # a question is being asked / answered
    agent.ask(prompt)     # start one ask-and-listen round (ignored while busy)
    agent.poll()          # the Answer once the round is over, else None

``VoiceAgent``     speaker + microphone + Whisper, in a worker thread
``KeyboardVoice``  no audio: press ``o`` (okay) or ``h`` (help) in the video window
                   during the listening time, or nothing (= silence). For demos,
                   recorded videos and tests.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass

from .intent import HELP, OKAY, SILENCE, UNCLEAR, classify

log = logging.getLogger(__name__)


@dataclass
class Answer:
    intent: str  # okay | help | unclear | silence
    text: str = ""
    t: float = 0.0  # time the answer was complete (same clock as the caller's)


class VoiceAgent:
    def __init__(self, speaker, transcriber=None, listen_s: float = 6.0, mic_device=None, min_rms: float = 0.01,
                 record_fn=None, clock=time.time) -> None:
        from .audio import record

        self.speaker, self.transcriber, self.listen_s = speaker, transcriber, listen_s
        self.mic_device, self.min_rms = mic_device, min_rms
        self.record = record_fn or (lambda s: record(s, device=self.mic_device))
        self.clock = clock
        self._results: queue.Queue[Answer] = queue.Queue()
        self._thread: threading.Thread | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def ask(self, prompt: str) -> bool:
        if self.busy:
            return False
        self._thread = threading.Thread(target=self._round, args=(prompt,), daemon=True)
        self._thread.start()
        return True

    def poll(self) -> Answer | None:
        try:
            return self._results.get_nowait()
        except queue.Empty:
            return None

    def _round(self, prompt: str) -> None:
        from .audio import speech_present

        try:
            self.speaker.say(prompt)
            audio = self.record(self.listen_s)
            if not speech_present(audio, min_rms=self.min_rms):
                ans = Answer(SILENCE)
            else:
                text = self.transcriber(audio) if self.transcriber else ""
                ans = Answer(classify(text), text)
        except Exception as e:  # broken mic / model: never block the alarm, count it as no answer
            log.warning("voice check failed (%s): treated as no answer", e)
            ans = Answer(SILENCE, f"error: {e}")
        ans.t = self.clock()
        print(f"[voice] heard: {ans.intent}" + (f" ({ans.text!r})" if ans.text else ""), flush=True)
        self._results.put(ans)


class KeyboardVoice:
    """Simulated voice check: the answer is a key press during ``listen_s`` seconds (caller's clock)."""

    KEYS = {ord("o"): OKAY, ord("h"): HELP, ord("u"): UNCLEAR}

    def __init__(self, listen_s: float = 6.0, speaker=None) -> None:
        self.listen_s, self.speaker = listen_s, speaker
        self._until: float | None = None
        self._answer: Answer | None = None
        self.now = 0.0

    @property
    def busy(self) -> bool:
        return self._until is not None

    def ask(self, prompt: str) -> bool:
        if self.busy:
            return False
        if self.speaker:  # speak in the background: the video loop must keep running
            threading.Thread(target=self.speaker.say, args=(prompt + "  (simulated: press o = okay, h = help)",), daemon=True).start()
        self._until = self.now + self.listen_s
        return True

    def tick(self, now: float, key: int | None = None) -> None:
        """Advance the clock; feed the last key pressed in the video window (``cv2.waitKey``)."""
        self.now = now
        if self._until is None:
            return
        if key in self.KEYS:
            self._answer, self._until = Answer(self.KEYS[key], chr(key), now), None
        elif now >= self._until:
            self._answer, self._until = Answer(SILENCE, "", now), None

    def poll(self) -> Answer | None:
        a, self._answer = self._answer, None
        return a


def build_voice(mode: str, cfg: dict | None = None):
    """``mic`` -> VoiceAgent (TTS + mic + Whisper), ``keys`` -> KeyboardVoice, ``off`` -> None."""
    cfg = cfg or {}
    if mode == "off":
        return None
    from .tts import Speaker

    t = cfg.get("tts", {})
    speaker = Speaker(t.get("backend", "pyttsx3"), t.get("rate", 150), t.get("volume", 1.0), t.get("voice"))
    listen_s = cfg.get("listen_s", 6.0)
    if mode == "keys":
        return KeyboardVoice(listen_s, speaker)
    if mode != "mic":
        raise ValueError(f"voice mode must be mic | keys | off, got {mode!r}")
    from .asr import Transcriber

    a = cfg.get("asr", {})
    return VoiceAgent(speaker, Transcriber(a.get("model", "tiny"), a.get("language", "en"), a.get("device", "cpu"),
                                           a.get("compute_type", "int8")),
                      listen_s, cfg.get("mic_device"), cfg.get("min_rms", 0.01))
