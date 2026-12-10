"""Speech-to-text with Whisper ``tiny`` through faster-whisper (CTranslate2, int8 on the CPU).

``tiny`` is ~75 MB, downloads once on first use and transcribes a 6 s answer
in well under a second on the i7 laptop CPU, leaving the GPU to the camera
models. ``language`` = ``"en"`` or ``"hi"`` (Hindi); ``None`` lets Whisper
guess, which is unreliable on 2-word answers, so set it.
"""

from __future__ import annotations

import numpy as np


class Transcriber:
    def __init__(self, model: str = "tiny", language: str | None = "en", device: str = "cpu", compute_type: str = "int8") -> None:
        from faster_whisper import WhisperModel  # optional dependency: pip install -r requirements-voice.txt

        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.language = language

    def __call__(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            np.asarray(audio, np.float32), language=self.language, beam_size=1, vad_filter=True,
            condition_on_previous_text=False, no_speech_threshold=0.6,
        )
        return " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.6).strip()
