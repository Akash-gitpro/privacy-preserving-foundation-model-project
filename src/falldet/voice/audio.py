"""Microphone input (laptop mic now, wrist wearable later) and a speech-energy test.

Whisper invents text on silence ("Thank you."), so silence is detected from
the audio level **before** transcription: if the loudest 100 ms of the
recording is not clearly above the room's noise floor, nobody answered.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000  # what Whisper expects


def frame_rms(audio: np.ndarray, sr: int = SAMPLE_RATE, frame_s: float = 0.1) -> np.ndarray:
    a = np.asarray(audio, np.float32).reshape(-1)
    n = max(1, int(sr * frame_s))
    k = len(a) // n
    if k == 0:
        return np.array([float(np.sqrt(np.mean(a**2)))]) if len(a) else np.zeros(1)
    return np.sqrt(np.mean(a[: k * n].reshape(k, n) ** 2, axis=1))


def speech_present(audio: np.ndarray, sr: int = SAMPLE_RATE, min_rms: float = 0.01, snr: float = 3.0, min_speech_s: float = 0.3) -> bool:
    """True if at least ``min_speech_s`` of the clip is louder than ``min_rms`` and ``snr`` x the noise floor.

    The floor (quietest 20 % of the clip) is capped at ``min_rms``, so someone
    talking through the whole recording still counts as speech.
    """
    rms = frame_rms(audio, sr)
    floor = min(max(float(np.percentile(rms, 20)), 1e-4), min_rms)
    loud = rms >= max(min_rms, snr * floor)
    return loud.sum() * 0.1 >= min_speech_s


def record(seconds: float, sr: int = SAMPLE_RATE, device: int | str | None = None) -> np.ndarray:
    """Blocking mono recording from the default (or given) microphone, float32 in [-1, 1]."""
    import sounddevice as sd  # optional dependency: pip install -r requirements-voice.txt

    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32", device=device)
    sd.wait()
    return audio.reshape(-1)
