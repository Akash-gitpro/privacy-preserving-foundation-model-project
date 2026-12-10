"""Step 4 voice check: ask "Are you okay?" (TTS) and understand the answer (Whisper-tiny on the laptop mic).

* :mod:`.intent`  transcript -> ``okay`` / ``help`` / ``unclear`` (English + Hindi, negations handled)
* :mod:`.audio`   microphone recording and a simple energy test for "did anyone speak at all"
* :mod:`.tts`     offline text-to-speech (pyttsx3), or print-only
* :mod:`.asr`     speech-to-text with faster-whisper ``tiny`` on the CPU (keeps the GPU for vision)
* :mod:`.agent`   one background worker that asks and listens without freezing the video loop,
                  and a keyboard stand-in (``o`` = okay, ``h`` = help) for demos without a mic

The camera stays the decision maker: the answer only helps decide (see
:mod:`falldet.detect.verify`). Later the laptop mic is replaced by a wrist
wearable with a mic and a help button; only :mod:`.audio` changes.
"""

from .agent import Answer, KeyboardVoice, VoiceAgent, build_voice
from .intent import HELP, OKAY, SILENCE, UNCLEAR, classify

__all__ = ["HELP", "OKAY", "SILENCE", "UNCLEAR", "Answer", "KeyboardVoice", "VoiceAgent", "build_voice", "classify"]
