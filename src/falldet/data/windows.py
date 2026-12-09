"""Turn annotated videos into fixed-length, labelled clip windows.

Rule (same as the original notebook, now dataset-independent):

* every frame gets a label from the record's ``fall_segments``
  (1 = falling or lying after a fall, 0 = otherwise);
* a window of ``window`` frames is a **FALL (1)** if at least ``pos_frac`` of
  its frames are fall frames, **NO FALL (0)** if none are, and is **dropped**
  when in-between (an ambiguous label would only add noise).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .records import VideoRecord


@dataclass(frozen=True)
class Window:
    """One training/evaluation clip: frames ``[start, start + window)`` of video ``uid``."""

    uid: str
    start: int
    label: int


def frame_labels(record: VideoRecord, num_frames: int, fps: float) -> np.ndarray:
    """Per-frame 0/1 labels for a video resampled to ``fps`` with ``num_frames`` frames."""
    lab = np.zeros(num_frames, dtype=np.int8)
    if not record.has_fall:
        return lab
    t = np.arange(num_frames) / fps  # time stamp of every frame (seconds)
    for start_s, end_s in record.fall_segments:
        lab[(t >= start_s) & (t < end_s)] = 1
    return lab


def make_windows(
    record: VideoRecord,
    num_frames: int,
    fps: float,
    window: int = 32,
    stride: int = 8,
    pos_frac: float = 0.5,
) -> list[Window]:
    """Slide a ``window``-frame clip over the video every ``stride`` frames."""
    lab = frame_labels(record, num_frames, fps)
    out: list[Window] = []
    for s in range(0, num_frames - window + 1, stride):
        frac = float(lab[s : s + window].mean())
        if frac >= pos_frac:
            out.append(Window(record.uid, s, 1))
        elif frac == 0.0:
            out.append(Window(record.uid, s, 0))
    return out


def window_starts(num_frames: int, window: int, stride: int) -> list[int]:
    """Start indices used at inference time (no labels needed)."""
    return list(range(0, max(1, num_frames - window + 1), stride))
