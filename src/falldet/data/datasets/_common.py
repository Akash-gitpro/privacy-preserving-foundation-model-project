"""Helpers shared by the dataset parsers."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

# Activity words that make a NON-fall video a "hard negative" (looks like a fall).
HARD_NEGATIVE_WORDS = ("lying", "laying", "lie down", "lay down", "sleep", "kneel", "floor", "pray", "yoga", "crawl")


def is_hard_negative(activity: str) -> bool:
    a = activity.lower().replace("_", " ")
    return any(w in a for w in HARD_NEGATIVE_WORDS)


def runs_to_segments(mask: Sequence[bool] | np.ndarray, fps: float, offset_frames: int = 0) -> list[list[float]]:
    """Convert a per-frame boolean mask into ``[[start_s, end_s], ...]`` intervals.

    ``offset_frames`` shifts frame 0 (e.g. 1 for 1-indexed annotations that
    were already converted to 0-indexed arrays; normally 0).
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return []
    padded = np.concatenate([[False], m, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts, ends = edges[0::2], edges[1::2]  # ends are exclusive
    return [[round((s + offset_frames) / fps, 4), round((e + offset_frames) / fps, 4)] for s, e in zip(starts, ends, strict=True)]


def merge_segments(segs: list[list[float]], gap: float = 0.0) -> list[list[float]]:
    """Merge overlapping (or closer than ``gap`` seconds) intervals."""
    out: list[list[float]] = []
    for s, e in sorted(segs):
        if out and s <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def natural_key(text: str) -> tuple:
    return tuple(int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text))
