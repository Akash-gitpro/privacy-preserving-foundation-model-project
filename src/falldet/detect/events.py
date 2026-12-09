"""Temporal smoothing of per-clip fall probabilities into discrete events."""

from __future__ import annotations

from collections.abc import Sequence


def find_events(probs: Sequence[float], threshold: float = 0.5, min_consecutive: int = 2) -> list[tuple[int, int]]:
    """Runs of at least ``min_consecutive`` clips with probability >= ``threshold``.

    Returns ``[(first_clip_index, last_clip_index), ...]`` (inclusive). Requiring
    two consecutive positive clips removes single-clip flickers, which are the
    main source of false alarms.
    """
    events: list[tuple[int, int]] = []
    run: tuple[int, int] | None = None
    for i, p in enumerate(list(probs) + [float("-inf")]):
        if p >= threshold:
            run = (run[0], i) if run else (i, i)
        else:
            if run and run[1] - run[0] + 1 >= min_consecutive:
                events.append(run)
            run = None
    return events
