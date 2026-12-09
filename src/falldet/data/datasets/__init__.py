"""Parsers that turn each public dataset's own annotation format into ``VideoRecord`` lists.

Use :func:`get_parser` / :data:`DATASETS` rather than importing modules directly::

    from falldet.data.datasets import get_parser
    records = get_parser("urfall")(Path("data/raw/urfall"))
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..records import VideoRecord
from . import caucafall, custom, gmdcsa24, kinetics_negatives, le2i, upfall, urfall

Parser = Callable[[Path], list[VideoRecord]]

DATASETS: dict[str, Parser] = {
    "urfall": urfall.parse,
    "le2i": le2i.parse,
    "upfall": upfall.parse,
    "caucafall": caucafall.parse,
    "gmdcsa24": gmdcsa24.parse,
    "kinetics_neg": kinetics_negatives.parse,
    "custom": custom.parse,
}


def get_parser(name: str) -> Parser:
    try:
        return DATASETS[name]
    except KeyError:
        raise KeyError(f"Unknown dataset {name!r}. Known: {sorted(DATASETS)}") from None
