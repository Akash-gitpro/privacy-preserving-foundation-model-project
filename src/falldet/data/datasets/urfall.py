"""UR Fall Detection Dataset (University of Rzeszow).

Source:  https://fenix.ur.edu.pl/~mkepski/ds/uf.html
Content: 30 fall sequences (``fall-01..30``) and 40 ADL sequences
         (``adl-01..40``), camera 0 RGB at 30 fps, 640x480 PNG frames in zips.
Labels:  ``urfall-cam0-falls.csv`` (and ``urfall-cam0-adls.csv``) give one row
         per frame: ``sequence,frame(1-indexed),label,...`` with label
         ``-1`` = not lying, ``0`` = falling (transition), ``1`` = lying on the floor.
Licence: free for research use; cite Kwolek & Kepski (2014).

Expected raw layout (what ``scripts/download_datasets.py urfall`` produces)::

    raw/urfall/
        urfall-cam0-falls.csv
        urfall-cam0-adls.csv          (optional, used to flag hard negatives)
        fall-01-cam0-rgb.zip ... adl-40-cam0-rgb.zip
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..records import VideoRecord
from ._common import runs_to_segments

log = logging.getLogger(__name__)

NAME = "urfall"
FPS = 30.0
BASE_URL = "https://fenix.ur.edu.pl/~mkepski/ds/data/"
SEQUENCES = [f"fall-{i:02d}" for i in range(1, 31)] + [f"adl-{i:02d}" for i in range(1, 41)]


def zip_name(seq: str) -> str:
    return f"{seq}-cam0-rgb.zip"


def read_frame_labels(csv_path: Path) -> dict[str, dict[int, int]]:
    """``{sequence: {frame_number(1-indexed): label}}`` from a UR-Fall label CSV."""
    out: dict[str, dict[int, int]] = {}
    if not csv_path.exists():
        return out
    for line in csv_path.read_text(encoding="utf-8").splitlines():
        p = line.strip().split(",")
        if len(p) >= 3 and p[1].lstrip("-").isdigit():
            out.setdefault(p[0], {})[int(p[1])] = int(p[2])
    return out


def _source_for(raw: Path, seq: str) -> Path | None:
    for cand in (raw / zip_name(seq), raw / f"{seq}-cam0-rgb", raw / seq):
        if cand.exists():
            return cand
    return None


def parse(raw: Path) -> list[VideoRecord]:
    raw = Path(raw)
    fall_lab = read_frame_labels(raw / "urfall-cam0-falls.csv")
    adl_lab = read_frame_labels(raw / "urfall-cam0-adls.csv")
    if not fall_lab:
        raise FileNotFoundError(f"{raw}/urfall-cam0-falls.csv not found; run scripts/download_datasets.py urfall")
    records: list[VideoRecord] = []
    for seq in SEQUENCES:
        src = _source_for(raw, seq)
        if src is None:
            continue
        is_fall = seq.startswith("fall")
        segs: list[list[float]] = []
        lying_in_adl = False
        if is_fall:
            lab = fall_lab.get(seq)
            if not lab:
                log.warning("no frame labels for %s, skipped", seq)
                continue
            n = max(lab)
            arr = np.array([lab.get(i + 1, -1) for i in range(n)])
            segs = runs_to_segments(arr >= 0, FPS)  # falling (0) or lying after the fall (1)
        else:
            lab = adl_lab.get(seq, {})
            lying_in_adl = any(v == 1 for v in lab.values())
        records.append(
            VideoRecord(
                dataset=NAME,
                video_id=seq,
                # UR-Fall has 5 actors but no per-sequence actor ids, so each
                # sequence is its own group (as in the original notebook).
                subject=seq,
                source=str(src.relative_to(raw)),
                fps=FPS,
                has_fall=is_fall,
                fall_segments=segs,
                activity="fall" if is_fall else ("adl-lying" if lying_in_adl else "adl"),
                hard_negative=lying_in_adl,
                view="cam0",
            )
        )
    return records
