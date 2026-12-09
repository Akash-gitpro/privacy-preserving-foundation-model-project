"""Build and load the ``.npy`` frame cache for a list of records."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .frames import FrameFilter, cache_path, load_frames
from .records import VideoRecord

log = logging.getLogger(__name__)


def build_cache(
    records: list[VideoRecord],
    raw_root: str | Path,
    cache_dir: str | Path,
    size: int = 224,
    fps: float = 30.0,
    tag: str = "rgb",
    frame_filter: FrameFilter | None = None,
    workers: int = 4,
) -> dict[str, Path]:
    """Decode every record once into ``cache_dir`` and return ``{uid: npy_path}``.

    ``raw_root`` is the dataset's raw folder (record ``source`` paths are
    relative to it). Already-cached files are skipped, so re-running is cheap.
    Use ``tag`` to keep privacy-filtered caches (``"skeleton"``, ``"blur"``)
    next to the RGB one. With a ``frame_filter`` that holds a model (YOLO), use
    ``workers=1``.
    """
    raw_root = Path(raw_root)

    def one(r: VideoRecord) -> tuple[str, Path | None]:
        out = cache_path(cache_dir, r.uid, size, fps, tag)
        if out.exists():
            return r.uid, out
        src = Path(r.source) if Path(r.source).is_absolute() else raw_root / r.source
        try:
            arr = load_frames(src, size=size, target_fps=fps, native_fps=r.fps, frame_filter=frame_filter)
        except (FileNotFoundError, ValueError) as e:
            log.warning("skip %s: %s", r.uid, e)
            return r.uid, None
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        tmp.rename(out)
        return r.uid, out

    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            results = list(ex.map(one, records))
    else:
        results = [one(r) for r in records]
    return {uid: p for uid, p in results if p is not None}


def open_cache(paths: dict[str, Path]) -> dict[str, np.ndarray]:
    """Memory-map every cached array (no RAM cost until frames are touched)."""
    return {uid: np.load(p, mmap_mode="r") for uid, p in paths.items()}
