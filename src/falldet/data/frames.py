"""Decode videos / frame folders / frame zips into a fixed-size, fixed-fps array.

The training code works on cached ``uint8`` arrays of shape ``(T, H, W, 3)``
(RGB) saved as ``.npy`` files, exactly like the original Colab notebook did for
UR-Fall. Caching once avoids decoding videos again every epoch, and
``np.load(..., mmap_mode="r")`` keeps RAM use low.

An optional ``frame_filter`` (for example a privacy filter that blurs faces or
renders a skeleton) can be applied to every *full-resolution* frame before it
is resized, so the fall model can be trained and evaluated on privacy-filtered
video.
"""

from __future__ import annotations

import re
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
FrameFilter = Callable[[np.ndarray], np.ndarray]  # BGR frame -> BGR frame


def _numeric_key(name: str) -> tuple:
    """Sort ``frame_2.png`` before ``frame_10.png`` (natural sort)."""
    return tuple(int(t) if t.isdigit() else t for t in re.split(r"(\d+)", Path(name).name.lower()))


def iter_bgr_frames(source: str | Path) -> tuple[Iterator[np.ndarray], float | None]:
    """Yield BGR frames from a video file, an image folder or a zip of images.

    Returns ``(iterator, native_fps)``. ``native_fps`` is ``None`` for image
    folders/zips (the caller must know it from the dataset documentation).
    """
    source = Path(source)
    if source.is_dir():
        files = sorted((p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS), key=lambda p: _numeric_key(p.name))

        def gen_dir() -> Iterator[np.ndarray]:
            for p in files:
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is not None:
                    yield img

        return gen_dir(), None

    if source.suffix.lower() == ".zip":

        def gen_zip() -> Iterator[np.ndarray]:
            with zipfile.ZipFile(source) as z:
                names = sorted((n for n in z.namelist() if n.lower().endswith(IMAGE_EXTS)), key=_numeric_key)
                for n in names:
                    img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        yield img

        return gen_zip(), None

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or None

    def gen_video() -> Iterator[np.ndarray]:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        finally:
            cap.release()

    return gen_video(), fps


def resample_indices(n_src: int, src_fps: float, dst_fps: float) -> np.ndarray:
    """Indices into a ``src_fps`` sequence that give a ``dst_fps`` sequence of the same duration."""
    if n_src <= 0:
        return np.zeros(0, dtype=int)
    idx = np.round(np.arange(0, n_src, src_fps / dst_fps)).astype(int)
    return np.clip(idx, 0, n_src - 1)


def load_frames(
    source: str | Path,
    size: int = 224,
    target_fps: float = 30.0,
    native_fps: float | None = None,
    frame_filter: FrameFilter | None = None,
) -> np.ndarray:
    """Decode ``source`` into an RGB ``uint8`` array ``(T, size, size, 3)`` at ``target_fps``.

    The whole scene is resized (no crop), matching the original notebook.
    ``native_fps`` overrides the fps read from the container (needed for
    image folders and for videos with broken metadata).
    """
    it, container_fps = iter_bgr_frames(source)
    fps = native_fps or container_fps
    if not fps:
        raise ValueError(f"Unknown fps for {source}; pass native_fps")
    small = []
    for bgr in it:
        if frame_filter is not None:
            bgr = frame_filter(bgr)
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
        small.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not small:
        raise ValueError(f"No frames decoded from {source}")
    idx = resample_indices(len(small), fps, target_fps)
    return np.stack([small[i] for i in idx]).astype(np.uint8)


def cache_path(cache_dir: str | Path, uid: str, size: int, fps: float, tag: str = "rgb") -> Path:
    """Cache file name, e.g. ``cache/urfall/fall-01__rgb_224_30.npy``."""
    dataset, _, vid = uid.partition("/")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", vid)
    return Path(cache_dir) / dataset / f"{safe}__{tag}_{size}_{int(round(fps))}.npy"
