"""Video input: webcam index, video file, RTSP/HTTP stream or Android *IP Webcam* app.

``open_source`` accepts:

* ``"0"`` / ``0``                      -> laptop webcam 0
* ``"video.mp4"``                      -> a file (every frame is returned, in order)
* ``"http://192.168.1.5:8080/video"``  -> IP Webcam MJPEG stream (phone camera)
* ``"ipwebcam:192.168.1.5"`` or ``"ipwebcam:192.168.1.5:8080"`` -> shorthand for the above
* ``"rtsp://..."``                     -> any RTSP camera

For live sources a background thread keeps only the **latest** frame, so a
slow model never processes stale video (lag would delay alarms), and the
stream is re-opened automatically after Wi-Fi drops.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator

import cv2
import numpy as np

log = logging.getLogger(__name__)


def resolve_source(spec: str | int) -> str | int:
    """Normalise a user-supplied source string into something ``cv2.VideoCapture`` accepts."""
    if isinstance(spec, int):
        return spec
    s = str(spec).strip()
    if s.isdigit():
        return int(s)
    if s.lower().startswith("ipwebcam:"):
        host = s.split(":", 1)[1]
        if ":" not in host:
            host += ":8080"  # IP Webcam's default port
        return f"http://{host}/video"
    return s


def is_live(spec: str | int) -> bool:
    src = resolve_source(spec)
    return isinstance(src, int) or str(src).lower().startswith(("http://", "https://", "rtsp://", "rtmp://"))


class VideoSource:
    """Iterable video source. Use as a context manager so the camera is always released."""

    def __init__(self, spec: str | int, live: bool | None = None, reconnect_s: float = 2.0, max_failures: int = 30):
        self.spec = resolve_source(spec)
        self.live = is_live(spec) if live is None else live
        self.reconnect_s, self.max_failures = reconnect_s, max_failures
        self._cap: cv2.VideoCapture | None = None
        self._latest: np.ndarray | None = None
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.fps: float = 30.0

    # ---------------------------------------------------------------- open/close
    def _open(self) -> bool:
        if self._cap is not None:
            self._cap.release()
        self._cap = cv2.VideoCapture(self.spec)
        if self.live:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok = self._cap.isOpened()
        if ok:
            self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        return ok

    def __enter__(self) -> VideoSource:
        if not self._open():
            raise ConnectionError(
                f"Cannot open video source {self.spec!r}. For IP Webcam, check the phone and laptop are on the "
                "same Wi-Fi and the URL opens in a browser."
            )
        if self.live:
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ---------------------------------------------------------------- live reader
    def _reader(self) -> None:
        failures = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if ok:
                failures = 0
                with self._lock:
                    self._latest, self._seq = frame, self._seq + 1
                continue
            failures += 1
            if failures > self.max_failures:
                log.error("source %s lost; giving up", self.spec)
                self._stop.set()
                break
            log.warning("source %s: read failed, reconnecting in %.1fs", self.spec, self.reconnect_s)
            time.sleep(self.reconnect_s)
            self._open()

    def read_latest(self, timeout: float = 5.0) -> np.ndarray | None:
        """Newest frame not returned before (live sources), waiting up to ``timeout`` s."""
        t0, last = time.time(), getattr(self, "_last_seq", 0)
        while time.time() - t0 < timeout and not self._stop.is_set():
            with self._lock:
                if self._seq != last and self._latest is not None:
                    self._last_seq = self._seq
                    return self._latest.copy()
            time.sleep(0.003)
        return None

    # ---------------------------------------------------------------- iteration
    def __iter__(self) -> Iterator[np.ndarray]:
        if self.live:
            while not self._stop.is_set():
                f = self.read_latest()
                if f is None:
                    break
                yield f
        else:
            while self._cap is not None:
                ok, f = self._cap.read()
                if not ok:
                    break
                yield f


def open_source(spec: str | int, live: bool | None = None) -> VideoSource:
    """Shortcut: ``with open_source("ipwebcam:192.168.1.5") as cam: for frame in cam: ...``."""
    return VideoSource(spec, live=live)
