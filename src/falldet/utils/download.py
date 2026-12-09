"""Resumable-ish HTTP download helper with retries (stdlib only)."""

from __future__ import annotations

import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


def download(url: str, dst: Path, tries: int = 3, timeout: float = 60.0) -> str:
    """Download ``url`` to ``dst``.

    Returns one of ``"cached"``, ``"ok"``, ``"missing"`` (HTTP 404) or ``"failed"``.
    The file is written to ``dst.part`` first and renamed on success, so an
    interrupted download never leaves a truncated file behind.
    """
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dst)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "missing"
            log.warning("HTTP %s for %s (attempt %d)", e.code, url, attempt + 1)
        except Exception as e:  # network hiccup: back off and retry
            log.warning("download error for %s: %s (attempt %d)", url, e, attempt + 1)
        time.sleep(2 * (attempt + 1))
    return "failed"
