"""Everything between "config" and "DataLoader": indexes -> split -> cache -> windows."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..data.cache import build_cache, open_cache
from ..data.records import VideoRecord, load_index
from ..data.splits import Split, leave_one_dataset_out, split_by_group, split_from_ids, split_to_ids
from ..data.windows import Window, make_windows

log = logging.getLogger(__name__)


@dataclass
class PreparedData:
    split: Split
    frames: dict[str, np.ndarray]
    windows: dict[str, list[Window]]
    has_fall: dict[str, bool]
    hard_negative: dict[str, bool]

    def labels(self, part: str) -> np.ndarray:
        return np.array([w.label for w in self.windows[part]])

    def describe(self) -> str:
        lines = []
        for k, ws in self.windows.items():
            y = np.array([w.label for w in ws])
            lines.append(f"{k:5s}: {len(self.split[k]):4d} videos | {len(ws):5d} clips | fall={int(y.sum()):4d} no-fall={int((y == 0).sum()):5d}")
        return "\n".join(lines)


def load_records(cfg: dict[str, Any]) -> list[VideoRecord]:
    """Read ``<index_dir>/<dataset>.jsonl`` for every dataset listed in the config."""
    index_dir = Path(cfg["data"]["index_dir"])
    records: list[VideoRecord] = []
    for name in cfg["data"]["datasets"]:
        path = index_dir / f"{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run scripts/prepare_dataset.py {name} first")
        records += load_index(path)
    return records


def make_split(cfg: dict[str, Any], records: list[VideoRecord]) -> Split:
    d = cfg["data"]
    if d.get("protocol", "within") == "lodo":
        return leave_one_dataset_out(records, d["test_dataset"], seed=cfg["seed"])
    return split_by_group(records, val_frac=d.get("val_frac", 0.2), test_frac=d.get("test_frac", 0.2), seed=cfg["seed"])


def load_split(path: str | Path, records: list[VideoRecord]) -> Split:
    """Split saved by an earlier run (``<run>/split.json``)."""
    return split_from_ids(records, json.loads(Path(path).read_text(encoding="utf-8")))


def prepare(cfg: dict[str, Any], out_dir: Path | None = None, split_file: str | Path | None = None) -> PreparedData:
    """Load indexes, split (or reuse ``split_file``), build/open the frame cache and cut clip windows."""
    d, paths = cfg["data"], cfg["paths"]
    records = load_records(cfg)
    split = load_split(split_file, records) if split_file else make_split(cfg, records)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "split.json").write_text(json.dumps(split_to_ids(split), indent=1), encoding="utf-8")

    cache: dict[str, Path] = {}
    for name in d["datasets"]:
        recs = [r for part in split.values() for r in part if r.dataset == name]
        cache.update(
            build_cache(recs, Path(paths["raw_root"]) / name, paths["cache_dir"], d["size"], d["fps"], tag=d.get("privacy", "rgb"))
        )
    frames = open_cache(cache)

    windows: dict[str, list[Window]] = {}
    for part, recs in split.items():
        ws: list[Window] = []
        for r in recs:
            if r.uid in frames:
                ws += make_windows(r, len(frames[r.uid]), d["fps"], d["window"], d["stride"], d["pos_frac"])
        windows[part] = ws
    has_fall = {r.uid: r.has_fall for part in split.values() for r in part}
    hard_negative = {r.uid: r.hard_negative for part in split.values() for r in part}
    data = PreparedData(split, frames, windows, has_fall, hard_negative)
    log.info("\n%s", data.describe())
    return data
