#!/usr/bin/env python
"""Parse a raw dataset into a unified index, and (optionally) decode it into the frame cache.

    # 1) index only (fast): data/index/urfall.jsonl
    python scripts/prepare_dataset.py urfall

    # 2) index + RGB cache (224x224, 30 fps .npy files)
    python scripts/prepare_dataset.py urfall --cache

    # 3) privacy-filtered caches so the fall model can train/test on what the camera stores
    python scripts/prepare_dataset.py urfall --cache --privacy skeleton
    python scripts/prepare_dataset.py urfall --cache --privacy blur_face

Datasets: urfall, le2i, upfall, caucafall, gmdcsa24, kinetics_neg, custom
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from falldet.data.cache import build_cache
from falldet.data.datasets import DATASETS, get_parser
from falldet.data.records import save_index, summarize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=sorted(DATASETS))
    ap.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    ap.add_argument("--index-dir", type=Path, default=Path("data/index"))
    ap.add_argument("--cache", action="store_true", help="also decode frames into the .npy cache")
    ap.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--privacy", default="rgb", choices=["rgb", "blur_face", "blur_person", "skeleton"])
    ap.add_argument("--pose-weights", default="yolo11n-pose.pt")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    raw = args.raw_root / args.dataset
    records = get_parser(args.dataset)(raw)
    if not records:
        raise SystemExit(f"No videos found under {raw}. See docs/datasets.md for the expected layout.")
    path = save_index(records, args.index_dir / f"{args.dataset}.jsonl")
    print(f"index -> {path}\n{json.dumps(summarize(records))}")

    if args.cache:
        frame_filter, workers = None, args.workers
        if args.privacy != "rgb":
            from falldet.vision.pose import PoseTracker
            from falldet.vision.privacy import make_frame_filter

            # Detection only (no tracking) so state never leaks between videos.
            frame_filter = make_frame_filter(PoseTracker(args.pose_weights, track=False), args.privacy)
            workers = 1  # one YOLO model, one thread
        done = build_cache(records, raw, args.cache_dir, args.size, args.fps, args.privacy, frame_filter, workers)
        print(f"cached {len(done)}/{len(records)} videos in {args.cache_dir} (tag={args.privacy})")


if __name__ == "__main__":
    main()
